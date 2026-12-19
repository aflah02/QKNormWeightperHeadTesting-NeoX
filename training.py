"""Exercise NeoX training and optimizer resume on real, tiny WikiText-2 runs."""
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import torch
import yaml


OUT = Path("/results")
STEP = re.compile(
    r"iteration\s+(\d+)/\s*\d+\s*\|.*?lm_loss:\s*(\S+).*?"
    r"number of skipped iterations:\s*(\d+).*?number of nan iterations:\s*(\d+)"
)
BASE = dict(
    num_gpus=1, global_num_gpus=1, model_parallel_size=1, pipe_parallel_size=0,
    num_layers=2, hidden_size=128, num_attention_heads=4, seq_length=64,
    max_position_embeddings=64, pos_emb="rotary", rotary_pct=1.0,
    norm="layernorm", use_qk_norm=True, qk_norm_separate=True,
    qk_norm_weight_per_head=True, use_bias_in_norms=True,
    attention_config=[[["global"], "all"]], attention_dropout=0.0, hidden_dropout=0.0,
    precision="fp32", checkpoint_activations=False, partition_activations=False,
    train_micro_batch_size_per_gpu=2, gradient_accumulation_steps=2, gradient_clipping=1.0,
    optimizer={"type": "Adam", "params": {"lr": 0.007}}, weight_decay=0.1,
    lr_decay_style="constant", warmup=0.0, train_iters=3, lr_decay_iters=3, eval_iters=0,
    log_interval=1, use_wandb=False, seed=1234, extra_save_iters=[0, 2, 3],
    tokenizer_type="GPT2BPETokenizer", vocab_file="data/gpt2-vocab.json",
    merge_file="data/gpt2-merges.txt", data_path="data/wiki", split="90,5,5",
    data_impl="mmap", dataset_impl="gpt2", num_workers=0,
)
CASES = {
    "tp1_layernorm": {},
    "tp2_rmsnorm": dict(
        num_gpus=2, global_num_gpus=2, model_parallel_size=2, num_kv_heads=2,
        pipe_parallel_size=1, sequence_parallel=True, qk_norm="rmsnorm",
        attention_config=[[["flash"], "all"]], precision="bfloat16",
        bf16={"enabled": True}, data_types={"grad_accum_dtype": "fp32"},
        fp32_allreduce=True, checkpoint_activations=True, checkpoint_num_layers=1,
    ),
}


def launch(name, config, expected_steps):
    path = OUT / f"{name}.yml"
    path.write_text(yaml.safe_dump(config))
    log = OUT / f"{name}.log"
    print(f"Starting {name}", flush=True)
    with log.open("w") as stream:
        result = subprocess.run(
            [sys.executable, "deepy.py", "train.py", str(path)],
            stdout=stream, stderr=subprocess.STDOUT, timeout=420,
        )
    output = log.read_text()
    rows = STEP.findall(output)
    if not expected_steps:
        assert result.returncode and not rows, (name, result.returncode, rows)
        errors = [s.strip() for s in output.splitlines()
                  if ("size mismatch" in s and "layernorm" in s) or "qk_norm mismatch" in s]
        assert errors, output[-4000:]
        return errors[0]
    assert result.returncode == 0, output[-4000:]
    assert [int(row[0]) for row in rows] == expected_steps, rows
    assert all(math.isfinite(float(loss)) and int(skipped) == int(nan) == 0
               for _, loss, skipped, nan in rows), rows
    return [float(row[1]) for row in rows]


def read_norms(folder, config):
    mp_states = sorted(folder.glob("mp_rank_*_model_states.pt"))
    assert mp_states, folder
    for file in mp_states:
        state = torch.load(file, map_location="cpu")
        assert state["attention_norms"]["qk_norm"]["weight_per_head"] is True, file
    layer_states = sorted(folder.glob("layer_*-model_*-model_states.pt"))
    weights = {}
    tp = config["model_parallel_size"]
    for file in layer_states or mp_states:
        state = torch.load(file, map_location="cpu")
        if layer_states:
            layer, rank = re.fullmatch(r"layer_(\d+)-model_(\d+)-model_states.pt", file.name).groups()
        else:
            layer = ""
            rank = re.fullmatch(r"mp_rank_(\d+)_model_states.pt", file.name).group(1)
            state = state["module"]
        for key, value in state.items():
            if ".q_layernorm." not in key and ".k_layernorm." not in key:
                continue
            q_heads = config["num_attention_heads"]
            heads = q_heads if ".q_layernorm." in key else config.get("num_kv_heads", q_heads)
            assert value.shape == (heads // tp, config["hidden_size"] // q_heads), (key, value.shape)
            assert torch.isfinite(value).all()
            weights.setdefault(f"{layer}/{key}", {})[int(rank)] = value.float()
    num_weights = 2 if config.get("qk_norm", config["norm"]) == "rmsnorm" else 4
    assert len(weights) == num_weights * config["num_layers"], weights.keys()
    assert all(set(shards) == set(range(tp)) for shards in weights.values())
    return {key: torch.cat([shards[r] for r in range(tp)]) for key, shards in weights.items()}


def exercise(name, overrides):
    config = BASE | overrides | {"save": f"checkpoints/{name}"}
    losses = launch(name, config, [1, 2, 3])
    start = read_norms(Path(config["save"]) / "global_step0", config)
    final = read_norms(Path(config["save"]) / "global_step3", config)
    assert final.keys() == start.keys()
    summary = {}
    for key, tensor in final.items():
        initial = start[key]
        assert ((tensor - initial).abs().amax(dim=1) > 0).all(), key
        assert torch.unique(tensor, dim=0).size(0) == tensor.size(0), key
        summary[key] = dict(shape=list(tensor.shape), max_update=(tensor-initial).abs().max().item())
    resumed = config | {"save": f"checkpoints/{name}_resume", "load": config["save"], "iteration": 2}
    resume_loss = launch(f"{name}_resume", resumed, [3])[0]
    resumed_weights = read_norms(Path(resumed["save"]) / "global_step3", resumed)
    assert final.keys() == resumed_weights.keys()
    max_delta = max((t - resumed_weights[k]).abs().max().item() for k, t in final.items())
    result = dict(losses=losses, resume_loss=resume_loss, max_resume_weight_delta=max_delta, weights=summary)
    assert resume_loss == losses[-1] and max_delta == 0, result
    if name == "tp1_layernorm":
        mismatch = resumed | {"save": "checkpoints/mismatch", "qk_norm_weight_per_head": False}
        result["mismatched_resume_error"] = launch("tp1_mismatch", mismatch, [])
    return result


if __name__ == "__main__":
    results = {}
    for name, overrides in CASES.items():
        results[name] = exercise(name, overrides)
        print(name, results[name], flush=True)
        (OUT / "summary.json").write_text(json.dumps(results, indent=2) + "\n")

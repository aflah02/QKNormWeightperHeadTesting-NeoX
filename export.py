"""Export a real NeoX checkpoint and compare native and exported logits on one GPU."""
import json
from pathlib import Path

import deepspeed
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from deepspeed.runtime.activation_checkpointing import checkpointing
from deepspeed.runtime.pipe.topology import PipeModelDataParallelTopology
from transformers import GPTNeoXForCausalLM

from megatron import mpu
from megatron.checkpointing import save_ds_checkpoint
from megatron.model import GPT2ModelPipe
from megatron.neox_arguments import NeoXArgs
from tools.ckpts import convert_neox_to_hf


OUT = Path("/results")
CONFIG = dict(
    global_num_gpus=1, model_parallel_size=1, pipe_parallel_size=0,
    train_micro_batch_size_per_gpu=1, use_cpu_initialization=True,
    num_layers=2, hidden_size=64, num_attention_heads=4,
    seq_length=12, max_position_embeddings=12, pos_emb="rotary", rotary_pct=1.0,
    norm="layernorm", init_method="normal", output_layer_init_method="normal",
    attention_dropout=0.0, hidden_dropout=0.0, tokenizer_type="CharLevelTokenizer",
    use_qk_norm=True, qk_norm_separate=True, qk_norm_weight_per_head=True,
    no_save_rng=True, precision="fp32",
)


def exercise(topology):
    args = NeoXArgs(**CONFIG)
    args.build_tokenizer()
    args.save = "export-source"
    module = GPT2ModelPipe(args, topology=topology).to_sequential().cuda()
    optimizer = torch.optim.AdamW(module.parameters(), lr=1e-3)
    engine = deepspeed.initialize(
        model=module, optimizer=optimizer, dist_init_required=False,
        config={"train_batch_size": 1, "steps_per_print": 10000},
    )[0]
    ids = torch.tensor([[11, 45, 38, 97, 55, 8, 24, 12, 19, 72, 35, 90]], device="cuda")
    batch = (ids, torch.arange(12, device="cuda")[None],
             torch.ones(1, 1, 12, 12, dtype=torch.bool, device="cuda").triu(1))
    for _ in range(2):
        loss = F.cross_entropy(engine(batch)[0, :-1], ids[0, 1:])
        engine.backward(loss)
        engine.step()
    engine.eval()
    with torch.no_grad():
        native = engine.module(batch).float()
    save_ds_checkpoint(2, engine, args)
    source = Path(args.save) / "global_step2"
    payload = torch.load(source / "mp_rank_00_model_states.pt", map_location="cpu")
    norm_keys = sorted(k for k in payload["module"] if "_layernorm." in k and
                       (".q_layernorm." in k or ".k_layernorm." in k))
    assert len(norm_keys) == 4 * CONFIG["num_layers"]
    assert payload["attention_norms"]["qk_norm"]["weight_per_head"]
    path = OUT / "export.yml"
    path.write_text(yaml.safe_dump(CONFIG))
    target = Path("export-hf")
    try:
        convert_neox_to_hf.main([
            "--config_file", str(path), "--input_dir", str(source), "--output_dir", str(target),
            "--architecture", "neox", "--precision", "fp32", "--no_save_tokenizer",
        ])
    except (ValueError, NotImplementedError) as exc:
        if "qk_norm" not in str(exc) or target.exists():
            raise
        (OUT / "export.json").write_text(json.dumps({"rejected": str(exc)}, indent=2) + "\n")
        return
    hf = GPTNeoXForCausalLM.from_pretrained(target).cuda().eval()
    with torch.no_grad():
        converted = hf(ids).logits.float()
        for m in module.modules():
            if getattr(m, "use_qk_norm", False):
                m.use_qk_norm = False
        control = module(batch).float()
    delta = (converted - native).abs().max().item()
    control_delta = (converted - control).abs().max().item()
    result = dict(saved_qk_tensors=norm_keys, token_ids=ids[0].tolist(),
                  max_abs_logit_difference=delta, max_abs_logit_difference_qk_disabled=control_delta)
    (OUT / "export.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)
    if delta > 2e-5:
        torch.testing.assert_close(converted, control, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(converted, native, rtol=2e-5, atol=2e-6)


if __name__ == "__main__":
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(217)
    deepspeed.init_distributed(dist_backend="nccl", auto_mpi_discovery=False)
    topology = PipeModelDataParallelTopology(num_pp=1, num_mp=1, num_dp=1)
    mpu.initialize_model_parallel(1, topology=topology)
    checkpointing.mpu = mpu
    mpu.model_parallel_cuda_manual_seed(217)
    try:
        exercise(topology)
    finally:
        mpu.destroy_model_parallel()
        dist.destroy_process_group()

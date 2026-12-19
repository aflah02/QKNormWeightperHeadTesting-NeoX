"""Load current-branch checkpoints into both matching and mismatched weight layouts."""
import json
from pathlib import Path

import deepspeed
import torch
import torch.distributed as dist
from deepspeed.runtime.activation_checkpointing import checkpointing
from deepspeed.runtime.pipe.topology import PipeModelDataParallelTopology

from megatron import mpu
from megatron.checkpointing import load_checkpoint, save_ds_checkpoint
from megatron.model import GPT2ModelPipe
from megatron.neox_arguments import NeoXArgs
from export import CONFIG


def build(tag, flag, topology):
    args = NeoXArgs(**(CONFIG | dict(qk_norm_weight_per_head=flag, no_load_optim=True, no_load_rng=True)))
    args.build_tokenizer()
    args.load = args.save = tag
    module = GPT2ModelPipe(args, topology=topology).to_sequential().cuda()
    engine = deepspeed.initialize(
        model=module, optimizer=torch.optim.AdamW(module.parameters(), lr=1e-3),
        dist_init_required=False, config={"train_batch_size": 1},
    )[0]
    return args, engine


def qk_parameters(engine):
    return {k: p for k, p in engine.named_parameters() if ".q_layernorm." in k or ".k_layernorm." in k}


def roundtrip(flag, topology):
    tag = "per_head" if flag else "shared"
    args, engine = build(tag, flag, topology)
    trained = qk_parameters(engine)
    assert len(trained) == CONFIG["num_layers"] * 4
    with torch.no_grad():
        for p in trained.values():
            p.uniform_(0.5, 1.5)
    save_ds_checkpoint(1, engine, args)
    state = torch.load(Path(tag) / "global_step1/mp_rank_00_model_states.pt", map_location="cpu")
    settings = state["attention_norms"]["qk_norm"]
    if flag:
        assert settings["weight_per_head"] is True
    else:
        assert "weight_per_head" not in settings

    resume_args, resumed = build(tag, flag, topology)
    assert load_checkpoint(resume_args, resumed, None, None, iteration=1) == 1
    restored = qk_parameters(resumed)
    assert restored.keys() == trained.keys()
    for k, p in restored.items():
        torch.testing.assert_close(p, trained[k], rtol=0, atol=0)

    wrong_args, wrong = build(tag, not flag, topology)
    try:
        load_checkpoint(wrong_args, wrong, None, None, iteration=1)
    except (ValueError, RuntimeError) as exc:
        mismatches = [s.strip() for s in str(exc).splitlines()
                      if "qk_norm mismatch" in s or ("size mismatch" in s and "_layernorm." in s)]
        if not mismatches:
            raise
    else:
        raise AssertionError(f"{tag} checkpoint loaded with opposite layout")
    return dict(saved_qk_settings=settings, tensors_restored_exactly=len(restored),
                mismatched_layout_error=mismatches[0])


if __name__ == "__main__":
    torch.cuda.set_device(0)
    torch.manual_seed(123)
    deepspeed.init_distributed(dist_backend="nccl", auto_mpi_discovery=False)
    topology = PipeModelDataParallelTopology(num_pp=1, num_mp=1, num_dp=1)
    mpu.initialize_model_parallel(1, topology=topology)
    checkpointing.mpu = mpu
    mpu.model_parallel_cuda_manual_seed(123)
    try:
        results = {name: roundtrip(flag, topology) for name, flag in [("shared", False), ("per_head", True)]}
        Path("/results/compat.json").write_text(json.dumps(results, indent=2) + "\n")
    finally:
        mpu.destroy_model_parallel()
        dist.destroy_process_group()

# Per-head Q/K normalization review

Reviewed `qk_norm_weight_per_head` at `63ce9ce` against `upstream/main` at `f75b29d`. The tested working tree includes the checkpoint metadata, the Hugging Face export guard and the consolidated Q/K normalization tests. The review covers argument validation, normalization and gradients, tensor-parallel sharding, optimizer grouping, native save and resume, and Hugging Face export. [Revisions](runs/cpu-VA7EqsUX/revisions.txt) · [Tested patch](runs/cpu-VA7EqsUX/working-tree.patch)

## Hugging Face export

GPT-NeoX, Llama and Mistral exports now reject `qk_norm_weight_per_head: true`. The error names the target and explains that it would discard the learned per-head query and key normalization parameters. The H100 probe trained a two-layer FP32 model for two steps, saved the checkpoint and verified that GPT-NeoX export raised the error before creating the destination directory. [Converter guard](https://github.com/aflah02/gpt-neox/blob/862016a8e9a1409a1922c658a2c331451652c414/tools/ckpts/convert_neox_to_hf.py#L315) · [Verified rejection](runs/export-2LTKrxKd/export.json)

Before the guard, the GPT-NeoX converter exported a two-layer FP32 checkpoint containing eight learned Q/K weight and bias tensors. Over 12 fixed tokens, the largest absolute logit difference from NeoX was **0.325038**. Disabling only Q/K normalization in the native model reduced the difference to **2.38 × 10⁻⁷**. Two runs reproduced both values. [Original numerical comparison](runs/export-tdgzrVYl/export.json)

## Native training and resume

The public trainer ran three optimizer steps on a two-layer, width-128 model with WikiText-2, gradient accumulation and clipping. Every head's Q/K parameters changed during training. Each saved shard had the expected number of local heads. Reloading step 2 with the original configuration reproduced the logged step 3 loss and the saved Q/K parameters exactly. [Training checks](training.py) · [Measurements by parameter](runs/training-sCFg6U6Z/summary.json)

| Configuration | Step 1 loss | Step 2 loss | Step 3 loss | Resumed step 3 loss | Largest resumed Q/K parameter difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| One H100, FP32, MHA, global attention, LayerNorm with bias | 10.84997 | 10.63887 | 10.19757 | 10.19757 | 0 |
| Two H100s, BF16, GQA, FlashAttention, RMSNorm, tensor and sequence parallelism, activation checkpointing | 10.86618 | 10.64851 | 10.09709 | 10.09709 | 0 |

The current branch also wrote and reloaded both layouts on disk. With shared head weights it omitted `weight_per_head`, which represents the default. With independent head weights it stored `weight_per_head: true`. Both matching configurations restored all eight Q/K tensors exactly. Both opposite configurations failed during DeepSpeed tensor loading with the saved and requested shapes. [Checkpoint round trips](runs/compat-P4hukakZ/compat.json)

## Repository tests

The per-head cases now live in the [Q/K normalization suite](https://github.com/aflah02/gpt-neox/blob/862016a8e9a1409a1922c658a2c331451652c414/tests/unit/test_qk_norm.py). The existing two-rank gradient test constructs a GQA layer with two local query heads and one local KV head, checks BF16 outputs and gradients against FP32 references, and verifies tensor-parallel sharding and μP optimizer grouping. It covers bias-free LayerNorm, LayerNorm with bias and RMSNorm. Other cases exercise configuration errors, the shared-weight checkpoint default and all three export targets. The earlier, larger suite also compared with Transformers Cohere LayerNorm and checked full-model logits across tensor-parallel sizes. [Earlier CPU JUnit](runs/cpu-g11XclrG/pytest.xml)

The consolidated suite adds 10 pytest cases to the original 30 Q/K cases and reuses the existing distributed workers. All **40 Q/K tests passed** on two H100s. All **100 CPU regression tests passed**, including V normalization and Z-loss, which import helpers from the renamed module. [GPU JUnit](runs/gpu-unit-BGiGH4ze/pytest.xml) · [CPU JUnit](runs/cpu-VA7EqsUX/pytest.xml)

With the new flag omitted, **eight** MHA and GQA configurations produced bit-identical outputs, KV caches, input gradients and parameter gradients to upstream main. With the flag enabled, **four** additional tests checked cached decoding with distinct head weights across LayerNorm, RMSNorm, MHA and GQA. Incremental outputs matched full-sequence outputs, and appending a token preserved every previous cache entry exactly. [Upstream comparison](runs/defaults-AizfBqM2/console.log) · [Cache tests](runs/defaults-AizfBqM2/cache.xml)

## Reproduce

From the GPT-NeoX checkout at `862016a`, clone this suite under `logs/` on first use. Each command creates a fresh directory under `runs/` containing its source revisions, working-tree patch, image digest, console output and exit code. The test image used PyTorch 2.3.0a0, CUDA 12.3, DeepSpeed 0.16.5 and Transformers 4.51.3. The export profile exits nonzero when the exported logits fail the native comparison. [Runner](run.sh) · [Image digest](runs/cpu-ROa24lsx/image.txt)

```bash
git clone https://github.com/aflah02/QKNormWeightperHeadTesting-NeoX logs/qk_norm_weight_per_head_testing
bash logs/qk_norm_weight_per_head_testing/run.sh cpu
bash logs/qk_norm_weight_per_head_testing/run.sh defaults
bash logs/qk_norm_weight_per_head_testing/run.sh gpu-unit
bash logs/qk_norm_weight_per_head_testing/run.sh training
bash logs/qk_norm_weight_per_head_testing/run.sh compat
bash logs/qk_norm_weight_per_head_testing/run.sh export
```

The runner uses the local `eleutherai/gpt-neox:main-te` Docker image and temporary source and checkpoint directories. The training profile reads the prepared dataset from `logs/inter_document_attention_1b_smoke/data/`. The defaults profile reuses the existing [upstream comparison](https://github.com/aflah02/PostRoPEQKNormTesting-NeoX/blob/4bfc8f046bd812eae89356fe25045884709659d6/defaults.py).

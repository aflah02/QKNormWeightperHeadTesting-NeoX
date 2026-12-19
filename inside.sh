#!/usr/bin/env bash
set -euo pipefail
suite=/checkout/logs/qk_norm_weight_per_head_testing
work=$(mktemp -d)
revision=$(head -1 /results/revisions.txt)
git archive "$revision" | tar -x -C "$work"
cd "$work"
if [[ -s /results/working-tree.patch ]]; then git apply /results/working-tree.patch; fi
export GIT_DIR=/checkout/.git GIT_WORK_TREE="$work" PYTHONPATH="$work"
python - <<'PY'
import platform
from importlib.metadata import version
import torch
print("Python", platform.python_version(), "Torch", torch.__version__, "CUDA", torch.version.cuda,
      "DeepSpeed", version("deepspeed"), "Transformers", version("transformers"))
print("GPUs", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
PY
case "$1" in
  defaults)
    base=$(mktemp -d)
    git archive "$(tail -1 /results/revisions.txt)" | tar -x -C "$base"
    comparison=/checkout/logs/post_rope_qk_norm_testing/defaults.py
    PYTHONPATH="$base" python "$comparison" record "$base/reference.pt"
    python "$comparison" compare "$base/reference.pt"
    exec python -m pytest -c tests/pytest.ini -p no:cacheprovider --junitxml=/results/cache.xml -q \
      "$suite/test_cache.py" ;;
  cpu)
    exec python -m pytest -c tests/pytest.ini -p no:cacheprovider --junitxml=/results/pytest.xml -q -ra \
      tests/unit/test_{qk_norm,v_norm,weight_decay_exclude,parameterization,convert_neox_to_hf_pipeline}.py \
      tests/model/test_z_loss.py ;;
  gpu-unit)
    exec python -m pytest -c tests/pytest.ini -p no:cacheprovider --junitxml=/results/pytest.xml -q -ra \
      tests/unit/test_qk_norm.py ;;
  training)
    export PYTHONPATH="$work:/checkout/logs/weight_decay_exclude_testing/moe_packages"
    data=/checkout/logs/inter_document_attention_1b_smoke/data
    mkdir -p data
    cp "$data"/gpt2-{vocab.json,merges.txt} data/
    for ext in idx bin; do cp "$data/wikitext2_raw/wikitext2_raw_text_document.$ext" "data/wiki.$ext"; done
    exec python "$suite/training.py" ;;
  export)
    exec torchrun --nnodes=1 --nproc-per-node=1 --master-addr=127.0.0.1 --master-port=29557 "$suite/export.py" ;;
  compat)
    exec torchrun --nnodes=1 --nproc-per-node=1 --master-addr=127.0.0.1 --master-port=29557 "$suite/compat.py" ;;
esac

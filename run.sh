#!/usr/bin/env bash
set -euo pipefail
suite=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$suite/../.." && pwd)
mode=${1:?choose cpu, defaults, gpu-unit, training, export, or compat}
image=${NEOX_IMAGE:-eleutherai/gpt-neox:main-te}
case "$mode" in
  cpu|defaults) devices=(--env NVIDIA_VISIBLE_DEVICES=void --env CUDA_VISIBLE_DEVICES=) ;;
  training|gpu-unit) devices=(--gpus "\"${NEOX_GPU_DEVICES:-device=0,1}\"") ;;
  export|compat) devices=(--gpus "${NEOX_EXPORT_DEVICE:-device=0}") ;;
  *) echo "Unknown test group $mode" >&2; exit 2 ;;
esac
mkdir -p "$suite/runs"
run=$(mktemp -d "$suite/runs/$mode-XXXXXXXX")
git -C "$repo" rev-parse HEAD upstream/main > "$run/revisions.txt"
git -C "$repo" diff --binary HEAD > "$run/working-tree.patch"
docker image inspect --format '{{.Id}} {{json .RepoDigests}}' "$image" > "$run/image.txt"
owner="$(id -u):$(id -g)"
if [[ $(docker info --format '{{json .SecurityOptions}}') == *'"name=rootless"'* ]]; then
  owner=0:0
fi
echo "Writing $run"
set +e
docker run --rm --network none --shm-size=2g --user "$owner" "${devices[@]}" \
  --volume "$repo:/checkout:ro" --volume "$run:/results" --workdir /checkout \
  --env HOME=/tmp --env PYTHONDONTWRITEBYTECODE=1 --env OMP_NUM_THREADS=1 \
  --env WANDB_MODE=disabled --env HF_HUB_OFFLINE=1 \
  --env GIT_CONFIG_COUNT=1 --env GIT_CONFIG_KEY_0=safe.directory --env 'GIT_CONFIG_VALUE_0=*' \
  --entrypoint bash "$image" /checkout/logs/qk_norm_weight_per_head_testing/inside.sh "$mode" \
  2>&1 | tee "$run/console.log"
status=("${PIPESTATUS[@]}")
set -e
echo "${status[0]}" > "$run/exit_code"
if (( status[0] )); then exit "${status[0]}"; fi
exit "${status[1]}"

#!/usr/bin/env bash
# tmux-managed, serial, bounded. Launch from anywhere; pass a new run directory.
set -euo pipefail
D=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export VLM_INPUTS=$(realpath -m -- "${VLM_INPUTS:-$D/.inputs}")
out=${1:?usage: bash multimodal_experiment_v2/run.sh NEW_RUN_DIR}
out=$(realpath -m -- "$out")
[[ $out != / ]]
mkdir -- "$out"
exec > >(tee -a "$out/pipeline.log") 2>&1
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
py=${VLM_PYTHON:-python3}
printf 'START %s pid=%s\n' "$(date --iso-8601=seconds)" "$$"
printf 'running\n' > "$out/state.txt"
for item in "$VLM_INPUTS/"{demo,tennis}.mp4; do test -s "$item"; done
fail=0
stage(){
  local key=$1 sec=$2 file=$3
  shift 3
  printf '%s start %s\n' "$(date --iso-8601=seconds)" "$key"
  if "$py" "$D/guard.py" "$out/$key.guard.json" "$sec" "$py" -u "$D/$file" "$@" > "$out/$key.log" 2>&1; then
    printf '%s OK %s\n' "$(date --iso-8601=seconds)" "$key"
    return 0
  else
    printf '%s FAILED %s (see child log and guard receipt)\n' "$(date --iso-8601=seconds)" "$key"
    fail=1
    return 1
  fi
}
# Signed ChartQA URLs are time-limited. Freeze byte hashes before any score is computed.
if ! stage materialize 480 freeze_data.py materialize --run "$out"; then
  printf 'Data materialization failed; continue independent video and training probes.\n'
fi
stage video 200 video_probe.py "$out/video.jsonl" || true
stage lora 300 train_probe.py lora "$out/lora.jsonl" || true
stage merger 360 train_probe.py merger "$out/merger.jsonl" || true
if [[ -s $out/manifest.json ]]; then
  stage images 2100 image_baseline.py "$out" || true
fi
if ! "$py" "$D/summarize.py" "$out"; then fail=1; fi
if [[ $fail == 0 ]]; then state=complete; else state=partial_or_failed; fi
printf '%s\n' "$state" > "$out/state.txt"
printf 'END %s state=%s report=%s\n' "$(date --iso-8601=seconds)" "$state" "$out/REPORT.md"
exit "$fail"

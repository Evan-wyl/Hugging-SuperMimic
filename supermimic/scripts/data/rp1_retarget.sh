#!/bin/bash
# G1 -> RP1 retarget with human-humanoid-tools' robot-to-robot IK (R2R).
# HHT=<checkout> bash supermimic/scripts/data/rp1_retarget.sh <G1 CSV dir> <out dir> [source fps]
set -euo pipefail
IN=$(realpath "${1:?G1 CSV dir}")
OUT=$(realpath -m "${2:?out dir}")
SFPS=${3:-50}
HHT=$(realpath "${HHT:?set HHT to a human-humanoid-tools checkout}")
PY=$(realpath -sm "${HHT_PYTHON:-$HHT/.venv/bin/python}")
package_dir=$(realpath "$(dirname "$0")/../..")

G1_MESHES=$(realpath -e "${G1_MESHES:-$package_dir/../data/g1_description/meshes}")
RP1_MESHES=$(realpath -e "${RP1_MESHES:-$package_dir/assets/rp1_28dof_mjlab/meshes}")
R=$(mktemp -d)
trap 'rm -rf -- "$R"' EXIT
for robot in g1 rp1; do
  mkdir -p "$R/$robot"
  cp "$package_dir/assets/hhtools_robots/$robot/"* "$R/$robot/"
done
ln -s "$G1_MESHES" "$R/g1/meshes"
ln -s "$RP1_MESHES" "$R/rp1/meshes"
export HHTOOLS_ROBOT_PATH=$R PYTHONUNBUFFERED=1

shopt -s nullglob
shards=("$IN"/shard_*/)
if (( ${#shards[@]} == 0 )); then shards=("$IN/./"); fi
for shard in "${shards[@]}"; do
  dest="$OUT/$(basename "$shard")"
  mkdir -p "$dest"
  status=0
  for try in 1 2 3 4 5; do
    if (cd "$HHT" && "$PY" scripts/batch_r2r_retarget.py --source-robot g1 --target-robot rp1 --in "$shard" --out "$dest" \
        --profile mimic --backend newton --source-fps "$SFPS" --fps 50 --ik-iterations 24 --skip-existing --in-process \
        --failure-log "$dest/failures.jsonl" >> "$dest/log.txt" 2>&1); then
      status=0
      break
    else
      status=$?
      echo "try $try exit $status" >> "$dest/log.txt"
    fi
  done
  if (( status != 0 )); then
    echo "RP1 retarget failed: $dest/log.txt" >&2
    exit "$status"
  fi
  echo "$(basename "$dest"): $(find "$dest" -name '*.csv' -size +0 | wc -l) clips"
done

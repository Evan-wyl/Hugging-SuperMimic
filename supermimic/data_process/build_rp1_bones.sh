#!/bin/bash
# Build RP1 BONES from a converted 50 Hz G1 BONES library, following PartyMimic's rp1_full.
# HHT=<checkout> bash supermimic/data_process/build_rp1_bones.sh [G1 NPZ dir] [RP1 NPZ dir] [work dir]
set -euo pipefail
: "${HHT:?set HHT to a human-humanoid-tools checkout}"
repo=$(realpath "$(dirname "$0")/../..")
g1=$(realpath "${1:-$repo/supermimic/data/motions/g1_bones_full}")
rp1=$(realpath -m "${2:-$repo/supermimic/data/motions/rp1_bones_full}")
work=$(realpath -m "${3:-$repo/supermimic/data/raw/rp1_full}")
HHT=$(realpath -e "$HHT")
export HHT
cd "$repo"
if [[ $g1 == "$rp1" ]]; then
  echo "Choose separate G1 input and RP1 output directories." >&2
  exit 1
fi
P=${P:-4}
read -r -a gpus <<< "${GPUS:-0}"
read -r -a python <<< "${PYTHON:-uv run python}"
scripts=supermimic/data_process

shopt -s nullglob
mkdir -p "$work/orig"
have_originals=false
for clip in "$g1"/*.npz; do
  [[ $clip == *_M.npz ]] && continue
  ln -sfn "$clip" "$work/orig/$(basename "$clip")"
  have_originals=true
done
if ! "$have_originals"; then
  echo "No original G1 BONES clips found in $g1" >&2
  exit 1
fi
"${python[@]}" -m supermimic.data_process.rp1_data g1csv "$work/orig" "$work/g1csv" --shards "$P"

pids=()
for shard in "$work/g1csv"/shard_*/; do
  gpu=${gpus[$(( ${#pids[@]} % ${#gpus[@]} ))]}
  CUDA_VISIBLE_DEVICES=$gpu bash "$scripts/rp1_retarget.sh" "$shard" "$work/rp1csv/$(basename "$shard")" 50 &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
  wait "$pid" || failed=1
done
if (( failed )); then exit 1; fi

"${python[@]}" -m supermimic.data_process.rp1_data npz "$work/rp1csv" "$rp1"
"${python[@]}" -m supermimic.data_process.rp1_data mirror "$rp1" "$g1"

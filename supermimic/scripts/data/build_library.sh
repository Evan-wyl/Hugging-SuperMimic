#!/bin/bash
# Rebuild the PartyMimic training libraries and Extreme test sets.
set -euo pipefail
cd "$(dirname "$0")/../../.."

usage() {
  cat <<'USAGE'
Usage: bash supermimic/scripts/data/build_library.sh <stage> [stage ...]
  g1                       Build g1_mix and extreme_g1
  lafan bones kungfu xtreme mix   Run individual G1 stages
  datacard_g1              Download the Unitree G1 MJCF and meshes for diversity analysis
  bones_full               Build the full G1 BONES-SEED library
  rp1                      Retarget g1_mix and extreme_g1 to RP1
  rp1_full                 Retarget the full G1 BONES-SEED library
  rp1_md                   Retarget the frozen MotionDecode splits to RP1

RP1 stages need HHT, an installed human-humanoid-tools checkout.
rp1_md also needs SIM2REAL, with the G1 MotionDecode datasets already downloaded.
Set LAFAN_G1_DIR to use an existing directory of G1 LAFAN1 CSV files.
BONES-SEED reuses CSVs under data/raw/bones/g1 when available. If a download is
needed, use HF_TOKEN or log in with hf auth login.
USAGE
}

if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit 0; fi
if (( $# == 0 )); then usage >&2; exit 2; fi
for stage in "$@"; do
  case "$stage" in
    g1|datacard_g1|lafan|bones|kungfu|xtreme|mix|bones_full|rp1|rp1_full|rp1_md) ;;
    *) echo "Unknown build stage: $stage" >&2; usage >&2; exit 2 ;;
  esac
done

read -r -a python <<< "${PYTHON:-uv run python}"
read -r -a gpus <<< "${GPUS:-0}"
hf=(uvx --from huggingface_hub hf download --repo-type dataset)
tools=supermimic/data_process
scripts=supermimic/scripts/data
raw=data/raw
motions=data/motions
testsets=data/testsets
lafan_repo=lvhaidong/LAFAN1_Retargeting_Dataset
shards=${P:-4}
shopt -s nullglob

log() { echo "[$(date '+%F %T')] $*"; }

publish_directory() {
  local source=$1 destination=$2 backup
  if [[ ! -e $destination && ! -L $destination ]]; then
    mv -T -- "$source" "$destination"
    return
  fi
  backup=$(mktemp -d "${destination}.previous.XXXXXXXX")
  if ! mv -T -- "$destination" "$backup/previous"; then
    rmdir -- "$backup"
    return 1
  fi
  if ! mv -T -- "$source" "$destination"; then
    if mv -T -- "$backup/previous" "$destination"; then
      rmdir -- "$backup"
    else
      echo "Previous output is available at $backup/previous." >&2
    fi
    return 1
  fi
  rm -rf -- "$backup"
}

datacard_g1() (
  local revision=1a37b051a10be723405b7ed6dc839361af036d88
  local destination=data/unitree_mujoco_g1
  if [[ -s $destination/g1_29dof.xml ]]; then exit 0; fi
  mkdir -p data
  local staging
  staging=$(mktemp -d data/.unitree_g1.XXXXXXXX)
  trap 'rm -rf -- "$staging"' EXIT
  curl -fsSL --retry 5 "https://codeload.github.com/unitreerobotics/unitree_mujoco/tar.gz/$revision" |
    tar -xz -C "$staging" --strip-components=3 "unitree_mujoco-$revision/unitree_robots/g1"
  test -s "$staging/g1_29dof.xml"
  mv -T -- "$staging" "$destination"
)

lafan() {
  local source=${LAFAN_G1_DIR:-data/lafan1_g1}
  local clips=("$source"/*.csv)
  log "LAFAN1 G1"
  if [[ -z ${LAFAN_G1_DIR:-} ]] && (( ${#clips[@]} == 0 )); then
    source=$raw/lafan1/g1
    clips=("$source"/*.csv)
    if (( ${#clips[@]} == 0 )); then
      "${hf[@]}" "$lafan_repo" --include 'g1/*.csv' --local-dir "$raw/lafan1"
      clips=("$source"/*.csv)
    fi
  fi
  if (( ${#clips[@]} == 0 )); then
    echo "No G1 LAFAN1 CSVs in $source." >&2
    return 1
  fi
  log "Converting G1 LAFAN1 CSVs from $source"
  "${python[@]}" -m supermimic.data_process.prep_motions --format lafan_g1 \
    --src "$source" --out "$motions/g1/lafan"
}

bones() (
  local list=manifests/bones_seed_div10k.txt
  local out=$motions/g1/bones
  local opts=()
  if [[ ${1:-} == full ]]; then
    list=manifests/bones_seed_full_f.txt
    out=$motions/g1_bones_full
    opts=(--lean --workers "${WORKERS:-16}")
  fi
  log "BONES-SEED G1 using $list"
  local entry missing
  missing=$(mktemp)
  trap 'rm -f -- "$missing"' EXIT
  while IFS= read -r entry || [[ -n $entry ]]; do
    [[ -n $entry ]] || continue
    if [[ ! -f $raw/bones/$entry || ! -r $raw/bones/$entry ]]; then
      printf '%s\n' "$entry"
    fi
  done < "$list" > "$missing"
  if [[ -s $missing ]]; then
    if [[ -L $raw/bones/g1 ]]; then
      echo "Linked BONES-SEED directory $raw/bones/g1 is missing readable CSVs from $list:" >&2
      head -n 5 "$missing" >&2
      return 1
    fi
    mkdir -p "$raw/bones"
    if [[ ! -s $raw/bones/g1.tar.gz ]]; then
      "${hf[@]}" bones-studio/seed g1.tar.gz --local-dir "$raw/bones"
    fi
    log "Extracting $(wc -l < "$missing") missing BONES-SEED CSVs from $raw/bones/g1.tar.gz"
    tar -xzf "$raw/bones/g1.tar.gz" -C "$raw/bones" --keep-old-files --verbatim-files-from -T "$missing"
  else
    log "Reusing BONES-SEED CSVs under $raw/bones/g1"
  fi
  "${python[@]}" -m supermimic.data_process.prep_motions --format bones \
    --src "$raw/bones" --list "$list" --out "$out" "${opts[@]}"
)

bones_full() { bones full; }

kungfu() {
  log "KungfuAthlete G1 train and Extreme holdout"
  "${hf[@]}" LuluCao/KungfuAthleteBot --local-dir "$raw/kungfu" \
    --include 'kungfu_athlete_for_g1_29dof/datasets/org_smooth/*.npz' --include 'Action File Title.csv'
  local source=$raw/kungfu/kungfu_athlete_for_g1_29dof/datasets/org_smooth
  local clean=$raw/kungfu/clean
  "${python[@]}" -m supermimic.data_process.kungfu qa \
    "$source" "$raw/kungfu/Action File Title.csv" "$raw/kungfu/qa.json"
  "${python[@]}" -m supermimic.data_process.kungfu write \
    "$raw/kungfu/qa.json" manifests/kungfu_split.json "$clean"
  "${python[@]}" -m supermimic.data_process.prep_motions \
    --src "$clean/train_q50" --fps-in 50 --out "$motions/g1/kungfu"
  test -s "$clean/test_any4hdmi/motion-list.txt"
  mkdir -p "$testsets"
  publish_directory "$clean/test_any4hdmi" "$testsets/extreme_g1"
  log "G1 Extreme: $(wc -l < "$testsets/extreme_g1/motion-list.txt") clips"
}

xtreme() {
  log "XtremeMotion G1"
  local source=$raw/xtreme/xtreme_motion.npz
  local checksum=efc8f7fa86df93f00c371d3e9d7d4183d4c72e8dfd08056bd4ddea69fd6d4155
  mkdir -p "$raw/xtreme"
  if ! printf '%s  %s\n' "$checksum" "$source" | sha256sum --status -c; then
    curl -fsSL --retry 5 -o "$source" \
      'https://drive.usercontent.google.com/download?id=1-LXEmUfW80BXYQ0tAZx341PzY8u14Z9Q&export=download&confirm=t'
  fi
  printf '%s  %s\n' "$checksum" "$source" | sha256sum -c
  "${python[@]}" "$tools/xtreme.py" "$source" "$motions/g1/xtreme"
}

fetch_kneel_crawl() (
  local robot destination
  local missing=() clips=()
  for robot in g1 rp1; do
    destination=$motions/$robot/kneel_crawl
    clips=("$destination"/*.npz)
    if (( ${#clips[@]} == 0 )); then
      missing+=("$robot")
    elif (( ${#clips[@]} != 56 )); then
      echo "Expected 56 clips in $destination, found ${#clips[@]}." >&2
      exit 1
    fi
  done
  if (( ${#missing[@]} == 0 )); then exit 0; fi
  log "PartyMimic kneel and crawl motions"
  local revision=b8836053acb2f096477b896dd5231e498f073aa9
  local staging checkout
  mkdir -p "$motions"
  staging=$(mktemp -d "$motions/.kneel_crawl.XXXXXXXX")
  trap 'rm -rf -- "$staging"' EXIT
  checkout=$staging/PartyMimic
  git init -q "$checkout"
  git -C "$checkout" remote add origin https://github.com/Roboparty/PartyMimic.git
  git -C "$checkout" config remote.origin.promisor true
  git -C "$checkout" config remote.origin.partialclonefilter blob:none
  git -C "$checkout" sparse-checkout set --no-cone '/assets/motions/kneel_crawl/'
  git -C "$checkout" fetch --quiet --depth=1 --filter=blob:none origin "$revision"
  git -C "$checkout" checkout --quiet --detach FETCH_HEAD

  local source=$checkout/assets/motions/kneel_crawl
  local g1_clips=("$source/g1/"*.npz)
  local rp1_clips=("$source/rp1/"*.npz)
  if (( ${#g1_clips[@]} != 56 || ${#rp1_clips[@]} != 56 )); then
    echo "Expected 56 G1 and 56 RP1 clips in the PartyMimic snapshot." >&2
    exit 1
  fi
  for robot in "${missing[@]}"; do
    mkdir -p "$motions/$robot"
    mv -T -- "$source/$robot" "$motions/$robot/kneel_crawl"
  done
)

mix() (
  fetch_kneel_crawl
  mkdir -p "$motions"
  local build source clip target
  local clips=()
  build=$(mktemp -d "$motions/.g1_mix.XXXXXXXX")
  trap 'rm -rf -- "$build"' EXIT
  for source in "$motions/g1/"{lafan,bones,kungfu,xtreme,kneel_crawl}; do
    clips=("$source"/*.npz)
    if (( ${#clips[@]} == 0 )); then
      echo "No motions in $source. Build that source before running mix." >&2
      exit 1
    fi
    for clip in "${clips[@]}"; do
      if [[ ! -f $clip || ! -r $clip ]]; then
        echo "Unreadable motion: $clip" >&2
        exit 1
      fi
      if [[ -L $build/${clip##*/} ]]; then
        echo "Duplicate motion filename: ${clip##*/} (from $clip)" >&2
        exit 1
      fi
      # Both the staging directory and the final directory live directly under motions.
      target=$(realpath -e --relative-to="$build" "$clip")
      ln -s -- "$target" "$build/${clip##*/}"
    done
  done
  publish_directory "$build" "$motions/g1_mix"
  clips=("$motions/g1_mix"/*.npz)
  log "G1 library $motions/g1_mix: ${#clips[@]} clips"
)

g1() { lafan; bones; kungfu; xtreme; mix; }

prepare_retarget() {
  : "${HHT:?set HHT to an installed human-humanoid-tools checkout}"
  if [[ -z ${G1_MESHES:-} && ! -d data/g1_description/meshes ]]; then
    "${hf[@]}" "$lafan_repo" --include 'robot_description/g1/meshes/*' --local-dir "$raw/lafan1"
    export G1_MESHES="$PWD/$raw/lafan1/robot_description/g1/meshes"
  fi
}

retarget() {
  local input=$1 output=$2 fps=$3 shard gpu pid
  local pids=() failed=0
  local inputs=("$input"/shard_*/)
  if (( ${#inputs[@]} == 0 )); then
    echo "No retargeting shards in $input" >&2
    return 1
  fi
  for shard in "${inputs[@]}"; do
    shard=${shard%/}
    gpu=${gpus[$(( ${#pids[@]} % ${#gpus[@]} ))]}
    CUDA_VISIBLE_DEVICES=$gpu bash "$scripts/rp1_retarget.sh" "$shard" "$output/${shard##*/}" "$fps" &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
  done
  return "$failed"
}

rp1() {
  local work=$raw/rp1
  local g1_mix=("$motions/g1_mix"/*.npz)
  if (( ${#g1_mix[@]} == 0 )) || [[ ! -s $testsets/extreme_g1/motion-list.txt ]]; then
    echo "Build g1_mix and extreme_g1 with the g1 stage first." >&2
    return 1
  fi
  fetch_kneel_crawl
  prepare_retarget
  "${python[@]}" -m supermimic.data_process.rp1_data g1csv "$motions/g1_mix" "$work/g1csv" --shards "$shards"
  retarget "$work/g1csv" "$work/rp1csv" 50
  "${python[@]}" -m supermimic.data_process.rp1_data npz "$work/rp1csv" "$motions/rp1_mix"
  cp -- "$motions/rp1/kneel_crawl/"*.npz "$motions/rp1_mix/"
  "${python[@]}" -m supermimic.data_process.rp1_floor "$work/floor_library.json" "$motions/rp1_mix"

  "${python[@]}" -m supermimic.data_process.prep_motions \
    --src "$testsets/extreme_g1/motions" --fps-in 50 --out "$work/extreme_npz"
  "${python[@]}" -m supermimic.data_process.rp1_data g1csv "$work/extreme_npz" "$work/extreme_g1csv" --shards "$shards"
  retarget "$work/extreme_g1csv" "$work/extreme_rp1csv" 50
  "${python[@]}" -m supermimic.data_process.rp1_data hdxset \
    "$work/extreme_rp1csv" "$testsets/extreme_g1" "$testsets/extreme_rp1"
  "${python[@]}" -m supermimic.data_process.rp1_floor "$work/floor_extreme.json" "$testsets/extreme_rp1"
}

rp1_full() {
  prepare_retarget
  bash "$scripts/build_rp1_bones.sh"
}

rp1_md() {
  : "${SIM2REAL:?set SIM2REAL to the sim2real checkout with datasets/motiondecode}"
  local md work=$raw/rp1 sources
  md=$(realpath -e "$SIM2REAL/datasets/motiondecode")
  sources=$(python3 - "$md" <<'PY'
import csv
import sys
from pathlib import Path

root = Path(sys.argv[1])
for split in ("locomotion", "manipulation", "ground", "dance"):
    with (root / split / "selection_manifest.csv").open(newline="") as manifest:
        for row in csv.DictReader(manifest):
            print("samples/" + row["path"])
PY
  )
  if [[ -z $sources ]]; then
    echo "No MotionDecode selections in $md" >&2
    return 1
  fi
  local includes=()
  mapfile -t includes <<< "$sources"
  prepare_retarget
  "${hf[@]}" CMRobot/MotionDecode "${includes[@]}" --local-dir "$raw/motiondecode"
  "${python[@]}" -m supermimic.data_process.rp1_data md_in "$work/md_g1csv" \
    --shards "$shards" --md "$md" --md-src "$PWD/$raw/motiondecode/samples"
  retarget "$work/md_g1csv" "$work/md_rp1csv" 120
  "${python[@]}" -m supermimic.data_process.rp1_data testset "$work/md_rp1csv" \
    "$(dirname "$md")/motiondecode_rp1" --md "$md"
}

for stage in "$@"; do "$stage"; done

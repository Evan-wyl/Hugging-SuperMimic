# Hugging-SuperMimic

The training package ports PartyMimic's mjlab/MuJoCo Warp simulation, differentiable world-model training, and CUDA acceleration. Hydra instantiates the environment and MDP configuration, reusable terms, model factories and trainer from the recipe's `_target_` entries.

## Train

On Linux with a CUDA 12.8 capable NVIDIA driver, run this from the project root.

```bash
uv sync
```

The four standard tracking recipes use the base dependencies. To also install FSQ support
for the universal-token recipe and ONNX export tools, run:

```bash
uv sync --extra token --extra export
```

You can pass just `--extra token` for FSQ or `--extra export` for ONNX export.

Use the same 50 Hz motion library as the PartyMimic baseline. The `g1mj` robot uses the G1 asset supplied by mjlab.
The G1 experiment files default to `data/lafan1_g1`, and the RP1 and RP1H experiment
files default to `data/rp1_motions`. These paths are relative to the project root.
Set `manager_env.commands.motion.motion_dir` to use another library.
Set `HSM_LAZY_FK=1` to compute reference body states on demand or
`HSM_LAZY_FK=0` to precompute them.

```bash
uv run python -m supermimic.train exp=tracking/g1_joint \
  manager_env.commands.motion.motion_dir=/path/to/g1_npz run.log_dir=logs/g1_joint

uv run python -m supermimic.train exp=tracking/g1_sparse5 \
  manager_env.commands.motion.motion_dir=/path/to/g1_npz run.log_dir=logs/g1_sparse5
```

Without an explicit `run.log_dir`, runs are saved under
`${base_dir}/${project_name}/${exp_base}_${exp_var}-${timestamp}`.
The tracking recipes use `G1_Track`, `RP1_Track`, or `RP1H_Track` as their project.
For example, `exp=tracking/g1_joint exp_var=seed0` uses
`logs/G1_Track/tracking/g1_joint_seed0-<timestamp>/`.
Use `run.log_dir` to choose an exact directory, including when resuming a run.

Append `--cfg job --resolve` to inspect the composed configuration. Reference sampling starts at the next control frame. Set `manager_env.commands.motion.num_future_frames` for the number of frames and `manager_env.commands.motion.dt_future_ref_frames` for their spacing, a multiple of the 0.02 s control period. Model and update settings are composed under `algo.config`. Set `runtime.pipeline=true` for the copied two-GPU path.

The environment groups compose reusable YAML terms under `manager_env/{observations,rewards,terminations,events,commands,actions}/terms/`. Each group includes named terms at its own level with `@_here_`. Policy, critic, and tokenizer observations declare their ordered terms separately. Motion command terms are composed at `manager_env.commands.motion`. For example, set `manager_env.rewards.root_position.weight=0.4` or `'manager_env.events.physics_material.params.friction_range=[0.35,0.8]'`. Omit a non-required policy or critic term from the group's `defaults` to change the input layout. Omit a reward or event term to disable its contribution. Checkpoints record the selected observation terms.

The experiment sets `actor_prop_history_length` and
`actor_actions_history_length`, both 10 by default. Policy observation terms
reference these values individually. Deployment retains the longer history
window, and the policy uses each term's configured number of recent frames.
The keypoint-error term still uses the newest frame.

The root position reward is declared under its own name.

```yaml
root_position:
  _target_: mjlab.managers.RewardTermCfg
  func: supermimic.envs.manager_env.mdp.rewards:tracking_kernel
  weight: 0.5
  params:
    std: 0.3
```

The reward group's `manager_env.rewards.std_scale` multiplies the training
kernel widths for body and root position and orientation.

Hydra composes the recipe and each model's `_target_` identifies its implementation. The trainer supplies runtime dimensions and resolves observation channels and event functions when building the GPU components. Built-in observation functions preserve the recorded input layout used by the evaluator and ONNX exporter.

| Read this part of the recipe | SuperMimic | SONIC |
|---|---|---|
| Experiment composition | `exp/tracking/g1_joint.yaml` | `exp/manager/universal_token/all_modes/sonic_release.yaml` |
| Algorithm settings | `algo/differentiable_imagination.yaml` | `algo/ppo_im_phc.yaml` |
| Actor and critic selection | `actor_critic/mlp.yaml` | `actor_critic/mlp.yaml` |
| Environment and term groups | `manager_env/base_env.yaml` | `manager_env/base_env.yaml` |

Paths in the table are relative to each project's `config/` directory. Both algorithm files declare `algo.config` in the YAML. SuperMimic composes its world model and auxiliary losses there for differentiable imagination.

```yaml
algo:
  config:
    actor:
      _target_: supermimic.models.networks.Policy
```

Inspect the full recipe with Hydra. Set `num_envs` at the top level to configure the environment count.

```bash
uv run python -m supermimic.train exp=tracking/g1_joint --cfg job
```

The shared action decoder is defined in `actor_critic/decoders/dyn_mlp.yaml`.
Its `module_config_dict.layer_config.hidden_dims` sets the hidden widths.
Select the attention tokenizer with `actor_critic/encoders@algo.config.actor.backbone.encoders.reference=xattn`.

The world model is selected from `world_model/structured_mlp.yaml`. Its
network target and architecture live under `algo.config.world_model.params`.
The encoder, decoder, critic backbone, and world model expose layer widths and
activations in `module_config_dict.layer_config`. The training entry supplies
the runtime widths referenced by `input_dim` and `output_dim`.

The algorithm file owns the updates under `algo.config.policy_update`,
`algo.config.critic_update`, and `algo.config.world_model_update`.
For example, set `algo.config.world_model_update.batch_size=64` to change
the world model's update batch size.

To resume, set `run.resume` to the previous run's `last.pt` and reuse its output directory and recipe. Use `run.init` to initialize a new run from an existing full checkpoint. The run stores the resolved Hydra configuration. Checkpoints keep the original
flat training arguments and include the configured architecture so evaluation
and ONNX export can reconstruct the policy. Load checkpoints saved with the configured
`actor.backbone.encoders` and `actor.backbone.decoders` layout.

### Finite scalar quantization

Use `--extra token` for training and evaluation with FSQ. The
`actor_critic/quantizers/fsq.yaml` configuration uses `vector_quantize_pytorch.FSQ`
with 32 levels per scalar and 32 scalars per token, without projection or packed indices.
For a 64-dimensional encoder output, set `actor.backbone.num_tokens` to 2 and
`actor.backbone.encoders.reference.latent_activation` to `identity` to pass both
tokens directly to FSQ. The defaults are one token and `tanh`.

### Project-page recipe with a motion prior

Build the prior from the same motion library used by the experiment.

```bash
uv run python -m supermimic.data_process.motion_prior \
  data/motions/g1_mix data/motions/g1_mix_prior.npz --robot g1mj

uv run python -m supermimic.train exp=tracking/g1_joint sampling=cover_with_prior \
  manager_env.commands.motion.motion_dir=data/motions/g1_mix \
  sampling.motion_prior=data/motions/g1_mix_prior.npz run.seed=0 run.log_dir=logs/g1_page
```

`cover_with_prior` selects the complete PartyMimic project-page recipe. It
enables Cover for resets and imagination starts and applies the accompanying
action lag, wrist reward, and domain-randomization overrides. The joint
experiment uses keypoint errors with this recipe. Select `exp=tracking/g1_sparse5`
to use the sparse5 observations with the same sampling and dynamics settings.

Both experiments default to `sampling: default` in their Hydra
`defaults`. To set a project-page recipe in an experiment, select
`/sampling: cover_with_prior` before the override entries and set the
experiment's motion directory and `sampling.motion_prior` path.

### RP1 joint tracking

The source tree includes the RP1 training MJCF and meshes under `supermimic/assets/rp1_28dof_mjlab/`.
Use motions in RP1 MJCF joint order, such as PartyMimic's bundled RP1 kneeling and crawling clips.

```bash
uv run python -m supermimic.train exp=tracking/rp1_joint \
  manager_env.commands.motion.motion_dir=/path/to/rp1_npz run.log_dir=logs/rp1_joint
```

### RP1H sparse5 grasping

The source tree includes the RP1H MJCF and meshes under `supermimic/assets/rp1_dh116s/`.
RP1H uses the RP1 motion joint order. A grasp-enabled training library must
contain frames that satisfy the stable two-hand grasp condition.

```bash
uv run python -m supermimic.train exp=tracking/rp1h_sparse5 \
  manager_env.commands.motion.motion_dir=/path/to/rp1_npz run.log_dir=logs/rp1h_base

uv run python -m supermimic.train exp=tracking/rp1h_sparse5 \
  manager_env.commands.motion.motion_dir=/path/to/rp1_npz \
  manager_env.events.grasp.params.grip=true algo.config.policy_update.kp_steps=0 \
  run.init=logs/rp1h_base/last.pt run.log_dir=logs/rp1h_grasp
```

### Terrain

The default ground is `plane`. Select `manager_env/terrain=clip_boxes` to load the
per-clip boxes from the motion directory. Both presets set
`manager_env.config.terrain_type`, which an experiment can also override directly.
Set `manager_env.config.terrain_scan.soft_edge_width` in meters to smooth the
height scan at box edges. Collision geometry uses the original boxes.

## Evaluate

Watch the checkpoints in a training run:

```bash
uv run python -m supermimic.evaluate --run_dir logs/g1_joint --motion_dir /path/to/heldout_npz --watch
```

### Interactive playback

Use a local checkpoint and a small directory of motions for the same robot.
The live viewer uses CUDA and loads the entire directory at startup.

```bash
uv run python -m supermimic.play --ckpt logs/g1_joint/last.pt \
  --motion_dir /path/to/g1_npz --viewer viser --num-steps-rollout 50
uv run python -m supermimic.play --ckpt logs/rp1_joint/last.pt \
  --motion_dir /path/to/rp1_npz --viewer native
```

The robot defaults to the training configuration. Use `--clip` with an NPZ
stem to select the initial motion and `--encoder` for a named encoder.
For FSQ checkpoints use `uv run --extra token`. The default viewer is
Viser. For live playback `--viewer auto` selects native when `DISPLAY` or
`WAYLAND_DISPLAY` is set and Viser otherwise.

With world-model weights, the second policy branch uses predicted states
to compute its own actions. Set `--num-steps-rollout 1` for one-step errors
or 50 for one second between synchronizations. The default is 1000000.
Use `--no-world-model` for policy-only evaluation.

**Viser** opens at [localhost](http://127.0.0.1:8080) by default. Enable
Play to begin. The blue overlay shows the reference and orange shows the
prediction. The panel compares body positions, root translation and joint
angles. Changing the motion, encoder or rollout length restarts the clip.
Seeking backwards uses cached frames and seeking forward simulates missing
frames in order. For a remote machine forward the port with
`ssh -L 8080:127.0.0.1:8080 user@host`.

**Native** uses the mjlab desktop window. Green shows the reference and
blue-purple shows the prediction. Space pauses or resumes, Right advances
one paused step, Enter resets and R toggles both overlays. The selected
clip restarts on termination.

For CPU replay of `evaluate --record` output, specify the recording's robot.
Recordings contain simulation and reference poses only. Viser displays a
flat ground plane without terrain boxes.

```bash
uv run python -m supermimic.play --traj traj.npz --robot g1mj
```

### Large motion libraries and checkpoint groups

Score one checkpoint on a directory of NPZ clips. The evaluator searches
subdirectories recursively and uses relative paths in the failure report.
Each group loads at most
20,000 clips and runs the longest clips first, using up to 8,192 parallel
worlds. Lower either limit to reduce memory use. Lazy forward kinematics
defaults to enabled for this command.

```bash
uv run python -m supermimic.utils.eval_chunks \
  --ckpt logs/g1_joint/last.pt --motion_dir data/motions/g1_bones_full \
  --group 20000 --worlds 8192 --out results/g1_full.json
```

The JSON reports the mean normalized return across clips, the failure count
and rate, and the fraction completed for each failed clip. Each clip runs
once from its first frame. Padding in the last chunk is excluded.

For a small motion library, evaluate several numbered checkpoints from the
same run in parallel. This uses the motion directory recorded by training.
The number of worlds equals the clip count times the group size times the
replica count.

```bash
uv run python -m supermimic.utils.eval_batch --run_dir logs/g1_joint --group 12 --reps 4
```

The default single replica shares `eval.csv` with the watcher. Use the same
motion set and evaluation settings when sharing this file. Four replicas
produce `eval_r4.csv` and `ckpt_*_eval_r4.json`. Each row reports the mean
number of failures across replicas and lists clips that failed at least
once. Subsequent runs skip iterations already in the selected CSV.

Both commands use deterministic evaluation settings with randomization
disabled. For multi-encoder checkpoints, use `uv run --extra token python`
and select `--encoder reference` or `--encoder keypoints`. The batch evaluator
keeps separate files for each encoder.

## Compare with PartyMimic

Use each repository's native evaluator on the same held-out motion directory.
Align the runs by checkpoint environment-step counts and the training CSV logs.
For detailed tracking metrics across SuperMimic checkpoints, use `supermimic.utils.eval_metrics`.

### Run paired G1 training

Run both implementations sequentially on the same GPU and from the same Python
environment. Choose independent training and holdout directories containing G1
NPZ clips. Keep slices of the same recording together when creating the split.

```bash
uv run python -m supermimic.utils.compare_training \
  --baseline-root /path/to/PartyMimic \
  --train-motions /path/to/train_npz --heldout-motions /path/to/heldout_npz \
  --out-dir results/g1_joint_pair_seed0 --seed 0 \
  --num-envs 64 --iterations 80 --ckpt-every 40 --log-every 5 --steady-from 20 \
  --preset compact
```

Use `--preset default` with the intended environment and iteration counts to
compare the default training recipe. Set `--interface sparse5` to compare the
sparse5 experiment. To compare the project-page recipe with Cover, supply
`--sampling cover_with_prior --motion-prior /path/to/train_prior.npz --pi-batch 1024`.
Build that prior from the same training directory passed to both trainers.
The compact preset reduces the networks,
rollout length, and batches for local verification. The comparison checks
the shared saved training arguments and evaluates pairs of checkpoints at
identical cumulative environment steps using each repository's native deterministic evaluator.
The paired report compares normalized returns and failed clip counts.

Each output directory contains the command and motion manifests, training
and evaluation logs, per-checkpoint metrics, and a combined report in JSON and
Markdown. The training process elapsed time includes initialization, warmup,
compilation and checkpoint writing. Steady throughput uses the interval from
the first log row at or after `--steady-from` to the final row. Set the interval
after compilation and confirm this in the captured graph timing and logs. GPU
memory is the peak observed in periodic process samples. With
`--target-return`, the JSON report includes the first evaluated checkpoint
meeting that threshold and its saved training time measured after collection
warmup.

The default cache mode gives each trainer fresh cache directories. Use
`--cache-mode shared` for inherited caches and repeat in reversed order with
`--supermimic-first` when studying warm throughput. Use a fresh output
directory per run and reserve the GPU for comparisons used to judge throughput.

## Offline data

### Rebuild the PartyMimic motion libraries

From the repository root, build the mixed G1 training library and the Extreme
holdout with the same sources and manifests as PartyMimic.

```bash
bash supermimic/scripts/data/build_library.sh g1
```

The output is `data/motions/g1_mix/` for training and
`data/testsets/extreme_g1/` for evaluation. To train on the mix,
set `manager_env.commands.motion.motion_dir=data/motions/g1_mix`.
The `lafan` stage checks `data/lafan1_g1/` and `data/raw/lafan1/g1/` for CSVs
before downloading. Set `LAFAN_G1_DIR` to select a different source directory.

The `bones` and `bones_full` stages reuse extracted CSVs in `data/raw/bones/g1/`.
For a local directory, missing clips are extracted from `data/raw/bones/g1.tar.gz`.
If `g1/` is a symlink, the script reports missing files and exits.
Downloading the 23.5 GB archive requires Hugging Face access.
Use `hf auth login` or provide `HF_TOKEN` after accepting the dataset terms.
The build also fetches the 56 PartyMimic kneeling and crawling clips and their
RP1 retargets from the pinned source revision into `data/motions/g1/kneel_crawl/` and
`data/motions/rp1/kneel_crawl/`.

Run the `kungfu` stage on its own to build the Extreme holdout and the
KungfuAthlete training clips. The entry point also exposes `lafan`, `bones`,
`xtreme`, `mix`, `bones_full`, `rp1`, `rp1_full` and `rp1_md`.

```bash
bash supermimic/scripts/data/build_library.sh kungfu
HHT=/path/to/human-humanoid-tools bash supermimic/scripts/data/build_library.sh rp1
```

Run the G1 build before `rp1`. For `rp1_full`, first run `bones_full`.
For `rp1_md`, set `SIM2REAL` to a checkout with the four frozen G1
MotionDecode splits already downloaded.

### Individual data tools

Convert G1 LAFAN1 CSVs with `--format lafan_g1`. The converter defaults to
`--robot g1mj`. Use `--preserve-tree` to keep source subdirectories and
`--lean` to store the root pose and joint positions at the output frame rate.
RP1 and RP1H share the R2R layout and use `supermimic.data_process.rp1_data npz`.

```bash
uv run python -m supermimic.data_process.prep_motions --format lafan_g1 \
  --src data/lafan1_g1 --out data/motions/g1/lafan
```

```bash
uv run python -m supermimic.data_process.prep_motions --help
uv run python -m supermimic.data_process.motion_prior /path/to/g1_npz /path/to/prior.npz --robot g1mj
```

To rebuild a G1 BONES-SEED subset, use the extracted root containing `g1/csv` and
the BONES-SEED metadata. Feature extraction runs on CPU and selection uses CUDA.

```bash
uv run python -m supermimic.data_process.bones_subset feat \
  /path/to/bones results/g1_subset/features.npz --meta /path/to/seed_metadata_v004.csv --workers 8
uv run python -m supermimic.data_process.bones_subset select \
  results/g1_subset/features.npz results/g1_subset/sources.txt --n 10000 --k 16384 --iters 25 --tau 0.5
uv run python -m supermimic.data_process.prep_motions --format bones --src /path/to/bones \
  --list results/g1_subset/sources.txt --out data/motions/g1_subset --lean --workers 8
```

For Parquet metadata, use `uv run --extra data` in the `feat` command.
To use the fixed PartyMimic subset, pass `--list manifests/bones_seed_div10k.txt`
to the conversion command.

To build RP1 BONES from converted 50 Hz G1 BONES NPZs, set `HHT` to an
installed human-humanoid-tools checkout. Put the G1 meshes under `data/g1_description/meshes`
or set `G1_MESHES` to their absolute path. The source tree includes the RP1 meshes under
`supermimic/assets/rp1_28dof_mjlab/meshes`. Set `RP1_MESHES` to use a different mesh directory.

```bash
HHT=/path/to/human-humanoid-tools bash supermimic/scripts/data/build_rp1_bones.sh \
  /path/to/g1_bones /path/to/rp1_bones /path/to/work
uv run python -m supermimic.data_process.terrain_infer \
  --robot rp1 --motion_dir /path/to/rp1_bones --dry_run
```

The BONES build follows PartyMimic's `rp1_full` route. Retarget original
clips, then mirror the clips whose G1 counterparts are in the input
library. Use a separate work directory for each library and reuse it to
resume the same build. The terrain dry run reports results without
modifying the library. PartyMimic's `rp1_floor.py` applies the KungfuAthlete
ground correction to `kf_*.npz` clips in its RP1 mixed library and
Extreme set.

### Coverage, deduplication and held-out splits

Use the same BONES feature archive and source lists as in subset selection.
The `md` command reads G1 qpos clips in the MotionDecode split directories.
The `md` command reads the frame rate from the split manifest and defaults
to 50 Hz when absent. The BONES `feat` command defaults to 120 Hz.
Both commands accept `--fps-in` to override the input frame rate.
The `cover` command computes nearest-window distances on CUDA in blocks of
queries and references to limit peak memory use.

```bash
uv run python -m supermimic.data_process.bones_subset md results/g1_subset/md.npz \
  --md /path/to/sim2real/datasets/motiondecode
uv run python -m supermimic.data_process.bones_subset cover \
  results/g1_subset/features.npz results/g1_subset/md.npz manifests/bones_seed_div10k.txt
```

The diversity tools read nested training NPZs directly, including lean clips.
Use `--test` with a directory of training-format NPZs or an any4hdmi dataset.
The `--md` shortcut expects G1 MotionDecode data.

For the diversity analysis, fetch the pinned Unitree G1 model once or set
`DATACARD_MJCF_G1_29DOF` to its XML path. RP1 uses the bundled MJCF and
`--robot rp1_28dof`. Use a separate work directory for each training library.

```bash
bash supermimic/scripts/data/build_library.sh datacard_g1
uv run --extra data python -m supermimic.data_process.diversity.analyze \
  results/diversity/work results/diversity/report \
  --source lafan=data/motions/g1/lafan --source bones=data/motions/g1/bones \
  --source kneel=data/motions/g1/kneel_crawl --source kungfu=data/motions/g1/kungfu \
  --source xtreme=data/motions/g1/xtreme --test Extreme=data/testsets/extreme_g1
uv run --extra data python -m supermimic.data_process.diversity.figure \
  results/diversity/work results/diversity/report results/diversity/coverage.png
uv run --extra data python -m supermimic.data_process.diversity.datacard --help
```

The datacard CLI includes `features`, `fit-reference`, `card`, `dedup` and
`splits` (source or cluster). The analysis writes `train_fs.npz` and
`test_fs.npz` in the work directory for use with these commands.

## Embedded-motion ONNX and replay

Export one reference clip with a joint policy. Supply the same motion file
during playback to initialize the simulator and score tracking. The policy
uses its embedded reference. Playback uses ONNX Runtime on CPU and CUDA for
the simulator. Use `--extra token` as well for an FSQ checkpoint and choose
its branch at export with `--encoder`. The tokenizer must use static reference
features. For sparse5 or grip policies use the separate deployment exporter
`supermimic.utils.export_deploy_onnx`.

```bash
uv run --extra export python -m supermimic.utils.export_onnx \
  --ckpt logs/g1_joint/last.pt --motion data/motions/g1/lafan/dance1_subject2.npz \
  --out results/dance.onnx
uv run --extra export python -m supermimic.utils.play_onnx results/dance.onnx \
  --motion data/motions/g1/lafan/dance1_subject2.npz
```

## Tracking videos

Install FFmpeg with libx264 and provide a MuJoCo rendering backend. The
sim2sim renderer reads the split CSVs and trajectory files from a sim2real
evaluation. The terrain renderer reads a native evaluation recording and
renders clips that reached the end. Replace `clip_name` with an NPZ stem
in the recording.

```bash
MUJOCO_GL=egl uv run python -m supermimic.utils.sim2sim_video \
  results/motiondecode g1 data/unitree_mujoco_g1/g1_29dof.xml results/videos \
  --sim2real /path/to/sim2real
uv run python -m supermimic.evaluate --run_dir logs/g1_joint \
  --ckpt logs/g1_joint/last.pt --motion_dir /path/to/clips --record traj.npz
MUJOCO_GL=egl uv run python -m supermimic.utils.terrain_video \
  traj.npz /path/to/clips/terrain.json g1mj results/videos --clips demo:Tracking:clip_name
```

Benchmark output under `results/` stays local.

See the [training migration plan](docs/TRAINING_REFACTOR_PLAN.md) and [validation results](docs/TRAINING_REFACTOR_RESULTS.md). The imported training code comes from PartyMimic revision `b8836053acb2f096477b896dd5231e498f073aa9`. Its license and attribution are in [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

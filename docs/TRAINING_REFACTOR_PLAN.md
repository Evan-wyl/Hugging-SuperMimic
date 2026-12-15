# Hugging-SuperMimic configuration-driven training plan

Implement the new training entry point in the Hugging-SuperMimic repository, following the Hydra experiment recipes and `envs/manager_env/` structure of GEAR-SONIC in the [sonic_newton](https://github.com/Evan-wyl/sonic_newton) repository. Each recipe assembles the environment, models, and trainer. Use the existing [PartyMimic](https://github.com/Roboparty/PartyMimic) training entry point as the baseline for behavior and performance.

Port the existing PartyMimic implementation wherever possible. Preserve formulas, defaults, tensor layouts, and execution order. Limit changes to splitting files, passing parameters explicitly, and connecting the code to the configuration. Use `sonic_newton/sonic_newton/gear_sonic/` as a reference for directory layout, configuration groups, and manager interfaces. If neither codebase has a suitable implementation, consult the official mjlab documentation and source or other open-source projects such as SuperMimic. Record the source of copied code and retain the applicable license notices.

## Implementation repository

All implementation changes belong in Hugging-SuperMimic. PartyMimic provides the existing training code, assets, and validation baseline. The training entry point, configurations, environments, models, trainers, and offline data processing code live in the root-level `supermimic/` package. Paths beginning with `PartyMimic/` are relative to the upstream repository at revision `b8836053acb2f096477b896dd5231e498f073aa9`.

See [Training migration results](TRAINING_REFACTOR_RESULTS.md) for recorded comparisons and validation status.

## Configuration alignment

Use GEAR-SONIC's configuration groups and parameters as a reference. Expose a corresponding option when SONIC already has one and PartyMimic has matching behavior or an experiment that needs it. Where the semantics match, reuse the hierarchy, field names, and units, and retain PartyMimic's defaults. For example, keep `num_future_frames` and `dt_future_ref_frames` at PartyMimic's defaults of 10 frames and 0.02 seconds.

Use SONIC's base environment configuration and experiment recipes to review robot and simulation parameters, actions, the three observation groups, commands, rewards, terminations, randomization events, terrain, models, auxiliary losses, and training parameters. Expose the features that PartyMimic supports, including its world model, differentiable updates through imagined rollouts, and Cover.

### Configuration dependencies

Hydra `defaults` and interpolations may reference configurations in other directories, including sibling configuration groups and subdirectories. YAML files that share an immediate parent directory must remain independent. Each file must resolve its defaults and interpolations without directly depending on another file in that directory.

For example, `exp/tracking/g1_sparse5.yaml` and `g1_joint.yaml` can both load the same defaults from another directory. The root `base.yaml` defines shared defaults and the default experiment. The `exp` recipe selects the algorithm, environment, and auxiliary losses. The environment's `base_env.yaml` composes its components. Algorithm files use `# @package _global_`, declare `algo.config` explicitly, and select models through an `actor_critic` recipe. Each environment term file declares its own name, and the group configuration merges terms with `@_here_`.

For example, the tokenizer can read the number of future frames directly through `${manager_env.commands.motion.num_future_frames}`. If an experiment overrides the value on the motion command, the tokenizer receives the resolved value. The assembly entry point checks that the resolved components and tensor specifications agree.

## Directory structure

```text
supermimic/
├── train.py
├── evaluate.py
├── config/
│   ├── base.yaml
│   ├── exp/tracking/                 # g1_joint.yaml, g1_sparse5.yaml
│   ├── manager_env/
│   │   ├── base_env.yaml
│   │   ├── robot/
│   │   ├── observations/
│   │   │   ├── terms/
│   │   │   ├── policy/
│   │   │   ├── critic/
│   │   │   └── tokenizer/
│   │   ├── actions/
│   │   │   ├── tracking/base.yaml
│   │   │   └── terms/
│   │   ├── rewards/
│   │   │   ├── tracking/base.yaml
│   │   │   └── terms/
│   │   ├── terminations/
│   │   │   ├── tracking/base.yaml
│   │   │   └── terms/
│   │   ├── commands/
│   │   │   ├── tracking/             # base.yaml, sparse5.yaml
│   │   │   └── terms/
│   │   ├── events/
│   │   │   ├── tracking/base.yaml
│   │   │   └── terms/
│   │   └── terrain/                  # flat.yaml, clip_boxes.yaml
│   ├── actor_critic/
│   │   ├── mlp.yaml                  # Composes the actor, critic, and tokenizer
│   │   ├── critics/
│   │   ├── encoders/
│   │   └── decoders/                 # Shared action decoders
│   ├── world_model/
│   ├── aux_losses/
│   │   └── tracking/base.yaml
│   ├── algo/
│   └── trainer/baseline.yaml
├── envs/
│   ├── manager_env/
│   │   ├── tracking_env.py
│   │   ├── tracking_mdp.py            # Assembles observations, rewards, and terminations
│   │   ├── managers/
│   │   ├── mdp/
│   │   │   ├── observations.py
│   │   │   ├── rewards.py
│   │   │   ├── terminations.py
│   │   │   ├── commands.py
│   │   │   ├── actions.py
│   │   │   ├── events.py
│   │   │   ├── state.py
│   │   │   └── terrain.py            # Terrain loading, collider creation, and height queries and scans
│   │   └── robots/
│   └── wrapper/                      # Supplies observation groups and transitions to the trainer
├── assets/                           # Robot presets and RP1/RP1H model assets
├── data/                             # Local motion libraries and generated data
├── data_process/                     # Motion conversion, dataset construction, motion priors, and terrain inference
├── models/                           # Actor, critic, tokenizer, and world model
├── utils/
│   ├── motion_sampling/              # Cover, sampling distributions, and start-frame selection
│   ├── deploy_yaml.py                # Deployment configuration generation
│   ├── eval_metrics.py               # Tracking metrics and checkpoint comparison
│   └── export_deploy_onnx.py          # ONNX export entry point
└── trainers/                         # Rollout collection, world-model fitting, imagination updates, and checkpoints
```

The entry point loads and saves the resolved Hydra configuration and uses `_target_` and `instantiate()` to construct terms, environment configurations, model factories, and trainers. Terms can declare `func`. Reward terms specify `weight` and `params`. The training hot path uses the existing Torch implementation, and checkpoints retain the compatible flat parameter format. Managers resolve terms at startup, validate dependencies, tensor shapes, and input and output fields, and fix the concatenation order. Checkpoints store observation and joint ordering for evaluation and export. The existing `Policy` can initially retain its `enc` and `dec`, with the model configuration providing separate tokenizer and actor parameters.

## Offline data processing

Follow GEAR-SONIC's directory layout and put offline data processing entry points in `data_process/`. Start by porting PartyMimic's existing scripts and preserving their output formats.

- **Motion conversion and retargeting.** Port the existing format conversion, G1-to-RP1 retargeting, mirroring, and floor correction scripts. Preserve joint order, coordinate conventions, and resampling behavior. Motion conversion (`PartyMimic/tools/data/prep_motions.py`) · RP1 retargeting (`PartyMimic/tools/data/rp1_retarget.sh`) · RP1 data and mirroring (`PartyMimic/tools/data/rp1_data.py`) · Floor correction (`PartyMimic/tools/data/rp1_floor.py`)
- **Dataset filtering and construction.** Port quality filtering, train and test splits, BONES-SEED diversity subset selection, and the deduplication and splitting tools used to generate dataset manifests. Use `build_library.sh` as a reference for downloading, converting, and merging data. Keep coverage statistics and plotting in the data analysis tools. Quality filtering and splits (`PartyMimic/tools/data/kungfu.py`) · Subset selection (`PartyMimic/tools/data/bones_subset.py`) · Deduplication and split tools (`PartyMimic/tools/diversity/datacard/cli.py`) · Motion library construction (`PartyMimic/tools/data/build_library.sh`)
- **Motion prior generation.** Port `tools/motion_prior.py` to generate a prior `.npz` indexed by clip filename from the converted motion library. Preserve the features and calculations used by Cover. Motion prior script (`PartyMimic/tools/motion_prior.py`)
- **Terrain inference and validation.** Port `terrain_infer.py` to infer box terrain from motions offline and generate `terrain.json` and `terrain_report.json`. Preserve how failures for individual clips are handled. The training environment loads the generated box data and places colliders on reset. Terrain inference script (`PartyMimic/src/partymimic/terrain_infer.py`)

Resolve default resource paths under `supermimic/assets/` and `supermimic/data/`. Experiments can point to external motion libraries and prior files. Store generated files in the data directories specified by each experiment. During training, `MotionLib` loads the motion library, and Cover reads the `motion_prior` path set by the recipe. The command and sampling components continue to advance reference frames and update sampling weights during training. Motion library loading (`PartyMimic/src/partymimic/motion.py`) · Cover (`PartyMimic/src/partymimic/spot.py`)

## Experiment recipes and observation groups

The `g1_joint` and `g1_sparse5` experiment recipes each compose the command, policy observations, tokenizer inputs, and actor options in `exp`. They can share the joint action mapping, environment, world model, and trainer. Each recipe can override rewards, terminations, terrain, and Cover independently.

| Observation group | Configuration |
| --- | --- |
| `policy` | Joint positions and velocities, root angular velocity, gravity direction, previous action, heading relative to the reference, and keypoint errors enabled by the recipe. Configure noise and history length per term. |
| `critic` | Invariant state features, errors between the robot and the reference, reference targets, and privileged information enabled by the recipe, such as terrain scans. |
| `tokenizer` | Future reference frames from the command. `joint` provides joint trajectories, while `sparse5` provides sparse keypoint poses. The model configuration selects MLP or cross-attention independently. Cross-attention can explicitly consume `policy` history. |

The command selects clips, advances reference frames, and provides future frames. Each recipe selects the actor's residual path. `joint` can use reference joint positions directly, and `sparse5` can enable the existing `kp2q` estimator. The `aux_losses` configuration can enable the auxiliary keypoint head. Reference trajectory implementation (`PartyMimic/src/partymimic/motion.py`) · Existing networks (`PartyMimic/src/partymimic/networks.py`)

### Reference-action residual defaults

Set both reference-action residual switches to `false` in the shared actor configuration. Each experiment recipe explicitly selects its residual path to preserve PartyMimic behavior for the existing recipes.

| Configuration | `pi_ref_skip` | `kp_skip` | `kp_aux` |
| --- | --- | --- | --- |
| Shared defaults | `false` | `false` | `0.0` |
| `g1_joint`, `rp1_joint` | `true` | `false` | `0.0` |
| `g1_sparse5`, `rp1h_sparse5` | `false` | `true` | `1.0` |

The joint residual uses reference joint positions as its action baseline. The sparse5 residual uses the frozen `kp2q` joint estimator. Resolve these switches from the composed configuration and remove automatic activation of `kp_skip` based on the selected interface. Keep `kp_aux` as a separate auxiliary-loss weight and set it explicitly in the sparse5 recipes. When reconstructing a policy from an existing checkpoint, use the settings saved in that checkpoint.

### Future reference frame sampling

Define `num_future_frames`, `dt_future_ref_frames`, and `first_future_frame` in `manager_env.commands.motion`. These fields set the number of samples, their spacing in seconds, and the first offset in reference frames. The experiment recipe can override the sampling parameters. `observations/tokenizer` selects the features computed from the sampled frames.

```yaml
manager_env:
  commands:
    motion:
      num_future_frames: 10
      dt_future_ref_frames: 0.02
      first_future_frame: 1
```

These defaults match the existing `--goal_frames 10` setting and the 50 Hz motion library. They sample the first through tenth control steps after the current frame, at offsets of 0.02 to 0.20 seconds. Repeat the last frame when a sample falls past the end of a clip. The initial implementation checks at startup that the spacing is a positive integer multiple of the reference frame period, then converts it from seconds to a stride. The spacing applies to reference observations. The control period, policy history length, and imagination horizon are configured independently. Existing frame count setting (`PartyMimic/src/partymimic/train.py`) · Future frame indexing (`PartyMimic/src/partymimic/motion.py`)

The default reference window begins one control step ahead. The joint action residual and `kp2q` supervision use the first sample in the configured window. Derive tokenizer input dimensions and per-frame auxiliary supervision from the same future-frame configuration. Evaluation and ONNX export read the frame count, spacing, and feature order saved with each checkpoint. Action residual and encoder (`PartyMimic/src/partymimic/networks.py`) · ONNX export (`PartyMimic/tools/export_deploy_onnx.py`)

### Observation inputs for additional recipes

Prepare the existing SuperMimic trainer to accept additional observation recipes, including a future G1 adaptation of SONIC's `sonic_v1_1_saya_only_v5_low_latency.yaml`. An experiment should be able to select reference sampling and observation terms in configuration and use the same implementation in collection, imagination, and evaluation. The existing PartyMimic-compatible recipes provide the regression baseline for input ordering, dimensions, and actions. The SONIC recipe itself is a follow-up.

Reference sampling and feature computation serve different purposes. The window selects the reference frames by first offset, count, and interval. A reference term turns those samples into features, such as joint positions or quantities expressed relative to the robot's current heading. Separating these operations allows experiments to vary sampling independently of the selected features and to reuse the same batched sampling across terms.

The tokenizer uses the motion command's reference window. The critic inherits that window through `observations/critic/privileged.yaml`. Overriding the critic window lets an experiment vary the reference context available for value estimation while holding the actor's tokenizer inputs and deployment interface fixed. The sample count controls the width of the critic's reference input. The interval and first offset control which parts of the upcoming motion it can see. For example, a wider interval can expose a later motion transition at the same input width.

An experiment can give the critic five samples spaced 0.04 seconds apart, starting one reference frame ahead.

```yaml
manager_env:
  observations:
    critic:
      num_future_frames: 5
      dt_future_ref_frames: 0.04
      first_future_frame: 1
```

At 50 Hz, the critic's `reference_goal` samples offsets of 20, 60, 100, 140 and 180 ms. The tokenizer continues to use `manager_env.commands.motion`. With the existing defaults, both windows begin one reference frame ahead. Each window repeats the last frame for offsets past the end of the current clip.

A tokenizer reference term declares its flattened per-frame width and whether it needs the current robot state so the trainer can assemble the input and schedule computation. Reference joint positions can be computed in one batch across the imagined horizon. A term expressed relative to the robot's current heading uses the predicted robot state at each imagined step. Collection and evaluation pass the simulator state to the same term implementation. This keeps the observation definition consistent across the three paths and lets reference-only features be computed ahead of the rollout. Keep critic history changes with the experiment that needs them.

Checkpoints record the reference term functions and windows, policy observation columns and history, and model input widths. Two recipes can have the same total width while assigning different meanings to the input columns. Saving the layout lets training check compatibility when loading a checkpoint and lets evaluation reconstruct the tokenizer used by the saved policy. ONNX export validates the layout against the existing deployment interface, which uses the legacy reference features starting one frame ahead.

## Rewards, terminations, events, and terrain

- **Rewards and terminations.** Port the calculations from the existing MDP and expose term parameters and weights incrementally. Share batched forward kinematics (FK) results and error definitions for height, tilt, and related features. Keep hard terminations in simulation and differentiable soft terminations in imagined rollouts. Record clip endings and episode timeouts using the existing semantics. Existing MDP (`PartyMimic/src/partymimic/mdp.py`)
- **Randomization events.** Configure trigger timing, random intervals, and parameters for `startup`, `reset`, and `interval` in `events`. Apply periodic pushes after recording `s1` and mark them in `cut` to preserve the boundaries of world-model sampling windows. Simulation stepping and resets (`PartyMimic/src/partymimic/env.py`)
- **Terrain.** Use `mdp/terrain.py` to load `terrain.json`, build colliders, and provide Torch height queries and root-relative height scans. `tracking_env.py` calls the terrain logic during scene construction and resets to place boxes for each clip. Expose the existing terrain toggle and edge-smoothing parameters in configuration. Store box parameters in each transition's `xi` so the critic and world model can compute scans from the current state. `observations/policy` controls whether the actor receives terrain features. Existing recipes convey terrain information through reference motions. Inferring terrain from motion remains a preprocessing step. Terrain calculations (`PartyMimic/src/partymimic/terrain.py`) · Terrain preprocessing (`PartyMimic/src/partymimic/terrain_infer.py`)

Share Torch terms that can be computed from the state and reference between simulation and imagined rollouts. Terms that depend on physical contacts, internal sensor state, or writes to the simulator declare which execution paths they support. Validate at assembly time that each stage can obtain its required inputs.

## World model and auxiliary losses

Use `config/world_model/` to configure model architecture, hidden layers, state integration, normalization, previous actions, and simulation context fields. Port the differentiable `step()` from the existing `WorldModel` into `models/world_model.py`. The model directly consumes physical states, actions, and `xi` from replay or imagined rollouts. When terrain is enabled, recompute height scans from the current state at every step. The three observation groups continue to serve the actor, critic, and tokenizer.

Use `config/algo/` to configure the fitting window, batch size, update count, mirroring ratio, and optimizer for the world model, as well as the actor and critic imagination horizon. Fit the world model on states and actions collected in simulation and stored in replay. During imagination updates, freeze the world-model parameters and preserve gradients from the objective through states and actions back to the actor.

Use `config/aux_losses/` to declare enabled auxiliary losses, their weights, update stages, and required data. Start by porting self-imitation, latent keypoint prediction, and value-gradient consistency for the critic. Check model output heads and supervision signals at assembly time. Existing training flow (`PartyMimic/src/partymimic/train.py`) · Existing world model and policy (`PartyMimic/src/partymimic/networks.py`)

## Cover resets and imagination start states

Port Cover and the sampling logic from `spot.py`, `alloc.py`, and the existing `TrackingSim.sample_frames()` to `supermimic/utils/motion_sampling/`. Share them between environment resets and the trainer's imagination start-state sampling. The `joint` or `sparse5` recipe sets the interface representation. The reset sampler sets the clip sampling distribution.

- `manager_env.commands.motion.reset_sampler` corresponds to `--reset_alloc` and chooses the clip and reference frame at a simulation episode reset. Keep `alloc_lambda`, `alloc_last`, `motion_prior`, `cover_*`, and the existing mixing order. With `alloc_last=1`, compute the default distribution and apply failure resampling before mixing in the Cover distribution.
- `algo.imagination.start_sampler` corresponds to `--start_alloc` and reweights imagination start states by the ratio of target reset share to observed replay share.
- Create one `Cover` instance when either sampler enables it. Share it when both do. Preserve sampling-share tracking, training progress updates, regular and masked resets, and recovery of the allocator and reset-bin statistics from checkpoints.

Keep the existing defaults for both switches. To reproduce the project-page results in the README, use the corresponding experiment recipe to enable reset allocation and imagination start allocation and set the motion prior. Cover implementation (`PartyMimic/src/partymimic/spot.py`) · Allocator state (`PartyMimic/src/partymimic/alloc.py`) · Project-page recipe (`PartyMimic/README.md`)

## Training acceleration and GPU memory

Port the acceleration paths and preserve their defaults. Expose the existing precision and pipeline options in the training configuration. The trainer assembles the execution paths for rollout collection and updates.

- **CUDA Graph.** Port warmup, capture, and replay for rollout collection and world-model, actor, and critic updates. Preserve fixed shapes, in-place updates of static tensors, masked resets without host-side indexing, and the GPU-resident replay write pointer and valid length. Validate capture conditions as in the existing implementation. For example, rollout collection with periodic pushes requires separate handling. Training loop (`PartyMimic/src/partymimic/train.py`) · Masked reset (`PartyMimic/src/partymimic/env.py`) · ReplayBuffer (`PartyMimic/src/partymimic/buffer.py`)
- **Compilation, precision, and optimizers.** Port the existing `torch.compile` paths for observations, rewards, terminations, reference targets, and imagination updates, along with the existing eager-mode exception for grasping. Preserve the default MLP BF16 autocast, TF32 settings, and FP32 paths for state integration, FK, and reward computation. Reuse the capturable fused Adam, `FlatAdam`, and `MuonAdam` implementations. Preserve in-place updates and state restoration for GPU learning-rate tensors. Training implementation (`PartyMimic/src/partymimic/train.py`) · Network precision (`PartyMimic/src/partymimic/networks.py`) · Optimizers (`PartyMimic/src/partymimic/optim.py`)
- **Two-GPU pipeline.** Port `--pipeline`. Collect rollouts and fit the world model on GPU 0, and update the actor and critic on GPU 1. Use the previous iteration's replay and world-model snapshots according to the existing schedule. Preserve cross-device transfers and synchronization of weights and normalization statistics. Existing pipeline (`PartyMimic/src/partymimic/train.py`)
- **Large motion libraries and training I/O.** Retain on-demand FK for large motion libraries, background writes and atomic replacement for periodic policy checkpoints, and per-stage timing for simulation, world-model fitting, and policy updates. Motion library (`PartyMimic/src/partymimic/motion.py`) · Existing timing and checkpoint writes (`PartyMimic/src/partymimic/train.py`)

## Migration and acceptance criteria

1. Port single-GPU `g1_joint` first. Fix the motion data, seed, and initial weights. Compare observation and action order, rewards, terminations, the transition recorded before reset, one world-model fit, and one actor and critic update.
2. Add `g1_sparse5`. Switch the interface through `exp` and verify model inputs, keypoint errors, and the selected residual path. Then add `clip_boxes` and the Cover recipes. Check that terrain agrees between simulation and imagined rollouts, and verify the Cover mixture and sampling statistics after resume.
3. Verify rollout collection and updates under CUDA Graph replay. Compare post-warmup environment-step throughput, per-stage timings, and peak GPU memory with the same GPU, environment count, motion library, and recipe. Verify evaluation, `--init`, `--resume`, and ONNX export with existing checkpoints. Restore training state and refill replay according to the existing resume semantics.
4. After these checks pass, port the remaining variants, including RP1, grasping, and the two-GPU pipeline.

### Final acceptance

Train Hugging-SuperMimic with an equivalent recipe and compare the results against PartyMimic. Evaluate both model quality and training efficiency. Use the same robot assets, training and held-out evaluation data, environment count, training hyperparameters, seeds, and GPU configuration. Run local comparisons on a single GPU and record code revisions, resolved configurations, and the runtime environment.

| Dimension | Comparison |
| --- | --- |
| Model training quality | Compare learning curves and final checkpoints at equal cumulative environment-step counts. Use the same evaluation procedure and held-out motions to record normalized returns, the percentage of failed clips, rigid-body position and orientation tracking errors, and joint errors. Report per-seed results and variability. |
| Training efficiency | Compare the environment steps and wall-clock time needed to reach the same evaluation quality. Record total runtime at a fixed environment-step budget. Record startup costs such as compilation and CUDA Graph capture separately from post-warmup environment-step throughput, rollout collection and update timings, and peak GPU memory. |

Successful startup, single-step parity, and a completed short run are intermediate milestones. The final report should include learning curves, held-out evaluation results, and performance comparisons for both implementations and explain differences in light of seed variability. A recipe is complete once both model quality and training efficiency meet the baseline. Record material regressions and continue investigating them. Existing evaluation entry point (`PartyMimic/src/partymimic/evaluate.py`) · Tracking metrics (`PartyMimic/tools/eval_metrics.py`)

### Stair terrain migration acceptance

Compare the executable terrain and collider placement logic with PartyMimic. Start both offline pipelines from the same original stair CSVs and compare the converted NPZ arrays, inferred boxes, quality reports, and rejected clips. Check that resets place the expected colliders and that the world model and critic receive matching terrain scans. Report stair tracking performance as a separate training outcome.

### Two-GPU pipeline code acceptance

The local machine has one GPU, so acceptance for the two-GPU pipeline is based on source and configuration review. Reuse the PartyMimic implementation section by section wherever possible. Verify that GPU 0 handles rollout collection and world-model updates, GPU 1 handles actor and critic updates, replay synchronizes after warmup, and snapshots and policy weights synchronize in the correct order between iterations. Check how pinned host memory, CUDA streams and events, and CUDA Graph work together.

### Paired single-GPU comparisons

Run paired training with `python -m supermimic.utils.compare_training`. The tool checks the parameters saved by both trainers, pairs checkpoints by cumulative environment steps, and runs the same evaluation procedure on the held-out set. Each run records motion file checksums, training and evaluation logs, code revisions, and result tables. [Paired training instructions](../README.md#run-paired-g1-training)

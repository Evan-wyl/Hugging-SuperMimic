# PartyMimic Project Structure

PartyMimic is a whole-body motion tracking controller for humanoid robots. It converts reference motions into joint control commands, trains policies in MuJoCo-Warp, and supports tracking evaluation, video rendering, and ONNX export. See [README.md](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/README.md) for installation requirements and examples.

This document reflects the local PartyMimic workspace. It describes source files, scripts, and configurations individually and groups motion clips, meshes, videos, and generated files by purpose. Data, logs, and evaluation outputs vary by run.

## Directory Overview

```text
PartyMimic/
├── README.md               Project overview, installation, training, evaluation, and deployment
├── LICENSE                 MIT license for project code
├── THIRD_PARTY_NOTICES.md  Sources and licenses for third-party code, models, motion data, and weights
├── pyproject.toml          Python packaging, build settings, dependencies, and CUDA PyTorch source
├── uv.lock                 Dependency versions resolved by uv
├── .gitignore              Git ignore rules for local data, caches, training outputs, and more
├── src/partymimic/         Core Python package
├── scripts/                Shell entry points for training and external evaluation
├── tools/                  Data preparation, evaluation, rendering, export, and dataset analysis
├── assets/                 Robot models, meshes, and bundled motion samples
├── manifests/              Motion subset manifests and train/test splits
├── checkpoints/            Bundled model weights and deployment configurations
├── docs/                   Project website and static assets
├── data/                   Locally downloaded models, raw data, and preprocessed motions
├── logs/                   Local training arguments, metrics, and checkpoints
├── eval/                   Local evaluation metrics, trajectories, and videos
├── .venv/                  Local Python virtual environment
├── .git/                   Git repository metadata
└── .agents/ .aws/ .codex/  Visible environment directories, all empty
```

The main workflow is **download and convert motion data → load reference motions → collect simulation trajectories → train the world model, policy, and value network → evaluate checkpoints or export a deployment model**. [scripts/train.sh](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/scripts/train.sh) launches training, and [train.py](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/train.py) contains the training loop.

## Core Source Code

```text
src/partymimic/
├── __init__.py       Empty Python package marker
├── train.py          Training entry point. Collects simulation trajectories, fits the world model,
│                     updates the policy and value network using predicted trajectories, and saves checkpoints
├── evaluate.py       Replays each clip, reports normalized returns and failure rates, and can record trajectories or watch for new checkpoints
├── env.py            Sets up parallel mjlab / MuJoCo-Warp simulation and handles resets, steps, and state collection
├── motion.py         Loads motions at a uniform 50 Hz and generates reference states, future-frame commands,
│                     and sparse5 keypoint commands. Large libraries can compute forward kinematics on demand
├── robot.py          Defines the shared RobotSpec and loads each robot's SPEC by name
├── kinematics.py     Builds differentiable PyTorch forward kinematics from MJCF to compute link poses
├── rotations.py      Batched quaternion, rotation matrix, and axis-angle conversions and interpolation
├── mdp.py            Defines state representation, tracking rewards, and termination rules shared by simulation and the world model
├── sensing.py        Builds policy observations and handles IMU data, joint velocity filtering, and observation noise
├── networks.py       Defines the world model, policy, reference motion encoder, and value network
├── objective.py      Computes the policy objective on trajectories predicted by the world model
├── optim.py          Implements FlatAdam and MuonAdam
├── buffer.py         GPU replay buffer storing simulation transitions by time and parallel environment
├── alloc.py          Allocates reset samples and model rollout starts based on tracking difficulty and learning progress
├── spot.py           Allocates samples using motion feature clusters and manages motion coverage
├── mirror.py         Mirrors states, actions, and simulation parameters for data augmentation
├── dr.py             Manages domain randomization parameters such as mass and friction and their tensor layouts
├── terrain_infer.py  Infers static obstacles such as boxes, seats, and stairs from reference motions and runs physical checks
├── terrain.py        Loads inferred geometry, builds simulation terrain, and computes local height scans
├── grip.py           Simulates a two-handed friction grip on a virtual object and computes rewards related to slipping and dropping
├── g1/
│   ├── __init__.py        Empty G1 subpackage marker
│   └── g1_constants.py    G1 29-DoF configuration, actuators, action scaling, and CSV loading
├── g1mj/
│   ├── __init__.py        Empty g1mj subpackage marker
│   └── g1mj_constants.py  Reuses the G1 action definition with mjlab models, actuators, and collision settings
├── rp1/
│   ├── __init__.py        Empty RP1 subpackage marker
│   └── rp1_constants.py   RP1 28-DoF model, actuators, and joint mirroring
└── rp1h/
    ├── __init__.py        Empty rp1h subpackage marker
    └── rp1h_constants.py  RP1 with DH116S hands, treated as rigid during training
```

With `--robot` set, [robot.py](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/robot.py) loads the matching `SPEC` from `*_constants.py` for the motion library, kinematics, and simulation.

## Entry Scripts and Tools

```text
scripts/
├── train.sh              Takes a run directory and arguments, launches partymimic.train, and saves stdout
└── eval.sh               Exports ONNX and YAML, then invokes external sim2real for CPU simulation evaluation

tools/
├── download_data.sh      Downloads robot models and LAFAN1 G1 motions for training and conversion
├── urdf_to_mjcf.py       Converts a G1 URDF to an MJCF with a floating root
├── motion_prior.py       Extracts per-motion features for adaptive training sampling
├── eval_batch.py         Evaluates multiple checkpoints from one training run
├── eval_chunks.py        Evaluates a large motion library in chunks and aggregates the results
├── eval_metrics.py       Computes evaluation metrics for tracking accuracy, contact, and more
├── render.py             Renders NPZ trajectories recorded by the internal evaluator
├── sim2sim_video.py      Renders simulation trajectories from external sim2real
├── terrain_video.py      Makes comparison videos of policy tracking on terrain
├── export_onnx.py        Exports an ONNX model with one embedded reference motion
├── play_onnx.py          Runs the ONNX model with embedded motion in simulation
├── export_deploy_onnx.py Exports a deployment ONNX model that accepts live observations and reference commands
├── deploy_yaml.py        Generates a sim2real controller configuration for the deployment ONNX model
├── sim2real.patch        Adds RP1 support, PartyMimic observations, and evaluation integration to external sim2real
├── data/
│   ├── build_library.sh  Chains download, conversion, and retargeting to build the training library and test sets
│   ├── prep_motions.py   Converts raw motions into standardized 50 Hz tracking NPZ files
│   ├── bones_subset.py   Extracts and clusters BONES-SEED motion features and selects a diverse subset
│   ├── kungfu.py         Screens KungfuAthlete for quality, splits by source video, and exports the results
│   ├── xtreme.py         Organizes XtremeMotion clips
│   ├── rp1_retarget.sh   Calls human-humanoid-tools to retarget G1 motions to RP1
│   ├── rp1_data.py       Prepares RP1 retargeting inputs and packages the outputs for tracking and evaluation
│   └── rp1_floor.py      Estimates floor offsets for height correction of retargeted RP1 motions
└── diversity/
    ├── analyze.py        Measures training library size, diversity, and coverage
    ├── figure.py         Plots t-SNE and dataset coverage from analysis results
    └── datacard/
        ├── __init__.py   Dataset analysis package description
        ├── __main__.py   Entry point for python -m datacard
        ├── cli.py        Defines the data card CLI and arguments
        ├── card.py       Summarizes coverage, novelty, and other metrics in a data card
        ├── codebook.py   Builds a k-means codebook and measures cluster occupancy
        ├── coverage.py   Measures training-library coverage and novelty for a target motion set
        ├── datasets.py   Defines dataset versions, motion sources, and groups
        ├── dedup.py      Finds duplicate and near-duplicate clips across datasets
        ├── embed.py      Standardizes window features and uses PCA to produce fixed embeddings
        ├── features.py   Extracts heading-invariant kinematic window features
        ├── knn.py        Runs exact nearest-neighbor queries in chunks
        ├── masks.py      Filters motion windows using feasibility criteria
        ├── motion_io.py  Reads motions and manifests in the any4hdmi layout
        ├── robots.py     Provides robot and joint definitions used for feature extraction
        └── splits.py     Builds source-disjoint holdouts to prevent data leakage
```

[evaluate.py](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/evaluate.py) evaluates PyTorch checkpoints directly in the built-in simulator. [scripts/eval.sh](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/scripts/eval.sh) exports a deployment model and runs MotionDecode or a custom test set through external `sim2real`.

## Model Assets, Motion Manifests, and Bundled Weights

```text
assets/
├── hhtools_robots/                        Robot definitions for motion retargeting
│   ├── g1/
│   │   ├── g1_custom_collision_29dof.urdf G1 29-DoF URDF and collision model
│   │   └── robot.yaml                     G1 retargeting configuration
│   └── rp1/
│       ├── rp1.urdf                       RP1 URDF
│       ├── robot.yaml                     RP1 retargeting configuration
│       └── r2r_calibration_g1.yaml         G1-to-RP1 retargeting calibration
├── motions/kneel_crawl/
│   ├── g1/*.npz                           56 G1 clips of one-knee kneeling, two-knee kneeling, and crawling
│   └── rp1/*.npz                          56 corresponding clips for RP1
├── rp1_28dof_mjlab/
│   └── rp1_28dof.xml                      RP1 28-DoF MuJoCo model
└── rp1_dh116s/
    ├── meshes/{rp1,dh116s_left,dh116s_right}/ STL meshes for the body, left hand, and right hand
    ├── mjcf/rp1_dh116s.xml                MuJoCo training model with DH116S hands
    └── urdf/rp1_dh116s.urdf               URDF description of the same robot

manifests/
├── bones_seed_div10k.txt      G1 BONES-SEED diversity subset, 10,000 clips
├── bones_seed_full_f.txt      Full filtered G1 BONES-SEED manifest, 130,026 clips
└── kungfu_split.json         KungfuAthlete train/test split and exclusion records

checkpoints/
├── g1_mlp.pt       Bundled G1 MLP training checkpoint
├── rp1_mlp.pt      Bundled RP1 MLP training checkpoint
├── rp1_dh116s.pt   Policy, world model, and value network checkpoint for RP1 with hands
├── rp1_dh116s.onnx Deployment policy for RP1 with hands
└── rp1_dh116s.yaml Matching deployment controller configuration
```

`.STL` files are named after links. For example, `left_knee_link.STL` is the left knee link mesh. The `.npz` filenames identify the motion type and index. Suffixes such as `_p0` and `_p1` identify different extracted clips.

## Project Website and Local Data

```text
docs/
├── .nojekyll         Lets GitHub Pages publish the static files directly
├── index.html       Project website
└── static/
    ├── data.json    Statistics on motion library size, composition, and coverage
    ├── extreme.json Extreme-motion test results and selected clips
    ├── numbers.json G1 / RP1 tracking results, training configuration, and XtremeMotion data
    ├── *.png        Cover image, data plots, ablation plots, stability plots, and lab photos
    ├── *.gif        Cover animation and grasping demos
    └── videos/      Simulation, hardware, terrain, manipulation, and payload demos

data/
├── g1_description/    Local G1 URDF, converted MJCF, and meshes
├── unitree_mujoco_g1/ Local Unitree MuJoCo models, scenes, and assets
├── rp1_28dof_mjlab/   Local RP1 simulation model and meshes
├── lafan1_g1/         Raw G1 motions from LAFAN1
├── raw/bones/         Raw BONES-SEED data
└── motions/
    └── g1/lafan/          Converted G1 LAFAN1 motions
```

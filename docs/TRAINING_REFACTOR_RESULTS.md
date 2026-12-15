# Hugging-SuperMimic training migration results

See the [training migration plan](TRAINING_REFACTOR_PLAN.md) for configuration and acceptance criteria.

The paths under `results/` are local benchmark artifacts.

## Two-GPU pipeline code review

Single-GPU training is the default. Set `runtime.pipeline=true` to enable the two-GPU pipeline. Static comparison confirmed that transfers, post-warmup synchronization, and the pipeline branch of the training loop follow the original implementation. The flag composes correctly for both `g1_joint` and `g1_sparse5`. When the entry point sees only one GPU in the simulated availability check, it reports the two-GPU requirement before initialization. Training quality and performance still need to be measured on a machine with two GPUs. Original training implementation (`PartyMimic/src/partymimic/train.py`) · [Ported implementation](../supermimic/trainers/_baseline.py)

## Single-GPU G1 joint smoke comparison

The local comparison splits PartyMimic's bundled G1 kneeling and crawling clips by source motion, with 43 clips for training and 13 held out. Both implementations use the same RTX 5090 and Python environment, with PyTorch 2.13.0, MuJoCo 3.11.0, and mjlab 1.6.0. The runs use the `compact` recipe, 64 environments, and the local compilation cache. The short runs used seeds 0 and 1 and evaluated at 3,584 and 6,144 environment steps. The paired differences in held-out normalized return were all below 0.00002.

The table shows held-out normalized returns after extending seed 0 to 2,000 iterations. All 13 held-out clips terminated early at every checkpoint in both implementations.

| Cumulative environment steps | PartyMimic | SuperMimic |
| ---: | ---: | ---: |
| 33,024 | 0.018861 | 0.024344 |
| 65,024 | 0.016370 | 0.016951 |
| 97,024 | 0.024350 | 0.015547 |
| 129,024 | 0.018489 | 0.023126 |

In the extended runs, post-warmup throughput was 2,854 environment steps per second for PartyMimic and 2,836 for SuperMimic. End-to-end runtimes were 86.93 and 88.07 seconds, respectively. Peak GPU memory measured for each process was 1,612 MiB. Both implementations used CUDA Graph for rollout collection, world-model updates, and policy updates. The local GPU was shared with other training workloads, so these figures document an intermediate comparison. At that stage, final acceptance still required comparing learning curves across multiple seeds with the default recipe and representative training and held-out data, and measuring efficiency on a dedicated GPU.

## Single-GPU G1 BONES comparisons

Both trainers used 9,716 training clips, 284 held-out clips and 4,096 environments for 12,000 iterations. The table compares normalized return at 123,142,144 cumulative environment steps and steady training throughput.

| Recipe | Seed | PartyMimic return | SuperMimic return | PartyMimic steps/s | SuperMimic steps/s | Report |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Joint | 0 | 0.912807 | 0.912439 | 88,285 | 87,792 | `results/g1_joint_bones_seed0_20261210_195453/report.md` |
| Joint | 1 | 0.914759 | 0.913192 | 87,833 | 86,664 | `results/g1_joint_bones_seed1_20261211_084456/report.md` |
| Sparse5 | 0 | 0.902290 | 0.901910 | 77,738 | 77,633 | `results/g1_sparse5_bones_seed0_20261211_100700/report.md` |
| Joint with Cover | 0 | 0.908392 | 0.907786 | 95,296 | 95,674 | `results/g1_joint_bones_cover_seed0_20261211_113249/report.md` |
| Sparse5 with Cover | 0 | 0.892325 | 0.889940 | 97,365 | 94,069 | `results/g1_sparse5_bones_cover_seed0_20261211_135048/report.md` |

The two earlier default joint runs showed higher sampled peak memory for SuperMimic. The recheck used the same BONES split, 4,096 environments and seed 0 for 350 iterations on one RTX 5090. Sampled process peaks were 22,460 MiB for PartyMimic and 31,298 MiB for SuperMimic. The corresponding Torch allocation peaks were 17,463 and 17,455 MiB. The largest allocation gap at matching measurement points was 0 MiB. Torch reservation reached peaks of 29,662 and 29,638 MiB. Torch reserved 19,626 and 19,612 MiB at iteration 350. Median steady process usage was 21,320 and 21,306 MiB during iterations 150–350. The SuperMimic peak appeared in a single one-second process sample immediately before the policy and critic graph capture finished. The close allocator high-water marks and steady readings put the sampled difference in the startup window. The recheck covers startup and early steady training. `results/g1_joint_memory_recheck_20261214_083332/memory_phases.md` · `results/g1_joint_memory_recheck_20261214_083332/gpu-samples.csv` · `results/g1_joint_memory_recheck_20261214_083332/manifest.json`

## RP1 data processing and paired training

The RP1 BONES build follows upstream `rp1_full`. The three-clip GPU check covered one stair descent and two box descents. NPZ fields matched the earlier outputs made without the experimental landing-height adjustment. The check also covered mirroring and read-only terrain inference. Its human-humanoid-tools checkout included a local CSV export compatibility fix.

The `rp1_joint` comparison used 47 bundled kneeling and crawling clips for training and 9 for held-out evaluation. Both trainers used the default recipe, seed 0, 4,096 environments and 12,000 iterations on the same RTX 5090. The comparison reused the completed PartyMimic run and restarted SuperMimic from seed 0 after the pause. The shared saved training parameters and motion file checksums matched.

| Cumulative environment steps | PartyMimic return | SuperMimic return | PartyMimic failed clips | SuperMimic failed clips |
| ---: | ---: | ---: | ---: | ---: |
| 41,222,144 | 0.854591 | 0.855059 | 0 | 1 |
| 82,182,144 | 0.869705 | 0.837749 | 1 | 1 |
| 123,142,144 | 0.846961 | 0.851770 | 1 | 1 |

Steady throughput was 85,928 environment steps/s for PartyMimic and 88,605 for SuperMimic. The held-out quality comparison covers kneeling and crawling with one seed. `results/rp1_joint_kneel_crawl_seed0_resumed_20261214_083332/report.md` · `results/rp1_joint_kneel_crawl_seed0_resumed_20261214_083332/manifest.json`

## G1 clip-box terrain paired training

Both trainers used 4,096 environments and 12,000 iterations with seed 0. They shared 1,610 training clips, 100 held-out clips and the inferred per-clip boxes. Boxes are split by capture session. Stairs are split by recording group within one capture session. The final normalized returns were 0.8954 for PartyMimic and 0.8938 for SuperMimic, with 10 and 9 failed clips. Steady throughput was 87,574 and 88,285 environment steps/s. Sampled GPU process peaks were 15,334 and 23,340 MiB. This run recorded periodic process peaks. Phase-specific memory attribution remains open. `results/g1_joint_clip_boxes_seed0_20261214_095437/report.md` · `results/g1_joint_clip_boxes_seed0_20261214_095437/terrain_by_category.md`

Final checkpoint metrics are PartyMimic / SuperMimic. Penetration uses the simulator's foot-to-surface contact distances at the final physics substep.

| Category | Failed / clips | Return | Body pos. cm | Body orient. deg | Joint deg | Foot penetration mm |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Stairs up | 6/6 · 6/6 | 0.5420 / 0.3966 | 11.80 / 12.23 | 8.78 / 16.20 | 3.79 / 4.14 | 3.075 / 3.276 |
| Stairs down | 4/6 · 3/6 | 0.4529 / 0.5586 | 11.68 / 10.12 | 13.59 / 11.94 | 4.86 / 4.52 | 3.188 / 2.859 |
| 50 cm box up | 0/58 · 0/58 | 0.9536 / 0.9536 | 2.33 / 2.33 | 4.32 / 4.43 | 1.86 / 1.87 | 1.265 / 1.208 |
| 50 cm box down | 0/30 · 0/30 | 0.9420 / 0.9447 | 2.56 / 2.52 | 4.26 / 4.54 | 1.83 / 1.77 | 1.557 / 1.482 |

Both final policies completed all 88 box clips. Both terminated early on all six upward-stair clips. The SuperMimic upward-stair return was lower at every paired checkpoint, while its downward-stair return was higher. Results for the stair groups cover one seed and six held-out clips per direction.

### G1 stair code and data parity

An independent rerun started both pipelines from the same 34 original BONES-SEED stair CSVs. All converted 50 Hz NPZ arrays matched exactly. Both pipelines retained the same 24 clips with terrain and rejected the same 10 clips. The terrain boxes and quality reports matched after JSON parsing.

The executable code in `terrain.py` and the simulator's `_place_terrain()` matched PartyMimic. The earlier mixed-terrain runtime check also matched live collision placement, hard and soft edges, height scans, and the terrain inputs to the world model and critic. The paired training table records learned performance for the same terrain implementation.

## RP1H sparse5 grasp migration

The grasp module, RP1H runtime assets, grasp reset and stepping calls, imagination helpers and default settings matched PartyMimic. Reference processing produced identical inputs for 56 bundled clips with 88,024 frames. The isolated CPU check matched all force, reward and grasp context tensors exactly.

In a 32-step fixed-action GPU replay, grasp start, release, reset and termination flags matched. Maximum differences were 0.00373 N in vertical load force and 0.00000103 in grasp reward. Repeat runs also showed small continuous variation. A 20-step replay of the same grasp checkpoint gave a maximum action difference of 0.00000024. `results/rp1h_sparse5_grip_parity_20261214/report.md`

## RP1 observation framework regression

Compared the code before and after the reference observation refactor using nine held-out kneeling and crawling clips per robot. Inputs were sampled at the start, near the end, and at the final frame of each clip. With each recipe's training randomization configured, the policy, tokenizer, and critic observations and the actions from the existing PartyMimic and SuperMimic checkpoints matched element by element.

| Recipe | Policy width per step | Tokenizer width | Critic width |
| --- | ---: | ---: | ---: |
| RP1 joint | 96 | 710 | 951 |
| RP1H sparse5 | 123 | 510 | 751 |
| RP1H sparse5 grasp | 124 | 510 | 763 |

RP1 joint and RP1H sparse5 each completed eight training iterations with 24 environments on one GPU, then evaluated the new checkpoint on all nine held-out clips. RP1H sparse5 logged two critic minibatch skips from the existing update guard around iteration four. The remaining logged intervals had zero skips. The grasp recipe was checked with fixed inputs. Both standard recipes exported an existing checkpoint to ONNX and passed the ONNX checker. The export wrappers matched direct policy actions within 0.00000012 for RP1 joint and 0.00000193 for RP1H sparse5.

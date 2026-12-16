# Offline Motion Data Analysis

Offline motion analysis checks training data diversity, duplication, and coverage of test motions. It can run independently before model training and requires no trained model.

| Feature | Purpose | Entry point |
|---|---|---|
| Motion diversity analysis | Measures how many motion patterns the training library contains and how evenly they are represented | `analyze.py` |
| Duplicate detection | Finds exact duplicates and partial overlap between training and test motions | `datacard dedup` |
| Dataset splitting | Splits training and holdout sets by data source or motion family | `datacard splits` |
| PCA, clustering, and coverage | Maps motions into a shared feature space and measures training coverage of test motions | `datacard fit-reference`, `datacard card` |
| Visualization | Shows motion distributions by source and how coverage changes as sources are added | `figure.py` |

The examples below use G1. **To measure the diversity and coverage of the current G1 training data, run `analyze.py` from section 1 and `figure.py` from section 5.** The analyzer extracts features and runs PCA, K-means, and coverage calculations. The other commands support deduplication, splits, and detailed analysis.

## 0. Directory Structure and Setup

The examples below use the Hugging-SuperMimic layout and commands. The corresponding PartyMimic directory is [tools/diversity/](https://github.com/Roboparty/PartyMimic/tree/b8836053acb2f096477b896dd5231e498f073aa9/tools/diversity). The appendix lists the command entry points for both repositories.

```text
supermimic/data_process/diversity/
├── analyze.py              # Integrated motion diversity analysis
├── figure.py               # Analysis visualization
└── datacard/
    ├── __main__.py         # Command-line entry point
    ├── cli.py              # Command-line arguments and task dispatch
    ├── features.py         # Motion feature extraction
    ├── embed.py            # PCA dimensionality reduction
    ├── codebook.py         # K-means clustering
    ├── coverage.py         # Coverage calculation
    ├── dedup.py            # Duplicate detection
    ├── splits.py           # Dataset splitting
    ├── card.py             # Data analysis report generation
    ├── knn.py              # Nearest-neighbor search
    ├── datasets.py         # Dataset definitions
    ├── motion_io.py        # Motion data loading
    ├── robots.py           # Robot definitions
    └── masks.py            # Data filtering
```

Run the following commands from the Hugging-SuperMimic repository root.

```bash
cd /media/sdc/lwy/open-source/Hugging-SuperMimic
```

On first use, download the G1 model for kinematic feature extraction.

```bash
bash supermimic/scripts/data/build_library.sh datacard_g1
```

Run the following command if you still need to build the full G1 dataset. BONES-SEED requires Hugging Face dataset access. Skip this step if you already have the motion library.

```bash
bash supermimic/scripts/data/build_library.sh g1
```

## 1. Motion Diversity Analysis

**Measure how many distinct motion patterns a dataset contains.**

Consider two training datasets.

| Dataset | Clip count | Motion content |
|---|---:|---|
| A | 10,000 | Mostly ordinary walking |
| B | 5,000 | Walking, running, jumping, rolling, dancing, and crawling |

Dataset B may cover more motion patterns even though dataset A contains more clips.

### Method

The program divides each motion into one-second windows with a 0.5-second stride and extracts kinematic features from each window.

A three-second motion, for example, yields five windows.

```text
Window 1    0.0–1.0 s
Window 2    0.5–1.5 s
Window 3    1.0–2.0 s
Window 4    1.5–2.5 s
Window 5    2.0–3.0 s
```

The G1 pipeline extracts the following features per frame.

| Feature | Dimensions |
|---|---:|
| Root height | 1 |
| Root linear velocity | 3 |
| Root angular velocity | 3 |
| Gravity direction | 3 |
| Joint positions | 29 |
| Joint velocities | 29 |
| Relative positions of both ankles, wrists, knees, and elbows | 24 |
| **Total** | **92** |

Root velocities and gravity direction are expressed in the body frame. Key link positions are root-relative and adjusted to remove global heading. This lets the analysis compare the same motion performed at different locations and headings.

Each window is summarized by means, standard deviations, and last-minus-first differences, giving **276 features**. The mean describes the typical pose, the standard deviation captures variation within the window, and the last-minus-first difference preserves the direction of change. Crouching and standing up can pass through similar poses, for example, but their net root-height changes have opposite signs.

PCA reduces dimensionality, and K-means measures how motions are distributed.

See [analyze.py](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/tools/diversity/analyze.py), [features.py](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/tools/diversity/datacard/features.py), and [codebook.py](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/tools/diversity/datacard/codebook.py).

### Commands

```bash
uv run --extra data python -m supermimic.data_process.diversity.analyze \
  results/diversity/work \
  results/diversity/report \
  --source lafan=data/motions/g1/lafan \
  --source bones=data/motions/g1/bones \
  --source kneel=data/motions/g1/kneel_crawl \
  --source kungfu=data/motions/g1/kungfu \
  --source xtreme=data/motions/g1/xtreme \
  --test Extreme=data/testsets/extreme_g1 \
  --k 2000 \
  --workers 8
```

Each `--source` points to a source directory containing converted 50 Hz training NPZ files. Pass sources separately to measure their individual contributions. `--test` reads a test set containing `manifest.json` and `motions/`.

If MotionDecode is available, insert the following line after `--test` in the command above to analyze the locomotion, manipulation, dance, and ground-motion test groups. The script reads these G1 reference motions at 120 Hz.

```text
  --md /media/sdc/lwy/open-source/sim2real/datasets/motiondecode \
```

### Outputs

```text
results/diversity/
├── work/
│   ├── train_fs.npz        # Training motion features
│   ├── test_fs.npz         # Test motion features
│   └── embed2d.npz         # First two PCA components
└── report/
    └── data.json           # Aggregate statistics
```

The working directory also caches each source's qpos files for duplicate detection. Use a new working directory when switching motion libraries to avoid reusing cached clips with the same name.

| Metric | Meaning |
|---|---|
| `clips` | Number of motion clips |
| `hours` | Total motion duration |
| `occupied_clusters` | Number of occupied clusters. Keys `1` and `5` count clusters with at least one and five windows, respectively. |
| `effective_clusters` | Effective number of clusters after accounting for distribution balance |
| `coverage` | Coverage of test motions |
| `d1_median` | Median distance from each test window to its nearest training window |

Even if 2,000 clusters are occupied, the effective cluster count can remain low if 90% of windows are concentrated in a few clusters.

## 2. Duplicate Motion Detection

**Find overlapping motions between training and test sets to prevent data leakage.**

Suppose the training and test sets contain these clips.

```text
Training set
    walk_001    frames 0–500

Test set
    walk_002    frames 0–200
```

If `walk_002` comes from frames 100–300 of `walk_001`, the motions overlap even though the filenames differ.

### Method

[dedup.py](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/tools/diversity/datacard/dedup.py) identifies potential matches and compares their raw joint-angle sequences. It detects both complete duplicates and partial overlap. Two walking clips can share a motion type. Duplicate detection checks whether joint movements align over a continuous interval.

### Commands

Reuse the feature files from section 1.

```bash
uv run --extra data python -m supermimic.data_process.diversity.datacard dedup \
  --a results/diversity/work/train_fs.npz \
  --b results/diversity/work/test_fs.npz \
  --tol 0.05 \
  --min-len-s 1.0 \
  --partial-min-len-s 3.0 \
  --metric mean \
  --out results/diversity/report/duplicates.json
```

| Argument | Default | Meaning |
|---|---:|---|
| `--tol` | 0.05 rad | Joint-angle error tolerance |
| `--min-len-s` | 1.0 s | Minimum duration for a complete duplicate |
| `--partial-min-len-s` | 3.0 s | Minimum duration for a partial duplicate |
| `--metric` | mean | Uses mean absolute joint-angle error |

The output `duplicates.json` records matched motions and overlapping intervals. Inspect `matches` and `b_clips` to verify original recording sources and overlap times. Partial matches must also meet a motion-amplitude criterion.

**The command reports duplicates and leaves the source motion files intact.**

## 3. Dataset Splitting

**Split a motion library into training and holdout sets to evaluate generalization to unseen motions.**

PartyMimic's [splits.py](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/tools/diversity/datacard/splits.py) supports two split strategies.

### 3.1 Source-held-out Split

Hold out all motions from a data source. The following split, for example, tests generalization to KungfuAthlete.

| Data source | Purpose |
|---|---|
| LAFAN1 | Training |
| BONES-SEED | Training |
| Kneel/Crawl | Training |
| XtremeMotion | Training |
| KungfuAthlete | Held-out test |

```bash
uv run --extra data python -m supermimic.data_process.diversity.datacard splits source \
  --dataset results/diversity/work/train_fs.npz \
  --holdout-groups kungfu \
  --out results/diversity/report/split_source.json
```

Here `kungfu` refers to the group named by `--source kungfu=...` in section 1. This is a custom split example. Section 3.4 describes the split for PartyMimic's main training runs.

### 3.2 Cluster-held-out Split

If a dataset contains many similar walking clips, a random split can put very similar motions in both training and test sets.

A cluster-held-out split groups similar recordings into motion families and holds out entire families. The simplified example below uses motion names.

```text
All motions
├── Ordinary walking   → training set
├── Jogging            → training set
├── Turning in place   → training set
├── Lateral jumping    → holdout set
└── Specific rolls     → holdout set
```

The program first measures the proportion of different types of windows in each recording. One recording might be mostly walking, while another includes walking, crouching, and standing up. Their overall motion distributions can differ substantially even if both contain walking windows.

The program merges fine-grained window clusters into 128 coarse clusters by default, represents each recording's distribution as a histogram, and applies hierarchical clustering within each category to form motion families based on distribution similarity. A family can contain multiple motion types, and one motion type can appear in multiple families.

Run `fit-reference` from section 4.2 before splitting.

```bash
uv run --extra data python -m supermimic.data_process.diversity.datacard splits cluster \
  --dataset results/diversity/work/train_fs.npz \
  --reference results/diversity/reference \
  --frac 0.1 \
  --bins 128 \
  --seed 0 \
  --out results/diversity/report/split_cluster.json
```

`--frac 0.1` targets a holdout of about 10% of the duration in each category. The actual fraction depends on the sizes of whole motion families.

Both methods use [datasets.py](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/tools/diversity/datacard/datasets.py) to identify clips and mirrored variants from the same original recording and try to keep them in the same set. They write a JSON split manifest and leave motion files in place. Prepare training and holdout data separately using the `train` and `heldout` lists.

### 3.3 Effect of Cluster-held-out Splits on Training Diversity

**Holding out complete motion families can reduce training diversity as part of the generalization test.**

The example below assumes that rolls and crawling each form a distinct family and both families are held out. The counts are illustrative.

| Motion type | Original count | Random-split training | Cluster-split training |
|---|---:|---:|---:|
| Walking | 1,000 | 900 | 1,000 |
| Running | 500 | 450 | 500 |
| Jumping | 300 | 270 | 300 |
| Rolling | 100 | 90 | 0 |
| Crawling | 100 | 90 | 0 |
| **Total** | **2,000** | **1,800** | **1,800** |

Both training sets contain the same number of clips. The cluster-held-out training set has no rolling or crawling motions.

Split strategies serve different experimental purposes.

| Split strategy | Training diversity | Main evaluation goal |
|---|---|---|
| Random split by original recording | Usually high | Generalization to new clips of familiar motion patterns |
| Source-held-out | Depends on the sources | Generalization to an independent data source |
| Cluster-held-out | Can decrease | Generalization to unseen motion patterns |
| Full training library with an independent test set | Retains as many existing training motions as possible | Final model performance |

Two measurements help evaluate a split.

- To measure **motion patterns retained in training**, compare occupied clusters, effective clusters, and external test coverage before and after the split using the same PCA and cluster centers. Removing many duplicates can increase the effective cluster count by balancing the distribution.
- To measure **differences between holdout and training motions**, inspect `summary.novelty` in `split_cluster.json`. A larger `heldout_d1_median` than `random_unit_split_d1_median` means that windows in the cluster holdout are generally farther from their nearest training neighbors.

### 3.4 PartyMimic Main Training Split

PartyMimic's [main G1 experiment](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/docs/index.html#results) uses the following data organization.

| Dataset | Training set | Test set |
|---|---:|---:|
| LAFAN1 | 40 | — |
| BONES-SEED | 10,000 | — |
| Kneel/Crawl | 56 | — |
| KungfuAthlete | 635 | 308 |
| XtremeMotion | 14 | — |
| MotionDecode | — | 228 |
| **Total** | **10,745** | **536** |

MotionDecode is an independent test source with 80 Loco, 48 Mani, 40 Dance, and 60 Ground clips. KungfuAthlete is split by [original video source](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/manifests/kungfu_split.json), with the 308 held-out clips forming the Extreme test set. The main training runs use the full training library without a cluster holdout.

For a general-purpose full-body tracking model, the following setup is recommended.

- Use K-means diversity selection to build a varied **training set**.
- Use independent data sources or original recordings for the **test set**, and check it for duplicates.
- Use Cluster-held-out for **additional generalization experiments** on unseen motion patterns.

Clustering serves two distinct purposes.

| Tool | Purpose |
|---|---|
| [bones_subset.py select](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/tools/data/bones_subset.py) | Maximize training motion diversity within a fixed clip budget |
| [datacard splits cluster](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/tools/diversity/datacard/splits.py) | Hold out motion families to test generalization |

In the [BONES-SEED selection comparison](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/docs/index.html#adapt-data), random selection of 10,000 clips covered 2,106 out of 3,742 content labels. The diversity-selected training set of the same size covered all 3,742 labels and 146 motion types. Use the [original subset manifest](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/manifests/bones_seed_div10k.txt) to reproduce the main experiment.

## 4. PCA, Clustering, and Coverage

These three operations form the core of motion diversity analysis.

### 4.1 PCA Dimensionality Reduction

PCA compresses G1's 276-dimensional window features to 32 dimensions by default, retaining the main sources of motion variation and reducing the cost of clustering and distance calculations.

When the robot crouches, knee angle, hip angle, and root height change together. PCA finds the main directions of such correlated changes in the training data and represents each window with fewer coordinates.

See [embed.py](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/tools/diversity/datacard/embed.py).

### 4.2 K-means Clustering

K-means groups the reduced motion features into 2,000 clusters by default. It repeatedly assigns each window to its nearest center and updates each center to the mean of its assigned windows.

```text
276-dimensional kinematic features
        ↓ PCA
32-dimensional kinematic features
        ↓ K-Means
2,000 motion cluster centers
```

See [codebook.py](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/tools/diversity/datacard/codebook.py).

The same command runs PCA and K-means.

```bash
uv run --extra data python -m supermimic.data_process.diversity.datacard fit-reference \
  --features results/diversity/work/train_fs.npz \
  --components 32 \
  --clusters 2000 \
  --seed 0 \
  --out-dir results/diversity/reference
```

The command saves the PCA transform, cluster centers, and coverage distance threshold. Keep `--reference` and `--target` fixed when comparing training library versions so that all versions are evaluated on the same basis.

### 4.3 Coverage

If 850 of 1,000 test windows have a training window within a fixed distance threshold, coverage is 85%.

For each test window, find the nearest training window and check whether the distance is at most the threshold. By default, estimate the threshold from the training reference pool. For sampled windows, find the fifth nearest neighbor from a different source recording and take the median of those distances.

Coverage helps determine the following.

- Whether training data covers test motions.
- Whether a new source contributes new motion patterns.
- Which test motions are rare in training.
- Which motions are worth collecting next.

See [coverage.py](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/tools/diversity/datacard/coverage.py), [knn.py](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/tools/diversity/datacard/knn.py), and [card.py](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/tools/diversity/datacard/card.py).

### Commands

```bash
uv run --extra data python -m supermimic.data_process.diversity.datacard card \
  --dataset results/diversity/work/train_fs.npz \
  --target results/diversity/work/test_fs.npz \
  --reference results/diversity/reference \
  --dedup results/diversity/report/duplicates.json \
  --out-dir results/diversity/report \
  --stem g1_analysis
```

If you skipped section 2, replace `--dedup results/diversity/report/duplicates.json` with `--dedup auto`.

```text
results/diversity/report/
├── g1_analysis.json
├── g1_analysis.md
├── g1_analysis_novelty.csv
└── g1_analysis_arrays.npz
```

Read `g1_analysis.md` for the report and use `g1_analysis_novelty.csv` to find test motions that are rare in training. The report has several coverage metrics. Compare its fixed-radius `fixed tau` column with `data.json` from section 1.

Coverage measures similarity between training and test motions. Use a simulation evaluation to establish how reliably the model tracks them.

| Feature | Purpose |
|---|---|
| `diversity/datacard/coverage.py` | Measures dataset coverage offline |
| `bones_subset.py cover` | Compares nearest-neighbor distances from the candidate pool and holdout motions to a BONES subset offline |
| `cover_with_prior` | Uses a motion prior to adjust the sampling distribution during training |

## 5. Visualize the Analysis

Plot the analysis results from section 1.

See [figure.py](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/tools/diversity/figure.py).

```bash
uv run --extra data python -m supermimic.data_process.diversity.figure \
  results/diversity/work \
  results/diversity/report \
  results/diversity/coverage.png
```

The figure contains two panels. The example below uses the results bundled with PartyMimic.

![t-SNE distribution of PartyMimic training windows and coverage by test group](https://raw.githubusercontent.com/Roboparty/PartyMimic/b8836053acb2f096477b896dd5231e498f073aa9/docs/static/data.png)

| Left panel | Right panel |
|---|---|
| t-SNE distribution of motion features | Test coverage bar chart |
| Each point is one motion window | Each bar is the coverage of one test group by a combination of training sources |
| Colors identify data sources | Shows coverage as sources are added |
| Shows overlap between sources | Shows each added source's contribution |

The left panel samples windows from each source and maps their high-dimensional features to two dimensions with t-SNE, showing whether similar motions group together. The right panel adds sources in `--source` order.

```text
LAFAN1
LAFAN1 + BONES
LAFAN1 + BONES + Kneel
LAFAN1 + BONES + Kneel + Kungfu
LAFAN1 + BONES + Kneel + Kungfu + Xtreme
```

In the [original statistics](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/docs/static/data.json), adding BONES-SEED raised Mani coverage from 16.0% to 57.3%. Adding KungfuAthlete raised Extreme coverage from 7.0% to 14.7%. The two sources contribute different motion patterns, and changing their order can change each incremental gain.

## 6. End-to-End Workflow

```text
Training motion NPZs + test motions
             │
             ▼
         analyze.py
             │
             ├── train_fs.npz
             ├── test_fs.npz
             ├── data.json
             │
             ├── figure.py ──────────── Visualization
             │
             ├── dedup ──────────────── Duplicate motion detection
             │
             ├── splits source ──────── Split by source
             │
             └── fit-reference
                     │
                     ├── PCA
                     ├── K-Means
                     │
                     ├── splits cluster ── Split by motion family
                     │
                     └── card ──────────── Full analysis report
```

## Appendix: Original PartyMimic Entry Points

When running from `/media/sdc/lwy/open-source/PartyMimic`, replace command prefixes and kneel/crawl paths as shown below. The source links in this document point to the PartyMimic implementation.

| Hugging-SuperMimic | PartyMimic |
|---|---|
| `uv run --extra data python -m supermimic.data_process.diversity.analyze` | `uv run --with scikit-learn python tools/diversity/analyze.py` |
| `uv run --extra data python -m supermimic.data_process.diversity.figure` | `uv run --with scikit-learn python tools/diversity/figure.py` |
| `uv run --extra data python -m supermimic.data_process.diversity.datacard` | `uv run --with scikit-learn python -m tools.diversity.datacard` |
| `data/motions/g1/kneel_crawl/` | `assets/motions/kneel_crawl/g1/` |
| `bash supermimic/scripts/data/build_library.sh datacard_g1` | `bash tools/download_data.sh`, which also prepares LAFAN1 and robot assets |
| `bash supermimic/scripts/data/build_library.sh g1` | `bash tools/data/build_library.sh g1` |

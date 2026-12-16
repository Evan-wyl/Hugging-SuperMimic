# PartyMimic Training Sampling Schedule

Training samples at three points. **Simulation reset sampling** picks a reference motion frame for a new episode. **World model sampling** takes contiguous real simulation transitions from replay. **Policy start sampling** takes a real simulation state from replay and uses the current policy and world model to predict the subsequent trajectory.

The default sampler uses `div_k=24`, `div_tau=0`, and `fail_reset=0.3`, with `reset_alloc` and `start_alloc` set to `none`. The README project recipe enables Cover reset allocation and policy start weighting. [Training defaults](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/train.py#L95) · [Project recipe](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/README.md#L44)

## Simulation Reset Sampling

Reference motions load at 50 Hz and are split into roughly one-second bins of up to 50 frames. A reset samples a bin and then a random frame within it, leaving at least one step of reference motion. [Motion bins](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/motion.py#L108) · [Reference frame sampling](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/env.py#L219)

### Default Reset Probabilities

The table shows the default mixture with `--fail_reset 0.3` once failures have been recorded.

| Component | Share | Sampling rule |
| --- | ---: | --- |
| Motion diversity | 35% | Choose uniformly among nonempty clusters out of 24 motion-bin clusters, then choose a bin uniformly within the cluster. |
| Current low return | 28% | Favor start bins with low recent discounted returns. |
| Historical low return | 7% | Sample from a long-term moving average of low-return probabilities to retain practice on past difficulties. |
| Pre-failure resets | 30% | Use recent termination records to allocate resets to the bin before a failure within the same motion. |

Before the first failure, the first three components have weights **50% / 40% / 10%**. Once failures are recorded, multiply those weights by 70% and mix in 30% pre-failure resets. A failure at 1.6 seconds increases the weight of the 0–1 second bin of the same motion. A failure at 0.6 seconds also adds weight to the 0–1 second bin because it has no preceding bin. Frame selection within the bin can still pick a time after 0.6 seconds. [Previous-bin mapping](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/env.py#L195) · [Reset mixture](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/env.py#L219) · [Failure updates](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/env.py#L387)

### 24 Bin Clusters and `div_tau`

With `div_k=24`, the clustering samples are **one-second bins across the entire library**. Bins from one reference motion can enter different clusters. Each bin has five features.

| Feature | Within-bin statistic |
| --- | --- |
| Root height | Mean |
| Root height | Standard deviation |
| Root horizontal velocity | `log(1 + mean horizontal speed)` |
| Root yaw rate | Mean absolute value |
| Joint velocity | `log(1 + mean joint velocity vector norm)` |

Each column is standardized before Euclidean K-means. Initial centers are sampled randomly with seed `0`, and clustering runs for 50 iterations. [Bin features and clustering](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/motion.py#L123)

Each nonempty cluster's weight is `bin_count ** div_tau`. Normalize weights to cluster probabilities and sample uniformly within the chosen cluster. The default `div_tau=0` gives equal probability to every nonempty cluster. At `0.5`, weights scale with the square root of bin count. At `1`, every bin has the same diversity sampling probability. For clusters with 100 and 1,000 bins, at `div_tau=0` each bin in the smaller cluster is ten times as likely to be sampled. [Cluster weights](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/env.py#L187)

### Current and Historical Low Returns

1. **Record returns by start bin.** Record each episode's actual discounted return. When the clip ends normally or reaches the time limit, estimate its remaining discounted return using the episode's mean per-step reward. For tracking failures, accumulate return through failure. When multiple episodes starting in the same bin finish on the same step, average their returns and update the estimate with **80% old estimate + 20% batch mean**. [Per-bin returns](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/env.py#L387) · [Return moving average](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/env.py#L90)
2. **Convert low returns into current weights.** Compute `−25 × bin return estimate / maximum discounted return` for each bin and apply softmax across all bins. A bin with normalized return 0.4 is about 12.2 times as likely as one with return 0.5 in this distribution. [Low-return weights](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/env.py#L219)
3. **Retain historical weights.** Whenever an environment resets, update the historical distribution with **99.9% old historical probability + 0.1% current probability**. If a bin's current probability falls from 10% to 2% and its historical probability was 10%, the first update leaves it at 9.992%. Practice on past difficulties gradually tapers off. [Historical weight update](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/env.py#L219)

## World Model Sampling and Default Policy Start Sampling

| Training component | Sampling rule | Default length |
| --- | --- | --- |
| World model | Uniformly sample an environment and start time from replay and read consecutive transitions of that environment. Mask transitions after any reset or external push interrupts the window. | 8 steps |
| Policy and critic | Uniformly sample environments and times from replay and keep starts with enough reference motion remaining. Roll out the current policy in the world model from the sampled states to generate trajectories for updates. | 32 steps |

Reset sampling affects which data enters replay and indirectly changes the sample distributions seen by the world model and policy. `--start_alloc lp` directly adjusts policy start sampling weights. [Replay sampling](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/buffer.py#L89) · [World model update](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/train.py#L748) · [Policy start filtering](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/train.py#L776) · [Policy rollout](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/train.py#L940)

## Adaptive Resets with `Cover`

The README recipe uses `--reset_alloc lp --alloc_lambda 0.15 --alloc_last 1` for a final mixture of **85% default distribution + 15% Cover distribution**. The default portion already includes pre-failure resets. [README recipe](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/README.md#L44) · [Final mixture order](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/env.py#L229)

### Why Use Cover

Standard resets already adapt to training performance. Diversity sampling covers one-second bins with different motion features. Low-return sampling favors difficult starts, and pre-failure resets let the robot practice entering motions that often fail. **Cover reserves some reset probability for feasible types of motion with large current tracking gaps.** It clusters whole motions and allocates probability to clusters, letting multiple feasible bins in a selected cluster receive practice. [Standard resets](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/env.py#L219) · [Cover design](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/spot.py#L1)

Suppose the robot tracks both **sitting in a chair** and **turning quickly** poorly. Standard low-return sampling can favor both. With no chair in simulation, the offline prior excludes likely chair-supported motions from allocation within the Cover branch. Feasible quick turns with a large tracking gap get more practice. Clusters that temporarily drop out of the top eight can retain a decaying share through the historical floor. The README recipe uses the 85% standard mixture for broad coverage and the 15% Cover mixture for focused practice. [Feasibility prior](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/spot.py#L211) · [Historical floor and within-cluster allocation](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/spot.py#L264)

### 128 Whole-Motion Clusters

`Cover` uses **whole motions** as samples and targets **128 clusters** across the library by default. Each complete motion has one cluster, and copies named like `__cN` inherit the original cluster. Clustering uses the following nine features. [Whole-motion features](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/spot.py#L26) · [Cluster assignments](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/spot.py#L63)

| Category | Features |
| --- | --- |
| Root height | Mean, minimum, and standard deviation |
| Root uprightness | Minimum and mean of rotation matrix entry `R[2,2]` |
| Magnitude of 3D root angular velocity | Mean and RMS |
| Joint velocity | RMS across all frames and joints |
| Root horizontal speed | Mean |

Standardize each column using the library mean and standard deviation and clip to `[-5, 5]`. K-means++ chooses the first center randomly, then samples subsequent centers with probabilities proportional to squared distance to the nearest existing center. Clustering uses Euclidean distance, 50 iterations, and the training `--seed`, and removes empty clusters at the end. Cluster membership stays fixed during training while sampling weights update periodically. [K-means++ implementation](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/spot.py#L41) · [Clustering parameters](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/train.py#L1128)

### Splitting Motions into Segments

Starting from each motion's first one-second bin, group consecutive bins in chunks of `--alloc_seg`, up to **16 bins** by default. The remainder forms its own segment. A motion with 37 bins becomes **16 + 16 + 5**. Counting restarts for the next motion. [Motion segmentation](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/alloc.py#L42) · [Segment parameter](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/train.py#L117)

Each segment records its recent tracking loss, cumulative visit count, and recent visit share. If a long motion starts with stable walking and ends with a turn that often falls, the two parts get separate loss estimates and start weights. The whole motion still determines their cluster assignment. [Segment statistics](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/alloc.py#L81) · [Segment-to-cluster mapping](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/spot.py#L81)

### Per-Step and Recent Segment Loss

Each simulation transition adds a visit to the segment containing its reference frame. Its reward and termination flag give the loss below. The normalizing constant `r_max` is **0.1 per control step**, from tracking reward weights summing to 5 times a 0.02-second control step. Failure termination adds 5. Normal clip ends and time limits add zero penalty. [Reward constant](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/mdp.py#L42) · [Cover initialization](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/train.py#L1128) · [Loss statistics](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/alloc.py#L81)

```text
Step loss = 1 − clamp(step reward / 0.1, 0, 1) + 5 × failure termination flag
```

If a segment receives ten steps with reward 0.08 and one ends in failure, nine normal steps each have loss 0.2 and the failure step has loss 5.2. The mean is **(9 × 0.2 + 5.2) / 10 = 0.7**. On the first visit, initialize the recent loss to the batch mean.

A **cumulative average** weights each simulation step seen so far equally. Four steps with mean 0.2 followed by six steps with mean 0.7 give **(4 × 0.2 + 6 × 0.7) / 10 = 0.5**. In a batch update, this is 40% old mean and 60% new batch mean.

The implementation compares two weights at each collection. Let `cnt` be the number of new samples for the segment and `N` its total visit count including the new samples. The cluster gap uses recent loss `self.fast`, with a default per-sample exponential coefficient of `1 / 256`. [Recent loss update](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/alloc.py#L81)

```text
Cumulative average weight = cnt / max(N, 1)
Exponential weight        = 1 − (1 − 1 / 256) ** cnt
Applied update weight    = max(cumulative average weight, exponential weight)
New recent loss          = old recent loss + applied update weight × (batch mean loss − old recent loss)
```

With exactly one step for the segment per batch, the weights are equal on the **256th visit**. The exponential weight is larger from the **257th** onward. At the 1,000th visit the cumulative average gives the sample **0.1%**, and the exponential average still gives it about **0.39%**. The implementation uses the larger weight to keep the estimate responsive to new data. Visits are counted **per segment**. Different segments can use different weights in the same round, and the crossover depends on `cnt` for larger batches. Segments with no new samples retain their recent loss. [Visit counts and weight comparison](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/alloc.py#L85)

### Aggregate Segment Gaps into Cluster Gaps

1. **Compute the library baseline.** The library includes **every segment** cut from training motions. Every segment's recent loss counts equally. Use the library's mean loss estimate for unvisited segments, then sort and take the fifth percentile as a common baseline. [Gap baseline](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/alloc.py#L121)
2. **Compute the segment gap.** Subtract the baseline from recent segment loss and clamp at zero. With recent loss 0.7 and baseline 0.1, the gap is **0.6**. [Segment gap](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/alloc.py#L124)
3. **Compute the raw cluster gap.** Within each cluster, take the weighted mean gap over **feasible and visited** segments, weighted by the number of one-second bins they contain. The offline prior determines feasibility. A visited segment has at least one recorded training step. [Within-cluster aggregation](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/spot.py#L240)
4. **Normalize.** For each cluster whose visited segments cover at least half of its feasible bins, divide the raw gap by the mean raw gap of all clusters meeting that threshold. Use a denominator of 1 if the mean is zero or no clusters qualify. Clusters below the threshold use a normalized gap of 1 for the time being. [Coverage and normalization](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/spot.py#L245)

### Motion Prior, Feasible Bins, and Angular Velocity

`motion_prior.py` extracts `unsup` and `angvel` offline for each reference motion. **Features are extracted per motion, then aggregated into a prior per cluster.** [Per-frame calculation](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/tools/motion_prior.py#L63) · [Prior aggregation](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/spot.py#L211)

- **`unsup` is the fraction of frames that appear to lack support.** The script loads each frame's root pose and joint angles into MuJoCo, computes the center of mass using forward kinematics and link masses, and differentiates its smoothed trajectory twice to estimate vertical acceleration `a_z`. A frame counts when both conditions hold. First, none of the designated support sites (including ankles, knees, wrists, pelvis, and torso) is below its own near-ground height threshold. Second, `abs(a_z + g) > g / 2`. Up is positive and `g = 9.81 m/s²` is a positive magnitude, so `a_z + g` equals `a_z − (−g)`, the deviation from free fall. [Support sites and thresholds](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/tools/motion_prior.py#L31) · [Center of mass and test](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/tools/motion_prior.py#L67)
- **`angvel` is the 95th percentile of the root's 3D angular speed over the motion.** Compute the 3D rotation angle between adjacent root quaternions and divide by the frame interval. Turns, rolls, and pitch changes can all affect the metric. It serves as a measure of dynamism and gives feasible dynamic motions with poor tracking more practice. [Angular velocity statistic](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/tools/motion_prior.py#L85) · [Prior motivation](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/spot.py#L1)

In a jump frame with the support sites in the air and the center of mass in free fall, typically only the first condition holds. If the robot stands still on a table and all support sites exceed flat-ground thresholds, center-of-mass acceleration near zero is about 9.81 m/s² away from free fall, above the 4.905 m/s² threshold. The flat-ground prior counts such frames toward `unsup`.

**Feasibility is decided per whole motion.** With `unsup < 0.10`, all bins and segments of that motion count as feasible. Exactly 10% fails the test. Without a prior file, all motions are feasible and angular velocity weights are 1. If a provided prior lacks a motion, treat it as feasible and use the median angular velocity of matched motions. [Feasibility and missing entries](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/spot.py#L208)

For each cluster, compute the **fraction of bins that are feasible** and the bin-count-weighted mean `angvel` of feasible motions. Multiply them and divide by the largest raw prior score in the library. The 95th percentile is used for this prior score. Clustering uses angular velocity mean and RMS from the earlier table. [Cluster prior formula](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/spot.py#L224)

| Motion | Bin count | Apparently unsupported frames | Angular velocity metric | Feasible bin count |
| --- | ---: | ---: | ---: | ---: |
| A | 8 | 2% | 2 rad/s | 8 |
| B | 12 | 6% | 5 rad/s | 12 |
| C | 10 | 15% | 6 rad/s | 0 |

```text
Feasible bin share             = (8 + 12) / (8 + 12 + 10)       ≈ 66.7%
Mean feasible angular speed   = (8 × 2 + 12 × 5) / (8 + 12)     = 3.8 rad/s
Raw cluster prior score       = feasible bin share × mean feasible angular speed ≈ 2.53
Cluster ranking score         = normalized tracking gap × normalized motion prior
```

### Updating Cluster Allocations Every 250 Iterations

The training loop calls the scheduler at every iteration. By default, it recomputes the Cover allocation and decays peaks once every **250 iterations**. Between updates, it reuses the Cover distribution while standard resets continue to respond to returns and failures. [Scheduler call](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/train.py#L1502) · [Update interval](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/spot.py#L202) · [Update condition](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/spot.py#L253)

1. **Compute the new allocation.** Take the eight highest-scoring clusters (`--cover_m`) and divide each score by their sum. Cap each share at `--cover_cap` (**20%** by default), and redistribute excess proportionally among positive-score candidates below the cap. If A scores 4 and the other seven clusters score 1 each, A starts at about 36.4% and ends at 20%, while each of the others gets about 11.4%. [Ranking and cap](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/spot.py#L264)
2. **Apply the historical floor and record the new peak.** The three lines below describe each update. The allocation takes the larger of the new share and the floor. Each cluster stores one peak. If the scheduler stops allocating to a cluster, it zeros that cluster's score and historical peak. [Peaks and stopping](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/spot.py#L259)
3. **Keep total probability at 100%.** If all cluster shares after applying floors sum to more than 100%, scale them down proportionally. If their sum is below 100%, fill the remainder using the base distribution, which uses the configured diversity-bin weights. [Renormalization and remainder](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/spot.py#L282)

```text
New peak                     = max(old peak × 0.995, new share)
Floor                        = 0.5 × new peak
Share before renormalization = max(new share, floor)
```

For eligible clusters, a floor that can raise the allocation equals **old peak × 0.995 × 50%**. If the new share sets a new peak, half of that peak is already below the new share. With an old peak of 20%, the historical floor is 9.95%. A new share of 3% becomes 9.95% before normalization, while a new share of 12% stays at 12%. Both cases store the decayed peak of 19.9%. This retains some practice when a previously allocated cluster drops out of the top eight. [Peak decay implementation](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/spot.py#L280)

### From Cluster Shares to Bin Reset Probabilities

Divide each cluster share among its segments in proportion to **feasible bin count**, then evenly across the feasible bins in each segment. This is equivalent to distributing the cluster's ranked share evenly across all its feasible bins. Segment tracking loss feeds the cluster gap, and the final segment reset share feeds policy start weighting. [Within-cluster allocation](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/spot.py#L287) · [Bin probability](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/alloc.py#L161)

If cluster A receives **20% of Cover probability** and has 20 feasible bins, a segment with five of those bins gets **20% × 5 / 20 = 5%**, giving each of its bins **1%** of Cover probability. In the README recipe, multiplying that **1%** by `alloc_lambda=0.15` contributes **0.15 percentage points** to the actual reset probability, alongside **85%** of the bin's probability in the standard reset distribution. [Final reset distribution](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/env.py#L229)

### Generate a Motion Prior

Generate the offline prior with `tools/motion_prior.py` from the motion library actually used in training. The script reads nested directories recursively and writes features per motion, which Cover aggregates by cluster at startup. Pass the generated NPZ with `--motion_prior`. The project recipe sets `--cover_win 100000000`, making the relative-progress window for stopping allocation much longer than the training run. [Motion prior parameter](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/train.py#L118) · [Project recipe](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/README.md#L44) · [Allocation stopping rule](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/spot.py#L259)


## Policy Start Weighting with `--start_alloc lp`

Even with a large reset share, a segment may contribute few states to replay if the robot quickly fails after starting there. With `--start_alloc lp`, each candidate start gets the weight of its segment.

```text
Start weight = clamp(segment's current mixed reset probability / segment's recent actual visit share, 0.1, 10)
```

The **numerator** sums the final mixed reset probabilities of all bins in the segment, including standard resets and Cover if enabled. The **denominator** is an exponential moving average of the segment's fraction of all simulation steps. Each collection updates it with 99.9% old share and 0.1% current share. [Reset shares and weights](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/alloc.py#L166) · [Actual visit shares](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/alloc.py#L81)

Suppose segments A and B each have 10% reset probability. A often fails quickly and produces only 2% of recent simulation steps, so its start weight is **5**. B generally tracks longer and produces 20% of steps, so its start weight is **0.5**. These ratios are separate even for two segments from the same motion.

Uniformly sample `4 × batch_size` candidates from replay and exclude any with too few reference frames to roll out the full prediction window. Use Gumbel top-k to take the `batch_size` candidates with the highest log weights plus random noise. Weights such as 5 and 0.5 are relative. Selection rates also depend on the candidates and the weights of other segments. [Candidates and weighted sampling](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/train.py#L776)

### World Model Rollouts from Sampled Starts

Suppose a sampled state comes from a turn previously recorded in MuJoCo. The robot has its left foot on the ground and has just raised its right foot. Training loads that state and its observation history, and the **current policy** uses the reference command to produce a control action. The **world model** predicts the next state from the state and action, and the policy uses that predicted state to choose the next action. Repeat for **32 steps** by default to produce a predicted trajectory. [Replay state and history](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/buffer.py#L103) · [One-step prediction](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/train.py#L604) · [Policy rollout](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/train.py#L940)

### What Start Weighting Affects

`--start_alloc lp` weights the **selection of candidate starts from replay**. A weight of 5 makes a candidate more likely to be selected. Replay states, actions, and rewards keep their stored values, and the rollout return calculation is unchanged. The starting distribution affects both policy and critic training because the critic builds GAE targets from the predicted trajectories. [Start sampling](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/train.py#L776) · [Policy returns](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/train.py#L973) · [Critic update](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/train.py#L1038)

Simulation resets and world model fitting have their own sampling paths. The reset distribution picks reference start frames for MuJoCo. World model fitting samples separate contiguous simulation windows from replay, eight steps by default. Policy starts generate predicted trajectories, and replay windows supply real simulation data to fit dynamics. [Simulation resets](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/env.py#L219) · [World model window sampling](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic/train.py#L748)

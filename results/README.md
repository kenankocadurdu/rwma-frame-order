# Results

The tables that `scripts/reproduce.py analyze`, `supplement.py`, `shuffled_training.py`,
`mask_regions.py` and `mask_trace.py` write, one folder per analysis. The list of runs and the
predictions of single patients are not included.
`python scripts/plot_epoch_curves.py --results --out epoch_curves.pdf` draws Figure 1 of the
paper from these files.

## Folders

| Folder | Content | In the paper |
|---|---|---|
| `main` | pooling, BiGRU, single frame, unit prior | Table 2, Table 4, Sect. 4.1 and 4.2 |
| `video` | pooling, BiGRU, R(2+1)D-18, unit prior | Table 2, Table 4, Sect. 4.2 and 4.3 |
| `shuffled_training` (HMC-QU) | R(2+1)D-18 trained on shuffled frames against the same model trained on ordered frames, and against the BiGRU | Table 2, Sect. 4.3 |
| `shuffled_training_frame_order` (HMC-QU) | reversal and 20 shuffles of the test frames for the models trained on shuffled frames | Sect. 4.3 |
| `shuffled_training_ordered_test` (HMC-QU) | the same models on ordered test frames, unit prior | – |
| `frame_order`, `video_frame_order_gru`, `video_frame_order_r2p1d` | reversal and 20 shuffles of the test frames | Table 3, Sect. 4.3 |
| `shuffled`, `video_shuffled_gru`, `video_shuffled_r2p1d` | one shuffle, the first of the 20, with a CI | Table 3 |
| `order_gru`, `order_r2p1d` | positive control | Sect. 4.3 |
| `masked_regions` | positive control with masked image regions | Sect. 4.3 |
| `masked_trace` (HMC-QU) | RWMA models with the colored ECG trace visible and masked | Sect. 4.3 |
| `epoch_curve`, `order_epoch_curve` | response to shuffling and positive control at 15 epochs | Figure 1, Sect. 4.4 |
| `long`, `long_shuffled` | training for 100 epochs without early stopping | Sect. 4.4 |
| `threshold` (SegRWMA) | thresholds chosen on the validation split | Sect. 4.2 |
| `supplement` | comparison with the unit prior, within-region AUROC, share of units called abnormal, BiGRU against pooling with matched calls (HMC-QU), scale of the changes, selected epochs, saturation | Table 2, Table 3, Sect. 4.2 to 4.4 |

## Files

| File | One row per |
|---|---|
| `models.csv`, `groups.csv` | model (or condition, epoch): mean of the replicates, CI, range over the replicates |
| `replicates.csv` | model and replicate (seed) |
| `contrasts.csv` | difference `b - a`, or perturbed minus ordered, with its paired CI |
| `contrast_replicates.csv` | difference and replicate |
| `per_unit.csv`, `per_unit_mean.csv` | region |
| `confusion.csv` | cell of the confusion matrix |
| `patient_level.csv` | model, group of patients and replicate (HMC-QU) |
| `subgroups.csv` | patients with and without a color-mapped video (`colorized`, 26 patients: more than 5% colored pixels in the first frame) or an A2C video from HMC-QU-TAU (`tau`) |
| `logit_change.csv`, `logit_change_pooled.csv` | perturbation: size of the change of z, share of changed predictions |
| `prediction_change.csv`, `prediction_change_pooled.csv` | the same for P(abnormal) and one shuffle |
| `thresholds.csv` | model, seed and fold: chosen threshold |
| `selected_epochs.csv` | model, or experiment and model: median and range of the selected epoch |
| `bootstrap_seeds.csv`, `bootstrap_seeds_summary.csv` | bootstrap seed: CI of shuffled minus ordered training in macro-F1; range over the 200 seeds, and the CI from all their draws |
| `shuffling.csv` | model, with the ECG trace visible or masked: response to shuffling |

The tables of `supplement` and `masked_regions` are described at the top of
`scripts/supplement.py` and `scripts/mask_regions.py`.

`_ci_low` and `_ci_high` are the limits of the 95% patient-cluster bootstrap interval,
`_rep_min` and `_rep_max` the range over the five replicates. `diff_min` and `diff_max` are the
range over the 20 permutations; that is not a confidence interval. `dz` is the change of
z = log P(abnormal) − log P(normal). `changed_pred` is a fraction.

Only `main/contrasts.csv` has tests: `p` for the primary comparison (BiGRU minus pooling in
macro-F1), and `p_holm`, adjusted with Holm's method, for the three secondary ones (`family`).
Everything else is descriptive. For the primary comparison on HMC-QU, `within_margin` and
`beyond_margin` say whether the interval lies inside or outside ±0.03; it does neither.

## What the numbers do not show

- **Two datasets, two analyses.** Nothing is pooled over HMC-QU and SegRWMA, and their numbers
  should not be ranked against each other.
- **SegRWMA is small.** 21 of 1212 units are abnormal, from 13 patients. Its intervals are wide.
- **A change under shuffling is not a gain from order.** Shuffled clips are also unusual input.
- **Matched calls are a comparison, not a decision rule.** The number of calls (260) comes from the
  test labels. An interval that contains 0 does not show that the two models are equal, or that
  the number of calls is the reason for their difference. Only this one number of calls was looked
  at. The interval covers the sampling of patients, not the randomness of training: the five
  replicates gave differences between −0.029 and +0.020.
- **Training on shuffled frames** was done with one model on one dataset. It shows that this
  macro-F1 is also reached without frame order, not that the model trained on ordered frames
  makes no use of order. The interval of the change lies within ±0.03, but only narrowly: with
  200 other bootstrap seeds, its lower limit was between −0.0314 and −0.0281, and below −0.03
  with 39 of them (all their draws together: −0.0296 to 0.0062). It covers the sampling of
  patients, not the randomness of training: the five replicates gave changes between −0.033 and
  +0.023. Shuffled clips are also unusual input for filters that were pretrained on ordered
  video.
- **15.9% and 13.2% answer different questions.** They are the shares of predictions that
  shuffling changed in R(2+1)D-18 after training on shuffled and on ordered frames. For the
  first model, the ordered clips were the unusual input. The two should not be compared.
- **The positive control on SegRWMA has a limit.** The BiGRU reached 0.992, but 0.543 with the
  lower image quarter masked. It shows that an order cue can be read, not that it is read from
  the heart.
- **Epoch curves come from retrained models** (seed 0), not from the selected checkpoints, and an
  epoch of the order task has about twice as many steps as an RWMA epoch.
- **`long` and epoch 100 of `epoch_curve` are one result for the BiGRU, not two.** The two runs
  gave the same predictions byte for byte, on both datasets.
- **SegRWMA after 100 epochs.** That model called 4 of 1212 units abnormal and found none of the
  21 abnormal ones; its small response to shuffling has to be read with that in mind.

## Numbers that the paper leaves out

**Patient level on HMC-QU.** A patient is positive if one region is. Means of five replicates.

| Patients | Model | F1 | Sensitivity | Specificity | Precision | Accuracy |
|---|---|---:|---:|---:|---:|---:|
| all 154 | Order-free pooling | 0.785 | 0.892 | 0.296 | 0.702 | 0.683 |
| all 154 | BiGRU | 0.793 | 0.902 | 0.315 | 0.710 | 0.696 |
| all 154 | Single frame | 0.780 | 0.890 | 0.281 | 0.697 | 0.677 |
| all 154 | R(2+1)D-18 | 0.804 | 0.908 | 0.356 | 0.725 | 0.714 |
| all 154 | All patients called MI | 0.787 | 1.000 | 0.000 | 0.649 | 0.649 |
| 125 whose A2C video is not from HMC-QU-TAU | Order-free pooling | 0.805 | 0.900 | 0.262 | 0.730 | 0.701 |
| 125 whose A2C video is not from HMC-QU-TAU | BiGRU | 0.803 | 0.905 | 0.236 | 0.724 | 0.696 |
| 125 whose A2C video is not from HMC-QU-TAU | Single frame | 0.801 | 0.905 | 0.231 | 0.722 | 0.694 |
| 125 whose A2C video is not from HMC-QU-TAU | R(2+1)D-18 | 0.816 | 0.909 | 0.297 | 0.742 | 0.718 |
| 125 whose A2C video is not from HMC-QU-TAU | All patients called MI | 0.815 | 1.000 | 0.000 | 0.688 | 0.688 |

**Model minus unit prior**, difference [95% CI]. Within regions, the unit prior is constant and
its AUROC is 0.5. On SegRWMA only 71 of the 175 region-by-fold cells have both classes.

| Model minus unit prior | HMC-QU | SegRWMA |
|---|---|---|
| Order-free pooling, AUROC | +0.059 [+0.019, +0.098] | −0.009 [−0.062, +0.035] |
| BiGRU, AUROC | +0.057 [+0.015, +0.096] | −0.016 [−0.078, +0.024] |
| Single frame, AUROC | +0.048 [+0.011, +0.083] | −0.064 [−0.145, +0.002] |
| R(2+1)D-18, AUROC | +0.098 [+0.057, +0.137] | +0.004 [−0.067, +0.049] |
| Order-free pooling, AUPRC | +0.071 [+0.032, +0.110] | +0.027 [+0.004, +0.078] |
| BiGRU, AUPRC | +0.068 [+0.025, +0.111] | +0.025 [+0.005, +0.068] |
| Single frame, AUPRC | +0.072 [+0.035, +0.110] | +0.019 [−0.001, +0.067] |
| R(2+1)D-18, AUPRC | +0.120 [+0.080, +0.162] | +0.022 [+0.003, +0.070] |
| Order-free pooling, AUROC within regions | +0.149 [+0.108, +0.189] | −0.026 [−0.097, +0.197] |
| BiGRU, AUROC within regions | +0.143 [+0.101, +0.186] | +0.068 [−0.003, +0.254] |
| Single frame, AUROC within regions | +0.145 [+0.104, +0.184] | −0.041 [−0.086, +0.094] |
| R(2+1)D-18, AUROC within regions | +0.204 [+0.167, +0.238] | −0.051 [−0.097, +0.152] |

**BiGRU minus pooling with the same number of calls** (`supplement/matched_calls.csv`, HMC-QU,
macro-F1). On average, pooling called 48.3% of the units abnormal and the BiGRU 42.1%; 260 of 770
(33.8%) are. In the second row, every replicate of both models calls the 260 units with its highest
P(abnormal) abnormal. This comparison was made last, with all other results known.

| Units called abnormal | Order-free pooling | BiGRU | BiGRU minus pooling |
|---|---|---|---|
| Each model's own number | 0.599 | 0.620 | +0.022 [+0.002, +0.040] |
| 260 | 0.621 | 0.623 | +0.002 [−0.016, +0.019] |

**Training on shuffled frames** (experiment `shuffled_training`, 154 patients). Shuffled test
frames: mean over 5 seeds x 20 permutations. Ordered test frames were new to the models trained
on shuffled frames. The BiGRU, trained on ordered frames, differs in encoder, pretraining data,
capacity and input handling at once.

| R(2+1)D-18 on HMC-QU | Macro-F1 | AUROC |
|---|---|---|
| Trained and tested on ordered frames | 0.650 [0.626, 0.671] | 0.722 [0.693, 0.748] |
| Trained and tested on shuffled frames (20 permutations) | 0.638 [0.614, 0.660] | 0.714 [0.684, 0.741] |
| Trained on shuffled, tested on ordered frames | 0.593 [0.563, 0.619] | 0.698 [0.667, 0.726] |
| Second row minus first row | −0.012 [−0.029, +0.007] | −0.008 [−0.029, +0.014] |
| Second row minus BiGRU | +0.018 [−0.002, +0.038] | +0.033 [+0.009, +0.058] |

**RWMA models without the colored ECG trace.** The models saw no masked images in training, and
the mask (on average 4.7% of the image) also covers a little of the image around the trace. The
29 patients with a color-mapped video are left out of every row, so the numbers should not be
compared with those of all 154 patients. These are the 26 `colorized` patients of
`subgroups.csv` and three more with over 3% colored pixels in the cropped frames that the model
sees. The 125 patients that remain are not the 125 of the
patient-level table above. The last three columns are over 20 permutations and belong together:
without the trace, shuffling changed fewer predictions of R(2+1)D-18, but the median |Δz| did
not fall and the mean loss of macro-F1 was larger.

| RWMA models on HMC-QU, 125 patients | Macro-F1 | AUROC | Changed predictions, shuffled | Median \|Δz\|, shuffled | Macro-F1, shuffled minus ordered |
|---|---|---|---:|---:|---:|
| BiGRU, ECG trace visible | 0.612 [0.581, 0.640] | 0.668 [0.630, 0.705] | 0.37% | 0.008 | 0.0000 |
| BiGRU, ECG trace masked | 0.608 [0.582, 0.632] | 0.660 [0.626, 0.692] | 0.26% | 0.009 | +0.0007 |
| BiGRU, masked minus visible | −0.004 [−0.022, +0.015] | −0.008 [−0.023, +0.007] | – | – | – |
| R(2+1)D-18, ECG trace visible | 0.644 [0.618, 0.667] | 0.713 [0.682, 0.743] | 13.09% | 0.427 | −0.0101 |
| R(2+1)D-18, ECG trace masked | 0.635 [0.608, 0.660] | 0.691 [0.658, 0.722] | 10.80% | 0.429 | −0.0192 |
| R(2+1)D-18, masked minus visible | −0.009 [−0.025, +0.006] | −0.023 [−0.035, −0.011] | – | – | – |

**Positive control with masked image regions.** Masked images were not seen in training. The
colored ECG trace could be masked in 125 of the 154 HMC-QU patients; the other 29 have a
color-mapped video. SegRWMA images are gray.

| Order task, AUROC [95% CI] | HMC-QU, BiGRU | HMC-QU, R(2+1)D-18 | SegRWMA, BiGRU | SegRWMA, R(2+1)D-18 |
|---|---|---|---|---|
| Full image | 0.988 [0.975, 0.997] | 0.988 [0.972, 1.000] | 0.992 [0.985, 0.997] | 0.998 [0.994, 1.000] |
| Lower quarter masked | 0.912 [0.880, 0.940] | 0.990 [0.976, 1.000] | 0.543 [0.528, 0.561] | 0.992 [0.979, 0.999] |
| Only the lower quarter | 0.665 [0.623, 0.706] | 0.899 [0.872, 0.926] | 0.936 [0.910, 0.958] | 0.986 [0.974, 0.994] |
| Full image, 125 patients | 0.996 [0.990, 0.999] | 0.993 [0.980, 1.000] | – | – |
| ECG trace masked, 125 patients | 0.998 [0.996, 1.000] | 0.992 [0.979, 1.000] | – | – |

**100 epochs without early stopping** (seed 0), with 95% CI.

| | HMC-QU | SegRWMA |
|---|---|---|
| Order-free pooling, macro-F1 | 0.608 [0.572, 0.640] | 0.494 [0.490, 0.497] |
| BiGRU, macro-F1 | 0.622 [0.582, 0.659] | 0.495 [0.491, 0.497] |
| BiGRU, macro-F1, one shuffle minus ordered | −0.00081 [−0.00558, +0.00315] | +0.00021 [0.00000, +0.00064] |
| BiGRU, share of probabilities below 0.01 or above 0.99 | 61.2% | 97.2% |

**Change of P(abnormal)** of the BiGRU at the selected checkpoints.

| BiGRU | HMC-QU | SegRWMA |
|---|---:|---:|
| Median \|ΔP\| under one shuffle | 0.00152 | 0.00035 |
| Largest \|ΔP\| | 0.028 | 0.053 |
| Median \|ΔP\| between two replicates | 0.149 | 0.054 |
| Ratio of the two medians | 0.0102 | 0.0065 |
| Rank correlation of selected epoch and mean \|ΔP\| (25 runs) | 0.23 | 0.46 |

For the long training the paper gives the change of z, because most of its probabilities are
close to 0 or 1.

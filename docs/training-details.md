# Data, training and evaluation rules

The paper describes the method; this page gives the exact rules. The code that applies
each rule is named in brackets. The values are in `configs/<dataset>/base.yaml`.

## Patients and labels

| | HMC-QU | SegRWMA (2D mode) |
|---|---|---|
| Views | A4C, A2C | A4C, A2C, A3C |
| Patients | both views present; three pairs of patients with byte-identical A4C videos left out: 154 | 17 videos left out: 188 |
| Labels used | 6 segments per view, MI or non-MI | 18 cells per patient, 1 or empty |
| Empty label cell | does not occur | normal (an assumption; the authors do not say) |

- The left-out patients and videos are listed with their reasons in the two base configs.
  Of the 17 SegRWMA videos, 14 hold the label mask instead of the image and 3 are
  frame-by-frame copies of another patient's video. All of them belong to patients without
  an abnormal label. A preprint that uses SegRWMA also leaves out 14 files that hold masks,
  without naming them ([arXiv:2611.27517](https://arxiv.org/abs/2611.27517)).
- Segments are grouped into seven regions [`src/rwma/ontology/rwma-anatomy-v1.yaml`]: the
  basal and mid segments of each of the six walls, and the apex. A region is abnormal if
  one of its labeled segments is. The inferolateral wall is called `Posterior` and the
  anterolateral wall `Lateral`.
- A region counts only if it can be seen in one of the views of the patient: anterior and
  inferior in A2C, anteroseptal and posterior in A3C, inferoseptal and lateral in A4C, the
  apex in all three. HMC-QU has no A3C, so five regions remain.

## Frames

1. **Gray.** Color videos are converted with 0.299 R + 0.587 G + 0.114 B. SegRWMA images
   are gray; they are flipped to the usual orientation (apex of the sector on top)
   [`data/hmcqu.py`, `data/segrwma.py`].
2. **Crop to the moving region** [`data/preprocess.py`, `crop: motion`]. The standard
   deviation over time (every k-th frame, at least 32 frames if there are as many) is
   thresholded at 6 gray levels, opened with a 5 x 5 and closed with a 15 x 15 square; the
   bounding box of the largest connected region is the crop. If that region is smaller than
   5% of the image, the box of all pixels that exceed 10 in any frame is used instead. One
   box per video.
3. **Pad and resize.** The crop is centered in a black square and resized to 112 x 112
   pixels (area interpolation when shrinking, bilinear when enlarging).
4. **Sampling 16 frames** [`data/dataset.py`, `sample_indices`]. With `n` frames and
   `s = n / 16`, frame `i` is `floor(i * s + o)`, with `o = s / 2` in evaluation and `o`
   uniform in `[0, s)` in training (one shift per video). The frames stay in order, except
   in the experiments that shuffle training clips (`shuffled_training`, `order`,
   `order_epoch`; below). A video with 16 frames or fewer is taken whole and padded with
   black frames at the end; this happens once, in an HMC-QU video with 13 frames.
5. **Intensity** (training only) [`task.py`, `_inputs`]. `x * g + b` on the range 0 to 1,
   clipped, with `g` uniform in 0.9 to 1.1 and `b` uniform in -0.05 to 0.05, the same for
   all frames and views of a patient. There is no other augmentation.
6. **Normalization.** Gray is repeated to three channels and normalized with the mean and
   standard deviation that belong to the pretrained weights.

Neither the cycle boundaries of HMC-QU nor a frame rate is used.

## Models [`models.py`]

| Name in the tables | `model.name` | One view becomes |
|---|---|---|
| `pool` | `rwma_mv_pool` | mean of the 16 ResNet-18 vectors (512) |
| `gru` | `rwma_mv_gru` | mean of the outputs of a bidirectional GRU, 128 units per direction (256) |
| `frame` | `rwma_mv_frame` | ResNet-18 vector of the first sampled frame (512) |
| `r2p1d` | `rwma_mv_r2plus1d` | R(2+1)D-18 vector of the whole clip (512) |

- ResNet-18 starts from the ImageNet weights `IMAGENET1K_V1`, R(2+1)D-18 from
  `KINETICS400_V1`; all layers are trained.
- Every view vector is followed by a flag that says whether the view is present; a missing
  view gives zeros. The head is Linear(256), ReLU, dropout 0.2, Linear(2 logits per region).
- Padding frames are masked in `pool` and `gru`. R(2+1)D-18 cannot mask; the frames of the
  short clip are repeated in order to fill 16 (frame `floor(t * n / 16)`).

## Training [`task.py`, `src/medai/train/`]

- Cross-entropy over the units that can be evaluated. The weight of class `c` is
  `N / (2 * N_c)`, counted in the training part of the fold.
- AdamW, learning rate 3e-4, weight decay 1e-4, no schedule, batches of 4 patients, mixed
  precision.
- At most 100 epochs. Training stops after 10 epochs without a lower weighted validation
  loss; the weights with the lowest loss are kept (`best.pt`).
- Nothing was tuned: every model uses these values.
- Experiments `epoch`, `order_epoch` and `long`: 100 epochs, no early stopping.

**Training on shuffled frames** (experiment `shuffled_training`: R(2+1)D-18 on HMC-QU;
`task_params.train_frame_order: shuffled`) [`data/dataset.py`, `task.py`]. Everything else is as
in the experiment `video`.

- **Training clips.** Each time a patient is drawn, the frames of every view get a new random
  permutation, each view its own. The identity is not left out. The permutation comes after the
  sampling of the frames, from the random generator of that example, so initial weights,
  batches, sampled frames and intensity changes are those of training on ordered frames.
- **Validation clips** have one fixed permutation, that of shuffle seed 0 (below). Early
  stopping and the choice of the checkpoint therefore also happen on shuffled frames.
- **Test clips** do not depend on the option. The paper reports the 20 permutations of
  `shuffled20`; the plain evaluation (`eval/`) is on ordered frames.
- **Short clip.** The 13 frames of the short video are shuffled among themselves and the padding
  stays at the end; R(2+1)D-18 then repeats the shuffled frames to fill 16, as described above.

## Splits [`src/medai/splits/`]

Five folds at patient level, stratified by whether the patient has an abnormal region. In
every training part, 20% of each stratum is the validation part. The seed (0 to 4) sets the
split, the initial weights of the new layers and the sampling. A seed is one replicate; its
five test folds together cover every patient once.

## Frame-order controls [`task.py`, `order_control.py`]

- **Reversal and shuffling** move the frames that are not padding, in each view separately.
- **Permutations** come from a generator seeded with the SHA-256 of (shuffle seed, run seed,
  patient, study, view). They do not depend on the batch or on the machine. Shuffle seeds 0
  to 19 give the 20 permutations; "one shuffle" is shuffle seed 0.
- **Order task.** Every patient gives one ordered and one shuffled sample. The permutation
  is never the identity. It is drawn anew in every training epoch and is fixed in evaluation.
- **Masked regions** [`scripts/mask_regions.py`, `scripts/mask_trace.py`]. Masked pixels are
  black in all frames of a clip. The lower quarter is that of the crop. The ECG trace is every
  pixel whose color channels differ by more than 16 (of 255) in one of the 16 frames, and a
  margin of one pixel after resizing; a gray trace is not found this way. In a color-mapped
  video the rule cannot separate the trace from the image, so the 29 patients with such a video
  leave the comparison.
- **Size of a change.** `z = log P(abnormal) - log P(normal)`, computed from the logits, so
  that saturated probabilities do not hide a change.

## Statistics [`stats.py`, `analysis.py`, `sensitivity.py`]

- Point estimates are means over the five replicates. The 95% CI is the percentile interval
  of 2000 patient-cluster bootstrap draws; a draw takes the same patients in all replicates
  and in both models of a difference.
- The two-sided `p` is twice the smaller share of draws on one side of zero. The three
  secondary comparisons are adjusted with Holm's method.
- **Unit prior.** Abnormality rate of the region in the training part of the fold; above 0.5
  the region is called abnormal.
- **Training on shuffled frames** [`scripts/shuffled_training.py`]. The result on shuffled test
  frames is the mean over 5 seeds x 20 permutations. A draw takes the same patients in all of
  them and in the model compared with. The script first checks that the two trainings had the
  same split, data, environment and settings, apart from the frame order.
- **Within-region AUROC** [`scripts/supplement.py`]. AUROC in one region and one test fold,
  averaged over the folds of a region, then over the regions. Cells with one class are left
  out.
- **Matched calls** (HMC-QU) [`scripts/supplement.py`]. In every replicate, the 260 evaluable
  regions with the highest `P(abnormal)` are called abnormal, as many as are abnormal; ties go
  to the first in the order of patient, study and region. The calls are made once, on the whole
  table, and not again in a bootstrap draw.
- **Thresholds on validation** (SegRWMA) [`threshold.py`]. Among 0.01, 0.02, ..., 0.99, the
  threshold with the highest pooled macro-F1 on the validation part; ties go to the value
  closest to 0.5, then to the smaller one. A region is abnormal if `P(abnormal)` is above
  the threshold.
- **Patient level** (HMC-QU). A patient is positive if one region is.

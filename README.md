# Does the model use frame order?

Code, configurations and result tables for the paper

> Kenan Kocadurdu, Orhan Er: *Does the Model Use Frame Order? A Control Suite for
> Echocardiographic Regional Wall Motion Classification, Applied to Two Video Architectures.*

Many video models for regional wall motion abnormality (RWMA) in echocardiography have a
temporal module. A good metric does not show that the trained model uses the order of the
frames. This repository has six controls for that question and applies them to two public
datasets, HMC-QU and SegRWMA, and to two architectures: a ResNet-18 with a bidirectional GRU
(BiGRU), and R(2+1)D-18.

| Control | Question | In this code |
|---|---|---|
| C1 Video-free reference | What do the label base rates achieve without any video? | `unit_prior` in the tables |
| C2 Single frame | What does one frame per view achieve? | model `frame` |
| C3 Order-free counterpart | What do the same 16 frames achieve without their order? | model `pool`; experiment `shuffled_training`, which trains R(2+1)D-18 on shuffled frames |
| C4 Test-time reversal and shuffling | Do the predictions of a trained model depend on frame order? | evaluations `reversed` and `shuffled20` |
| C5 Positive control | Can the same pipeline learn frame order from these clips? | experiment `order`; `scripts/mask_regions.py` and `mask_trace.py` mask parts of the image |
| C6 Epoch curves | When in training do these responses change? | experiments `epoch` and `order_epoch` |

C1 to C6 are the names in Table 1 of the paper.

This is research code. It is not a medical device and must not be used for diagnosis.

## Install

Python 3.12 on Linux. The experiments need an NVIDIA GPU; they used up to 3.5 GB of its memory.

```bash
git clone https://github.com/kenankocadurdu/rwma-frame-order.git
cd rwma-frame-order
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt
pip install --no-deps -e .
```

`requirements-lock.txt` has the exact versions behind the reported results. The training
framework and the metrics package that we wrote for our projects are copied into `src/medai`
and `src/medai_metrics`, reduced to what is used here, so this code does not depend on any
other repository of ours.

Try the whole chain without any data (generated videos, CPU, about three minutes):

```bash
python scripts/reproduce.py all synthetic
python scripts/shuffled_training.py synthetic
pytest
```

## Data

The datasets are not part of this repository. They have their own terms of use.

| Dataset | Source | Folder |
|---|---|---|
| HMC-QU (322 videos, version 6) | [Kaggle](https://www.kaggle.com/datasets/aysendegerli/hmcqu-dataset) | `data/HMC-QU`, with `A4C.xlsx`, `A2C.xlsx`, `HMC-QU/`, `HMC-QU-TAU/` and `LV Ground-truth Segmentation Masks/` in it |
| SegRWMA (2D mode) | [repository of the authors](https://github.com/XiaoweiXu/Segment-level-Assessment-of-Regional-Wall-Motion-Abnormality-from-Echocardiography-Images), which links to Kaggle | `data/SegRWMA/extracted_2d` |

The paper of the authors (Liu et al., ISBI 2024) says "our dataset"; the name SegRWMA is the one
that CardioBench (arXiv:2510.00520) uses.

SegRWMA comes as a zip archive in 50 parts. This extracts the 2D videos and the label table
(9 GB) without joining the parts:

```bash
python scripts/extract_segrwma_2d.py --src DOWNLOAD_FOLDER --dst data/SegRWMA/extracted_2d
```

For another place, add `--data-root FOLDER` to the training command below.

## Reproduce

```bash
python scripts/reproduce.py plan hmcqu        # lists the experiments and what is finished
python scripts/reproduce.py all hmcqu main    # train, evaluate and analyze one experiment
python scripts/reproduce.py all hmcqu         # every experiment
python scripts/supplement.py hmcqu            # further numbers of the paper
python scripts/mask_regions.py hmcqu          # positive control with masked image regions
python scripts/shuffled_training.py hmcqu     # training on shuffled against ordered frames
python scripts/mask_trace.py hmcqu            # RWMA models without the colored ECG trace
```

The same commands work with `segrwma`, except the last two: training on shuffled frames was
only done on HMC-QU, and only its videos have a colored ECG trace. A stopped command can be
started again; it skips what is finished. Everything is written to `runs/`: a `summary.md` and
CSV tables for every analysis of `reproduce.py`, CSV tables from the other scripts.

| Experiment | Trains | Runs | HMC-QU | SegRWMA |
|---|---|---:|---:|---:|
| `main` | pooling, BiGRU and single frame; 5 seeds x 5 folds | 75 | 0.3 h | 0.4 h |
| `video` | pooling, BiGRU and R(2+1)D-18; 5 seeds x 5 folds | 75 | 2.1 h | 5.2 h |
| `shuffled_training` | R(2+1)D-18 on shuffled frames; 5 seeds x 5 folds | 25 | 2.0 h | – |
| `order` | positive control: ordered or shuffled? BiGRU and R(2+1)D-18 | 10 | 2.2 h | 4.8 h |
| `epoch` | BiGRU for 100 epochs, scored at 15 epochs | 5 | 0.2 h | 0.3 h |
| `order_epoch` | positive control of the BiGRU for 100 epochs, scored at 15 epochs | 5 | 0.4 h | 0.7 h |
| `long` | pooling and BiGRU for 100 epochs without early stopping | 10 | 0.4 h | 0.7 h |

The hours are training time on one laptop GPU (NVIDIA RTX 3080, 8 GB). Evaluations and
analyses come on top.

- Training stops if there is uncommitted code, so that a run can be traced to a commit.
  `--allow-dirty` switches this off.
- The first training run hashes all data files into `runs/<dataset>/MANIFEST.sha256`. For our
  copy of HMC-QU (433 files), `sha256sum` of that file gives
  `659789c5f368173df9c8529787264c2707ea96cb0b0dc987bfb38c5c9b496f35`.
- On our machine, a repeated training gave the same predictions byte by byte (50 of 50 runs per
  dataset). Other hardware or versions can give small differences.
- The code was cleaned up after the experiments. Run on the stored predictions of the paper,
  the analyses in this repository give the reported tables exactly. Eighteen of the runs,
  covering each model on each dataset and the training on shuffled frames, were also trained
  again from the raw data with this code; they gave the stored predictions byte by byte. The
  predictions on masked images were not repeated.

## Results

Means of five replicates with 95% confidence intervals. All analyses are exploratory. The two
datasets are analyzed separately and should not be compared with each other.

| | HMC-QU macro-F1 | HMC-QU AUROC | SegRWMA macro-F1 | SegRWMA AUROC |
|---|---|---|---|---|
| Order-free pooling | 0.599 [0.570, 0.625] | 0.683 [0.652, 0.712] | 0.523 [0.498, 0.550] | 0.702 [0.553, 0.855] |
| BiGRU | 0.620 [0.593, 0.646] | 0.681 [0.647, 0.712] | 0.516 [0.493, 0.537] | 0.695 [0.577, 0.834] |
| Single frame | 0.602 [0.578, 0.623] | 0.672 [0.643, 0.700] | 0.514 [0.493, 0.534] | 0.647 [0.513, 0.831] |
| R(2+1)D-18 | 0.650 [0.626, 0.671] | 0.722 [0.693, 0.748] | 0.514 [0.487, 0.540] | 0.714 [0.607, 0.846] |
| R(2+1)D-18, trained and tested on shuffled frames | 0.638 [0.614, 0.660] | 0.714 [0.684, 0.741] | – | – |
| Unit prior (no video) | 0.610 [0.585, 0.636] | 0.624 [0.588, 0.663] | 0.496 [0.492, 0.498] | 0.711 [0.569, 0.858] |

| | HMC-QU, BiGRU | HMC-QU, R(2+1)D-18 | SegRWMA, BiGRU | SegRWMA, R(2+1)D-18 |
|---|---|---|---|---|
| Changed predictions, reversed | 0.39% | 6.18% | 0.05% | 0.45% |
| Changed predictions, shuffled | 0.41% | 13.20% | 0.06% | 1.40% |
| Macro-F1, reversed minus ordered [95% CI] | −0.0001 [−0.0024, +0.0022] | −0.0171 [−0.0265, −0.0076] | −0.0002 [−0.0006, +0.0002] | −0.0006 [−0.0031, +0.0013] |
| Macro-F1, shuffled minus ordered: mean (min, max) of 20 permutations | +0.0006 (−0.0005, +0.0015) | −0.0089 (−0.0135, −0.0048) | −0.0001 (−0.0009, +0.0003) | −0.0016 (−0.0048, +0.0008) |
| Median \|Δz\|, shuffled | 0.008 | 0.428 | 0.010 | 0.209 |
| Median \|z\| difference between two replicates | 0.778 | 1.035 | 1.332 | 2.410 |

Δz is the change of log P(abnormal) − log P(normal) of a region; shuffled values are over 20
permutations.

- **HMC-QU** (154 patients, 100 with myocardial infarction). BiGRU minus pooling was +0.022 in
  macro-F1 (0.002 to 0.040), but shuffling the test frames changed 0.4% of the BiGRU's
  predictions. The difference therefore cannot be attributed to frame order. Shuffling changed
  13.2% of the predictions of R(2+1)D-18, yet its macro-F1 is also reached without frame order:
  training and testing it on shuffled frames changed macro-F1 by −0.012 (−0.029 to 0.007). That
  is less than 0.03, the smallest difference that we regard as relevant on this dataset, but
  only narrowly: with 39 of 200 other bootstrap seeds, the lower limit was below −0.03. The
  five replicates gave changes between −0.033 and +0.023. At patient level, the F1 of the four
  models (0.780 to 0.804) lay around that of calling every patient positive (0.787).
- **SegRWMA** (188 patients, 14 with RWMA). No model was shown to discriminate beyond the base
  rates of the regions.
- **Positive control.** Trained to separate ordered from shuffled clips, the BiGRU reached an
  AUROC of 0.988 on HMC-QU and 0.992 on SegRWMA, R(2+1)D-18 0.988 and 0.998. With the lower
  quarter of the image masked, the BiGRU fell to 0.912 and 0.543. On SegRWMA its control thus
  shows a readable order cue, not that order is read from the heart.
- **Colored ECG trace** (HMC-QU, the 125 patients whose trace could be masked). Masking the
  trace changed macro-F1 by −0.004 (−0.022 to 0.015) for the BiGRU and by −0.009 (−0.025 to
  0.006) for R(2+1)D-18, and AUROC by −0.008 (−0.023 to 0.007) and −0.023 (−0.035 to −0.011).
  The models saw no masked images in training, and the mask also covers a little of the image
  around the trace.

More: [results/README.md](results/README.md) has every table, the numbers that did not fit into
the paper, and notes on what they do not show. [docs/training-details.md](docs/training-details.md)
gives the exact data, training and evaluation rules.
[docs/hmcqu-publications.md](docs/hmcqu-publications.md) lists published patient-level results
on HMC-QU.

## Use the controls on another dataset or model

1. **Dataset.** Write an adapter that lists the patients with their videos and region labels;
   `src/rwma/data/synthetic.py` is the shortest example. Import it in `src/rwma/plugin.py`.
2. **Model.** Register a model in `src/rwma/models.py`. It gets the clips of all views and
   returns two logits per region.
3. **Configuration.** Copy `configs/synthetic` and add the name of the new folder to `DATASETS`
   in `scripts/reproduce.py`. `experiments.yaml` lists the runs, the controls and the analyses.

The controls themselves need no change. Reversal and shuffling are options of the evaluation
(`frame_order: reversed` or `shuffled`), `task_params.order_control: true` turns a run into the
positive control, and `task_params.train_frame_order: shuffled` trains on shuffled frames. To
compare that training with the ordinary one, add the dataset to `ORDERED` in
`scripts/shuffled_training.py`.

## Contents

```text
configs/    per dataset: base.yaml (one full run), experiments.yaml, analysis/
scripts/    reproduce, analyze, supplement, shuffled_training, mask_regions, mask_trace,
            plot_epoch_curves, extract_segrwma_2d
src/        rwma (data, models, controls, statistics); medai, medai_metrics (reduced copies)
results/    result tables as CSV
docs/       exact rules; published results on HMC-QU
tests/      tests on generated data
```

## License and citation

The code is under the [MIT License](LICENSE). The pretrained weights come from torchvision and
are downloaded at the first run.

If you use the code or the control suite, please cite the paper (publication details will
follow):

```bibtex
@misc{kocadurdu2027frameorder,
  author = {Kocadurdu, Kenan and Er, Orhan},
  title  = {Does the Model Use Frame Order? A Control Suite for Echocardiographic Regional
            Wall Motion Classification, Applied to Two Video Architectures},
  year   = {2027},
  url    = {https://github.com/kenankocadurdu/rwma-frame-order}
}
```

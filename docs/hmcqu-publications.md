# Published patient-level results on HMC-QU

The paper counts nine publications that report two-view, patient-level detection of myocardial
infarction (MI) on HMC-QU. This page lists them with the rows that we extracted. They are
context, not a ranking: cohort, splits, inputs and decision rules differ from ours and from each
other.

**What is listed.** Results that use both views (A4C and A2C), where every test sample is one
patient, on the complete two-view cohort of the publication (130 or 160 patients). The list comes
from a targeted search (December 2026), not from a systematic review; an addition or a correction
is welcome as an issue.

**Which rows.** From [1], [2], [4] and [6] the configurations that the authors highlight and the
best comparison method, which include the rows with the highest accuracy and F1; from [3], [5],
[7], [8] and [9] all rows of the kind described above. Rows of [1] and [6] that take non-MI as the
target class are left out. Numbers were published as percentages or
fractions and are given here as fractions with three decimals.

## MI is the positive class

| Publication | Patients (MI) | Configuration | Sensitivity | Specificity | Precision | F1 | Accuracy |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Degerli 2022 [1] | 130 (88) | linear MS-SVDD, ds4 | 0.852 | 0.429 | 0.758 | 0.802 | 0.715 |
| Degerli 2022 [1] | 130 (88) | nonlinear MS-SVDD, ds1 | 0.705 | 0.619 | 0.795 | 0.747 | 0.677 |
| Degerli 2022 [1] | 130 (88) | comparison: linear SVDD | 0.864 | 0.333 | 0.731 | 0.792 | 0.692 |
| Adalioglu 2023 [2] | 160 (103) | SAF-Net | 0.776 | 0.790 | 0.883 | 0.816 | 0.781 |
| Adalioglu 2023 [2] | 160 (103) | comparison: random forest | 0.884 | 0.523 | 0.784 | 0.821 | 0.756 |
| Adalioglu 2023 [2] | 160 (103) | comparison: k-NN | 0.825 | 0.603 | 0.792 | 0.805 | 0.744 |
| Li 2023 [3] | 130 | SVM | 0.901 | – | 0.865 | 0.872 | 0.831 |
| Li 2023 [3] | 130 | random forest | 0.858 | – | 0.844 | 0.846 | 0.792 |
| Degerli 2024 [4] | 130 (88) | Multi-view\*, SVM | 0.909 | 0.429 | 0.769 | 0.833 | 0.754 |
| Degerli 2024 [4] | 130 (88) | Multi-view, random forest | 0.864 | 0.714 | 0.864 | 0.864 | 0.815 |
| Degerli 2024 [4] | 130 (88) | Multi-view, k-NN | 0.898 | 0.643 | 0.840 | 0.868 | 0.815 |
| Yang 2024 [5] | 130 (88) | random forest, global | 0.841 | 0.786 | 0.891 | 0.865 | 0.823 |
| Yang 2024 [5] | 130 (88) | SVM, global | 0.784 | 0.833 | 0.908 | 0.841 | 0.800 |
| Yang 2024 [5] | 130 (88) | random forest, local | 0.773 | 0.714 | 0.850 | 0.810 | 0.754 |
| Yang 2024 [5] | 130 (88) | SVM, local | 0.761 | 0.786 | 0.881 | 0.817 | 0.769 |
| Zahid 2024 [6] | 130 (88) | nonlinear MS-SVDD-CK, ds1 | 0.705 | 0.667 | 0.816 | 0.756 | 0.692 |
| Zahid 2024 [6] | 130 (88) | linear MS-SVDD, ds4 | 0.852 | 0.476 | 0.773 | 0.811 | 0.731 |
| Urturi 2026 [7] | 160 (103) | R3D-18, 6 frames | 0.805 | 0.668 | 0.821 | 0.803 | 0.756 |
| Urturi 2026 [7] | 160 (103) | R3D-18, 8 frames | 0.874 | 0.647 | 0.826 | 0.844 | 0.795 |
| Urturi 2026 [7] | 160 (103) | R3D-18, 10 frames | 0.854 | 0.630 | 0.823 | 0.823 | 0.775 |
| Urturi 2026 [7] | 160 (103) | R3D-18, 16 frames (proposed) | 0.861 | 0.723 | 0.855 | 0.851 | 0.812 |
| Urturi 2026 [7] | 160 (103) | R3D-18, 20 frames | 0.874 | 0.667 | 0.828 | 0.847 | 0.800 |
| all patients called MI | 130 (88) | reference | 1.000 | 0 | 0.677 | 0.807 | 0.677 |
| all patients called MI | 160 (103) | reference | 1.000 | 0 | 0.644 | 0.783 | 0.644 |

The last two rows are not from a publication: they call every patient MI, in the two cohorts.

## Averages over the two classes

In these two publications sensitivity, precision and F1 are averages over MI and non-MI, so
they cannot be compared with the columns of the first table. [9] says so; for [8] we infer it
from the numbers. Accuracy means the same in both tables.

| Publication | Patients (MI) | Method | Sensitivity | Specificity | Precision | F1 | Accuracy |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Wang 2026 [8] | 130 (88) | proposed: D2GCDW | 0.824 | 0.705 | – | 0.840 | 0.866 |
| Wang 2026 [8] | 130 (88) | comparison: CPM-Nets | 0.631 | 0.667 | – | 0.640 | 0.631 |
| Wang 2026 [8] | 130 (88) | comparison: DCP | 0.500 | 0.500 | – | 0.404 | 0.677 |
| Wang 2026 [8] | 130 (88) | comparison: LHGN | 0.777 | 0.716 | – | 0.777 | 0.777 |
| Wang 2026 [8] | 130 (88) | comparison: DIMvLN | 0.736 | 0.667 | – | 0.730 | 0.762 |
| Wang 2027 [9] | 130 | proposed: SEDF | 0.824 | 0.717 | 0.860 | 0.836 | 0.862 |
| Wang 2027 [9] | 130 | comparison: D2GCDW | 0.767 | 0.648 | 0.796 | 0.777 | 0.808 |
| Wang 2027 [9] | 130 | comparison: CPM-Nets | 0.623 | 0.644 | 0.608 | 0.598 | 0.615 |
| Wang 2027 [9] | 130 | comparison: DCP | 0.419 | 0.661 | 0.337 | 0.347 | 0.577 |
| Wang 2027 [9] | 130 | comparison: LHGN | 0.415 | 0.722 | 0.429 | 0.417 | 0.607 |
| Wang 2027 [9] | 130 | comparison: DIMvLN | 0.683 | 0.492 | 0.660 | 0.666 | 0.682 |
| all patients called MI | 130 (88) | reference | 0.500 | 0 | 0.339 | 0.404 | 0.677 |

[8] and [9] also give results of a single split with 26 test patients: accuracy 0.923 and 0.962.
They are not in the table because it holds complete cohorts only.

## Differences in protocol

- **Cohort.** The publications use 130 or 160 patients and do not list them, so the cohorts cannot
  be rebuilt. We use 154: the 160 patients with both views without three pairs whose A4C videos
  are identical under two patients.
- **Splits.** One split into 5 or 10 folds, without repeats or confidence intervals. We repeat
  5-fold cross-validation with five seeds.
- **Tuning.** [1], [4] and [6] search hyperparameters by cross-validation inside the training part,
  [2] does so for its comparison classifiers; [7] selects the epoch on a validation part. We tune
  nothing.
- **Decision.** One decision from the features of both views ([2], "Multi-view\*" in [4], [7], [8],
  [9]), MI if one view says so ("Multi-view" in [4]), or the rules ds1 to ds4 of MS-SVDD ([1], [6]).
  The ds4 rows come from models trained on both views, but at test time ds4 takes the decision of
  the second view (A2C) alone; the highest F1 in [1] with both views at test time is 0.792.
  Our models predict regions; a patient is positive if one region is.
- **Input.** One cardiac cycle ([1], [4], [6]), three frames of a cycle ([2]), 6 to 20 frames of a
  cycle ([7]), the contour in single frames ([3]), segmentation and motion estimates ([5]) or one
  feature vector per view ([8], [9]). We take 16 frames from the whole video.

## Publications

1. Degerli A, Sohrab F, Kiranyaz S, Gabbouj M. Early myocardial infarction detection with one-class
   classification over multi-view echocardiography. Computing in Cardiology 49, 2022.
   [doi:10.22489/CinC.2022.242](https://doi.org/10.22489/CinC.2022.242)
2. Adalioglu I, Ahishali M, Degerli A, Kiranyaz S, Gabbouj M. SAF-Net: self-attention fusion network
   for myocardial infarction detection using multi-view echocardiography. Computing in Cardiology 50,
   2023. [doi:10.22489/CinC.2023.240](https://doi.org/10.22489/CinC.2023.240)
3. Li Y, Lu W, Monkam P, Zhu Z, Wu W, Liu M. LVSnake: accurate and robust left ventricle contour
   localization for myocardial infarction detection. Biomedical Signal Processing and Control 85,
   105076, 2023. [doi:10.1016/j.bspc.2023.105076](https://doi.org/10.1016/j.bspc.2023.105076)
4. Degerli A, Kiranyaz S, Hamid T, Mazhar R, Gabbouj M. Early myocardial infarction detection over
   multi-view echocardiography. Biomedical Signal Processing and Control 87, 105448, 2024.
   [doi:10.1016/j.bspc.2023.105448](https://doi.org/10.1016/j.bspc.2023.105448)
5. Yang Y et al. Echocardiography analysis with deep learning using priors: multi-centric evaluation
   of generalisation. Machine Learning for Biomedical Imaging 2, 2293–2325, 2024.
   [doi:10.59275/j.melba.2024-58fd](https://doi.org/10.59275/j.melba.2024-58fd)
6. Zahid MU, Degerli A, Sohrab F, Kiranyaz S, Hamid T, Mazhar R, Gabbouj M. Refining myocardial
   infarction detection: a novel multi-modal composite kernel strategy in one-class classification.
   IEEE International Conference on Image Processing (ICIP), 2024.
   [doi:10.1109/ICIP51287.2024.10647550](https://doi.org/10.1109/ICIP51287.2024.10647550)
7. Urturi DL, Sottile GS, Contardi G, Perez ER, Angelina E, Pisarello MI, Pulido M. Myocardial
   infarction detection from dual-view echocardiographic clips by intermediate fusion of deep
   convolutional embeddings. ARGENCON, 2026; read as
   [arXiv:2612.19293](https://arxiv.org/abs/2612.19293).
8. Wang Y, Xie Y, Xie Y, Chen L, Jiang B. Myocardial infarction detection with incomplete multi-view
   data via dual-branch gating completion and Dirichlet weighting. IEEE Journal of Biomedical and
   Health Informatics 30(7), 6319–6330, 2026.
   [doi:10.1109/JBHI.2025.3649056](https://doi.org/10.1109/JBHI.2025.3649056)
9. Wang Y, Niu Y, Xie Y, Li Z, Gan J. Structural entropy driven dynamic fusion for incomplete
   multi-view myocardial disease detection. Information Fusion 137, 104639, 2027.
   [doi:10.1016/j.inffus.2026.104639](https://doi.org/10.1016/j.inffus.2026.104639)

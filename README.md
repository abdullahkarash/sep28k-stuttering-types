# Which Stutters Can Machines Hear?

**Detecting stuttering types from podcast speech (SEP-28k) with interpretable acoustic features**

Abdullah Karash · MSc Software Engineering, Ankara Yıldırım Beyazıt University
SENG513 Advanced Data Science · Fall 2026

![Spectrogram of a real prolongation clip](figures/examples/example_Prolongation.png)

## Research question

Which stuttering types (block, prolongation, sound repetition, word repetition, interjection) can be detected from acoustic features, and why are some harder than others?

1. Do human annotators agree on each type?
2. Does each type differ acoustically from fluent speech?
3. How well can a classifier detect each type on unseen speakers, and which features does it use?

## Key findings

Final model per type: model, setting and number of features chosen on the dev set, scored once on unseen test speakers.

| Type | Test ROC-AUC | Test F1 | Chance F1 | Final model |
|---|---|---|---|---|
| Prolongation | 0.74 | 0.30 | 0.16 | SVM |
| Sound repetition | 0.66 | 0.23 | 0.14 | Random forest |
| Interjection | 0.63 | 0.37 | 0.38 | SVM |
| Block | 0.62 | 0.25 | 0.20 | SVM |
| Word repetition | 0.62 | 0.27 | 0.24 | SVM |

- **Prolongations are the easiest type.** A held sound gives a high repetition score (effect size r = 0.48 against fluent speech), and SHAP shows this is the model's main cue.
- **Blocks are hard for humans and machines.** All three annotators agreed on only 4% of block clips; blocks are mostly silence, and silence also occurs in fluent speech.
- **Word repetitions are clear to humans but almost invisible to acoustics.** All three annotators agreed on 35% of them, but no simple feature reaches |r| = 0.12. Detecting them needs word-level information.

| Annotator agreement | Effect sizes vs fluent speech |
|---|---|
| ![](figures/final/fig2_agreement.png) | ![](figures/final/fig3_effect_sizes.png) |
| **ROC-AUC on unseen speakers (final model)** | **SHAP importance** |
| ![](figures/final/fig5_auc.png) | ![](figures/final/fig6_shap.png) |

## Data

| Source | What it gives |
|---|---|
| [SEP-28k](https://github.com/apple/ml-stuttering-events-dataset) (Apple, CC BY-NC 4.0) | 28,177 labeled 3-second clips from 385 podcast episodes; 3 annotators per clip; episode audio links |
| [SEP-28k-Extended](https://github.com/th-nuernberg/ml-stuttering-events-dataset-extended) | Speaker labels and a speaker-exclusive train/dev/test split |
| Podcast hosts | The episode audio, downloaded from the original links |

Only the labels and links are public, so the audio was rebuilt:

```
28,177 labeled clips → 385 episode links checked → 257 episodes still online
→ 20,857 clips cut (16 kHz mono) → 19,481 usable clips after the quality filter
```

Three of the eight podcasts are no longer available. No audio and no label files are stored in this repository; the podcast audio belongs to its owners.

## Method

1. **Labels:** a type counts when at least 2 of 3 annotators chose it. Clips marked by 2+ annotators as poor audio, music, no speech or difficult to understand are removed.
2. **Features (38 per clip, librosa):** MFCC mean/std (26), RMS energy, zero-crossing rate, spectral centroid, silence share, pause count and longest pause (pauses ≥ 0.15 s), YIN pitch statistics, and a repetition score (MFCC self-similarity at lags of 0.1–0.6 s).
3. **Statistics:** two-sided Mann-Whitney U test of each type against 7,960 fluent-only clips, with rank-biserial effect size r.
4. **Models:** logistic regression, RBF SVM, random forest and histogram gradient boosting, all with balanced class weights. Speaker-exclusive split (train 11,666 / dev 3,848 / test 3,967 clips).
5. **Tuning and selection (step 07):** grid search (30 settings per type) fit on train and scored by dev ROC-AUC; the best model per type is the final model; its threshold is tuned on dev; the test set is used once.
6. **Feature selection (step 07):** features ranked by mutual information on train only; top k (5–38) compared on dev. All 38 features were best for five of six targets; for prolongation, the top 20 features were best and are used in the final model.
7. **Explanation:** SHAP TreeExplainer (gradient boosting) on 2,000 test clips.

## How to reproduce

```bash
pip install -r requirements.txt
```

1. Download `SEP-28k_labels.csv` and `SEP-28k_episodes.csv` from the [SEP-28k repository](https://github.com/apple/ml-stuttering-events-dataset), and `SEP-28k-Extended_clips.csv` and `SEP-28k-Extended_episodes.csv` from [SEP-28k-Extended](https://github.com/th-nuernberg/ml-stuttering-events-dataset-extended). Put all four in `data/`.
2. Run the steps in order:

| Step | File | Output |
|---|---|---|
| 0 | `00_check_links.py` | `data/sep28k_link_status.csv` |
| 1 | `01_download_and_cut.py --out <clips folder>` | 3-second WAV clips (~2.6 GB) |
| 2 | `02_labels_exploration.ipynb` | `data/master_labels.csv`, exploration figures |
| 3 | `03_extract_features.py --clips <clips folder>` | `data/features.csv` |
| 4 | `04_stats_models_shap.ipynb` | `data/results_*.csv`, analysis figures |
| 5 | `07_tuning_feature_selection.py` | `data/results_tuning.csv`, `results_final.csv`, `results_feature_selection.csv` |

Note: the funnel in notebook 02 uses the link-check estimate made before downloading (20,295 clips); the final download gave 20,857 clips. The exploration charts 02 (class balance) and 05 (co-occurrence) were made at the same stage, so their counts differ slightly from the final ones (for example, interjection 4,540 instead of 4,608). The final counts are in the paper.

## Repository contents

```
00–07 scripts and notebooks   the full pipeline
data/results_*.csv            model scores, tuning, feature selection, statistical tests, SHAP importance
figures/                      exploration figures, final figures, example spectrograms
```

## Limitations

- In the usable data, the training split contains only three speakers (the test split has 142), which limits generalisation.
- About a quarter of the original clips could not be downloaded, so results are not directly comparable with studies on the full dataset.
- Labels come from trained annotators, not clinicians, and agreement is low for blocks and prolongations.

## References

- C. Lea et al., "SEP-28k: A dataset for stuttering event detection from podcasts with people who stutter," ICASSP 2021.
- S. P. Bayerl et al., "The influence of dataset partitioning on dysfluency detection systems," TSD 2022.
- B. McFee et al., "librosa: Audio and music signal analysis in Python," SciPy 2015.
- S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," NIPS 2017.

## License

Code: MIT (see `LICENSE`). The SEP-28k labels are CC BY-NC 4.0 and are not included here. The podcast audio is owned by its creators and is not included.

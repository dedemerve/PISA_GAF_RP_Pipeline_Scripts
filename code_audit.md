# Python code audit — 18 December 2026

## Scope and evidence

I inspected and parsed all 34 Python files in this directory and its audit/delivery subdirectories. Runs used copies under `/private/tmp/pisa_review_83d4sa6n/`; source SAV files and archived research outputs were read but not overwritten. “Full” means the script's original sample size, folds, epochs, and resamples were used. “Smoke” means a temporary copy used fewer folds/epochs/students and its metrics must not be compared with the manuscript. “Resume” means completed checkpoints were supplied, so the script's final aggregation ran without fitting models. Successful execution alone does not establish scientific validity.

| Script | Execution | Specific check or limit |
| --- | --- | --- |
| `pipeline.py` | Full | Rebuilt the 591,885-row TT matrix, GMM labels, IDs, and pilot sample; all output arrays matched archives both before and after the missing-code safety fix. |
| `pipeline2.py` | Full | Pilot padded GAF/RP images matched archived arrays. |
| `pipeline3_nopad.py` | Full | Pilot unpadded GAF/RP images matched archived arrays. |
| `pipeline4_ntratio.py` | Full | Item thresholds and original labels matched archived arrays. |
| `pipeline5_supervised.py` | Full | Pilot logistic CV completed. |
| `pipeline6_cnn.py` | Smoke | Two folds and one epoch; CNN training path completed. Historical metrics not reproduced. |
| `pipeline7_bootstrap.py` | Smoke | Two folds, one epoch, 100 resamples; training and bootstrap paths completed. Historical metrics not reproduced. |
| `pipeline8_trend.py` | Full | Found 66 candidate trend TT columns. Used system Python because `venv_rep` lacks `openpyxl`. |
| `pipelineA_bigsample.py` | Full | 8,000-student indices, labels, and four image arrays matched archived arrays exactly. |
| `pipelineB_big_supervised.py` | Full | Clustering and image logistic CV completed; JSON matched archive exactly. |
| `pipelineC_big_cnn.py` | Smoke | 200 students, two folds, one epoch; all three architectures completed. |
| `pipelineD_big_bootstrap.py` | Full | Paired bootstrap completed using archived selected-CNN predictions. |
| `pipelineE_oof_AB.py` | Smoke | 200 students, two folds, one epoch; A/B OOF paths completed. |
| `pipelineF_bonferroni.py` | Full | Three archived CNN comparisons completed. New guard also rejected a simulated non-C best model. |
| `pipelineG_foldwise.py` | Smoke | 200 students, two folds, one epoch; fold image generation, image logistic models, and CNNs completed. |
| `pipelineH_foldwise_bonferroni.py` | Full | Three historical foldwise OOF comparisons completed. |
| `pipelineI_richer_baseline_and_threshold_sensitivity.py` | Full | Seven-feature and frozen-score analyses completed on copies after the safety fix; four output arrays matched archives exactly. Numeric results were unchanged; the capped-rule JSON wording was corrected. |
| `pipelineJ_baseline5feat_and_bootstrap_vs_cnnB.py` | Full | Five-feature OOF and paired bootstrap completed on copies. |
| `pipelineK_replication_multiseed.py` | Smoke | One 200-student draw, two folds, one epoch, 50 resamples; does not reproduce five-draw results. |
| `pipelineL_weighted_reanalysis.py` | Smoke | 200 students, two folds, one epoch, 50 resamples; weighted and school-bootstrap paths completed. |
| `audit_2026-12-17/01_effort_validity.py` | Full | EFFORT1 linkage and correlation completed on a copy. |
| `audit_2026-12-17_v2/00_provenance.py` | Full | Inventoried 12 source files in an isolated output folder. |
| `audit_2026-12-17_v2/01_preflight_effort.py` | Full | Rebuilt EFFORT1 linkage, missingness, country-centered difference; checked previous values. |
| `audit_2026-12-17_v2/02_rebuild_labels.py` | Full | Three label arrays reconstructed and matched archived labels exactly. |
| `audit_2026-12-17_v2/03_retrain_labels.py` | Resume | Existing 90 fold/model checkpoints supplied; 18 summary rows matched archives. No fits rerun. |
| `audit_2026-12-17_v2/04_replication_inventory.py` | Full | Five draw indices reconstructed; seed 123 exactly matched the main sample. Per-draw OOF arrays were not saved. |
| `audit_2026-12-17_v2/05_weighted_oof_diagnostic.py` | Full | Questionnaire replicate weights joined; fixed-prediction weighted diagnostic completed. |
| `audit_2026-12-17_v2/06_raw_tt_tree.py` | Resume | Existing 15 fold checkpoints supplied; three summary rows matched archives. No trees refitted. |
| `audit_2026-12-17_v2/07_fold_cutoff_sensitivity.py` | Full | Rebuilt saved fold-derived labels; 41 assignments differed from the full-population labels. |
| `audit_2026-12-17_v2/08_standardization_ablation.py` | Resume | Existing checkpoints supplied; standardization summary rebuilt. No CNNs refitted. |
| `audit_2026-12-17_v2/09_verify_metrics.py` | Full | All 18 stored OOF rows matched the training summary; 27 AUC differences generated. |
| `audit_2026-12-17_v2/10_build_manuscript.py` | Guarded exit | Current `main.tex` already contains audit sections. The historical builder now exits explicitly instead of processing it again. |
| `audit_2026-12-17_v2/11_foldcutoff_retrain.py` | Resume | Existing 30 fold/model checkpoints supplied; six summary rows matched archives. No fits rerun. |
| `FINAL_DELIVERY_2026-12-18/11_foldcutoff_retrain.py` | Resume | Byte-identical to the preceding script; copied run completed from the same checkpoints. |

## Corrections made to source code

- `pipeline.py` and `pipelineI_richer_baseline_and_threshold_sensitivity.py`: detect special missing values before converting to `float32`. The four numeric codes all round to `100000000` when converted first; the actual SAV read had already yielded matching archived data, so this was a prospective safety correction.
- `pipeline4_ntratio.py`, `pipelineI_richer_baseline_and_threshold_sensitivity.py`, and `audit_2026-12-17_v2/02_rebuild_labels.py`: describe the cap as 10,000 recorded TT units without a seconds conversion. Legacy output filenames retain `nt10` for compatibility.
- `pipelineF_bonferroni.py`: refuse to label `oof_best_cnn_big.npy` as CNN-C if the selected best model was another architecture. The archived selection was CNN-C.
- `audit_2026-12-17_v2/10_build_manuscript.py`: stop early on a manuscript that already includes the audit sections.
- `pipelineL_weighted_reanalysis.py`: replace a dead conditional expression with its actual value.
- `audit_2026-12-17/01_effort_validity.py`: describe the check as exploratory; no prior registration was established.

## Limits relevant to the manuscript

The full historical CNN training scripts, five-draw replication, and complete 90-fit retraining were not rerun at their original compute settings. The OOF verification validates saved predictions and table arithmetic, not the fitted models that produced those predictions. The 2,000-resample intervals condition on saved predictions and folds. The fold-derived-cutoff procedure can use a current held-out student's timing in cutoffs used for some training labels. The older `pipelineI` output schema contains legacy `nt10` names even though seconds equivalence is unverified. The attached manuscript's TeX build was attempted in a temporary directory but stopped because `caption.sty` was unavailable locally and Tectonic could not download it; layout was not verified.

The revised padded GAF code applies a further per-student min–max transformation to `[-1,1]` before computing angular values (`audit_2026-12-17_v2/03_retrain_labels.py`, `to_unit`/`gaf`). The manuscript describes fold standardization and clipping but omits this transformation, so its image pipeline is not fully specified in prose. This is a reporting gap, not a demonstrated calculation error.

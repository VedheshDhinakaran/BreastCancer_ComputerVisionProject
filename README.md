# BreastCancer_ComputerVisionProject

**HistoMosaic** — a stain-consistent, magnification-hierarchical multiple-instance-learning framework for **patient-level breast cancer histopathology** (BreakHis), with calibrated uncertainty, faithfulness-tested explainable AI and a **retrieval-grounded, self-verifying LLM report**.

Everything runs from a single notebook: [`HistoMosaic.ipynb`](HistoMosaic.ipynb).

## Pipeline at a glance

```
patient bag (40x/100x/200x/400x images)
  -> HED stain-space views (clean + 2 jittered) x 3 crops
  -> frozen foundation encoders (Phikon-v2 ViT-L/16  +  ConvNeXt-T IN-22k)
  -> instance projection (+ stain-consistency loss)
  -> level-1 gated attention  (per magnification)
  -> level-2 gated attention  (across magnifications) -> patient malignancy logit
  -> calibration, cross-conformal sets, selective prediction / referral
  -> explanations: transformer relevance, occlusion, MIL attention, nuclear SHAP  (+ deletion/insertion faithfulness tests)
  -> evidence JSON + retrieved similar training cases -> local LLM -> numeric claim verifier -> report
classical branch (not used for the decision): H-deconvolution -> Otsu -> watershed nuclei -> morphometrics
```

What is new relative to the earlier HistoXNet / CBIS-DDSM-R manuscripts (see the literature-survey gaps in the paper):

| Gap | Component |
|---|---|
| Optimistic image-level evaluation | Patient-disjoint 5-fold protocol, fixed threshold 0.5, patient-cluster bootstrap, an explicit *leaky-split* demonstration |
| Stain / scanner variability | HED stain-space views + stain-consistency loss |
| Detection, segmentation, classification and explanation done separately | Nuclear segmentation + patch localisation + patient classification + explanation in one pipeline |
| Images treated independently; magnification ignored | Two-level (image -> magnification -> patient) gated-attention MIL |
| Untested, CNN-only Grad-CAM | Transformer relevance + occlusion + attention + SHAP, validated by deletion / insertion curves |
| No calibrated confidence | ECE / Brier, cross-conformal sets, risk-coverage referral |
| LLM reports can hallucinate | Retrieval-grounded evidence record + claim verifier + deterministic fallback |

## Repository layout

```
HistoMosaic.ipynb            # the complete pipeline (run this first; it caches the foundation features)
HistoMosaic_Ablation.ipynb   # repeated-CV ablation + stain-shift robustness study (reuses the cached features)
requirements.txt
data/                        # put BreakHis here (git-ignored)
outputs/                     # metrics.json, predictions_*.csv, figures/  (main notebook)
outputs/ablation/            # ablation_summary.csv, ablation_paired.csv, ablation_metrics.json, figures/
paper/
  histomosaic_ieee_two_column.tex   # IEEE conference format (two columns)
  histomosaic_single_column.tex     # single-column manuscript
  figures/                          # copied from the notebooks' outputs
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# 1. get BreakHis (Spanhol et al., 2016) and unpack it under data/BreaKHis_v1/  (or: export HISTO_DATA=/path/to/pngs)
# 2. optional, for the LLM report:
ollama pull llama3.2:3b          # a deterministic template report is used if Ollama is not running
jupyter lab HistoMosaic.ipynb    # Run All
```

* **Smoke test (no dataset needed):** `HISTO_SMOKE=1 jupyter nbconvert --to notebook --execute HistoMosaic.ipynb`.
  It builds a tiny *synthetic* dataset only to prove that every stage executes. Its numbers mean nothing.
* **External cohort (optional):** `export HISTO_EXTERNAL=/path/with/benign_and_malignant_folders` to test the trained fold models without retraining.
* Hardware: one GPU with 8 GB is enough (frozen encoders in mixed precision; the MIL networks train on cached features in minutes). Feature extraction for BreakHis takes on the order of tens of minutes.
* Phikon-v2 is released under a **non-commercial** licence; the weights are downloaded from the Hugging Face Hub (`owkin/phikon-v2`).

## Evaluation protocol (read this before quoting a number)

All reported results are **out-of-fold, patient-disjoint**. The threshold (0.5), the ablation grid, the ensemble size and all hyper-parameters are fixed in the `CFG` cell before any result is computed, and nothing is selected on held-out patients. The last notebook cell prints whether 95 % accuracy was reached at image, patient x magnification and patient level; it does not change the protocol to get there.
Accuracies of 97-99 % that appear in the BreakHis literature typically come from image-level random splits; Section 9 of the notebook reproduces that inflation with the same linear probe so the two settings are never confused.

## Results of the reference run (BreakHis, patient-disjoint 5-fold CV, threshold fixed at 0.5)

7,909 images / 81 patients, one run of the notebook as shipped (3 seeds per fold). Intervals are patient-cluster bootstrap 95 % CIs.

| Level | Accuracy | 95 % CI | ROC-AUC |
|---|---|---|---|
| Image (n = 7,909) | **90.7 %** | 86.8 - 94.4 % | 0.970 |
| Patient x magnification (n = 324) | 93.8 % | - | 0.985 |
| Patient (n = 81) | **95.1 %** (77 / 81) | 90.1 - 98.8 % | 0.989 |

* Image-level accuracy is **below 95 %**; the patient-level figure is above it by a single patient (76 / 81 would be 93.8 %), and its interval is wide. Per-fold accuracy ranges from 84.0 % to 98.1 % (image level).
* Selective prediction: 98.1 % accuracy on the 70 % most confident images, 99.2 % at 50 % coverage.
* **This is one fold assignment.** Repeating the cross-validation with three assignments (see the ablation below) gives 93.4 % patient-level (SD 1.4) and 90.7 % image-level accuracy for the same model, so 95.1 % is the favourable end of a range (95.1 / 92.6 / 92.6 % for the three assignments).
* Leakage: the same probe scores 97.2 % with a leaky image-level random split but 91.1 % patient-disjoint.
* Explanations: occlusion (deletion AUC 0.656) and transformer relevance (0.700) are both more faithful than random order (0.806).
* Known weaknesses: lowest subtype accuracy for mucinous (74.6 %) and papillary (73.0 %) carcinoma; the referral rule ignores cross-magnification disagreement; the LLM claim verifier checks numbers and a few rules, not meaning.

All numbers are reproducible from `outputs/metrics.json` and `outputs/predictions_*.csv`.

## Ablation and stain-shift study (`HistoMosaic_Ablation.ipynb`)

Three different patient-to-fold assignments (the first is the split above), two seeds per fold, twelve configurations, and three test conditions: clean images, the mild HED jitter used in training, and a strong, unseen HED shift (a synthetic stress test, not a real second laboratory). Differences from the full model use a patient-clustered paired bootstrap with Holm correction. The configurations were fixed before the run.

| Finding (mean over 3 fold assignments) | Result |
|---|---|
| Full model, clean images | 90.7 % image, 93.4 % patient (5.3 of 81 patients wrong) |
| Linear probe on Phikon-v2 features | 90.9 % image, 94.7 % patient - **as good as the full model** (no significant difference) |
| Magnification hierarchy, stain-consistency loss, instance supervision | no significant accuracy effect (all differences inside their CIs) |
| ConvNeXt encoder | adds nothing to Phikon-v2; alone it is 10.9 image-level points worse (p = 0.002) |
| Strong stain shift, trained on clean views only | image accuracy drops about 18 - 22 points (probe 18, MIL 22) |
| Strong stain shift, trained with jittered views | drops about 11 points; a linear probe with jittered views (79.5 %) matches the full model (80.0 %) |
| Consistency loss without jittered training images | recovers about 3 points under strong shift (+3.0, CI 1.6 to 4.3); not needed once jittered views are used |

Conclusion from the data: the Phikon-v2 features account for the accuracy and stain augmentation for the robustness; the attention network is competitive with a linear probe but does not beat it. The paper is written accordingly.

## Paper

`paper/` contains the manuscript in four files, two formats each in LaTeX and Word:

| File | Format |
|---|---|
| `histomosaic_ieee_two_column.tex` / `HistoMosaic_IEEE_two_column.docx` | IEEE conference, two columns |
| `histomosaic_single_column.tex` / `HistoMosaic_single_column.docx` | single column |

All four contain the same text, tables and figures (6 figures, 7 tables, 47 references numbered in order of first citation). The numbers are written into the files from `outputs/metrics.json`, `outputs/ablation/ablation_metrics.json` and `outputs/case_reports.json`, so they always match the notebooks' results.

* **Word files:** measured with Microsoft Word at **10 pages** each (the IEEE file is laid out in two columns with US Letter margins; the equations are embedded as images).
* **LaTeX files:** no LaTeX compiler was available while writing, so the LaTeX page count is not measured; expect about the same as Word, give or take a page. Compile with `pdflatex` twice, or upload `paper/` to Overleaf. They need only the `figures/` folder next to them.
* The abstract, discussion and conclusion describe the reference run; if you re-run the notebooks with other settings, re-read those parts.

## Disclaimer

Research prototype for decision support. It is not a medical device and must not be used for clinical diagnosis; a pathologist must confirm every result.

## License

See [LICENSE](LICENSE).

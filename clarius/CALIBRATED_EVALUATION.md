# Same 98-image calibrated GLCM comparison

The original 98 verified image/reference pairs and saved full-image MedSAM parents are unchanged. Exclusions 006/045 and the authorized 021 contour closure remain unchanged.
This experiment replaces the texture inputs to the existing unsupervised appearance grouping and region selector. No CNN or supervised classifier is trained. Reference masks are read only for scoring and review.

| Method | SSIM | Dice | IoU | Zero overlap / 98 | Dice below 0.5 | Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bmode_L32_PL10_combined | 0.7453 | 0.5639 | 0.4706 | 25 | 28 | 0 |
| bmode_L32_PL10_glcm | 0.7165 | 0.4031 | 0.3080 | 35 | 51 | 0 |
| bmode_L64_PL5_combined | 0.6880 | 0.3995 | 0.3316 | 42 | 52 | 0 |
| bmode_L64_PL5_glcm | 0.6431 | 0.0901 | 0.0638 | 74 | 89 | 0 |
| envelope_L32_PL10_combined | 0.7247 | 0.5329 | 0.4357 | 24 | 33 | 0 |
| envelope_L32_PL10_glcm | 0.6655 | 0.5870 | 0.4570 | 10 | 23 | 0 |
| envelope_L64_PL5_combined | 0.6750 | 0.3900 | 0.3178 | 39 | 51 | 0 |
| envelope_L64_PL5_glcm | 0.6573 | 0.5126 | 0.4074 | 22 | 35 | 0 |
| medsam | 0.3475 | 0.4771 | 0.3179 | 0 | 56 | 0 |
| old_combined | 0.7063 | 0.4565 | 0.3840 | 38 | 44 | 0 |
| old_glcm | 0.6768 | 0.3555 | 0.2808 | 43 | 57 | 0 |

## Changes in failure cases

| Updated method | Baseline | Old zero now any overlap | Old zero now Dice >= 0.5 | Newly zero | Improved Dice | Worse Dice |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| bmode_L32_PL10_combined | old_combined | 14 | 13 | 1 | 50 | 24 |
| bmode_L32_PL10_glcm | old_glcm | 17 | 11 | 9 | 33 | 39 |
| bmode_L32_PL10_glcm | old_combined | 13 | 6 | 10 | 22 | 51 |
| bmode_L64_PL5_combined | old_combined | 5 | 4 | 9 | 26 | 39 |
| bmode_L64_PL5_glcm | old_glcm | 6 | 3 | 37 | 11 | 50 |
| bmode_L64_PL5_glcm | old_combined | 8 | 5 | 44 | 10 | 58 |
| envelope_L32_PL10_combined | old_combined | 17 | 13 | 3 | 43 | 34 |
| envelope_L32_PL10_glcm | old_glcm | 34 | 24 | 1 | 75 | 14 |
| envelope_L32_PL10_glcm | old_combined | 29 | 19 | 1 | 49 | 40 |
| envelope_L64_PL5_combined | old_combined | 8 | 5 | 9 | 25 | 43 |
| envelope_L64_PL5_glcm | old_glcm | 26 | 16 | 5 | 66 | 15 |
| envelope_L64_PL5_glcm | old_combined | 19 | 9 | 3 | 39 | 40 |

## Fixed protocol

- MATLAB forms RF Hilbert envelopes, anti-aliases and resamples at 0.130 mm isotropic spacing, then computes contrast and entropy separately in four directions. No direction averaging.
- Two predeclared settings: 32 levels/10 pulse lengths, and the supplied 64 levels/5 pulse lengths. Envelope and 60 dB RF-derived B-mode are separate inputs. Two cycles per pulse is the supplied assumption.
- Features cover the RF field without reference-mask cropping. Their sampled maps interpolate onto the isotropic grid. Unsupported full-window borders remain unsupported.
- RF/ENV timestamps match for all 98 cases. RF/ENV delays, sample rates, receive-line geometry and the exact full-frame MATLAB export pixel-center transform define the cross-grid mapping. Unsupported geometry fails explicitly.
- Cases 081, 082, 083, 099 and 100 have unequal leading-sample delays. RF depth is shifted -0.1155 mm relative to the first stored ENV sample using the metadata; the other 93 cases have equal delays. Delay interpretation follows the [Clarius raw-data format](https://github.com/clariusdev/research/blob/master/docs/raw-data-format.md). This metadata mapping is not an independently measured registration.
- The original parent is sampled on that physical grid; predictions project to the original 1418 by 853 reference grid using MATLAB-computed nearest-label indices and are intersected with the original saved parent.
- Existing deterministic k-means (maximum 3 groups), candidate scoring, brightness limits and spatial cleanup remain. Combined rows retain the existing four brightness-statistic channels and feature weights; GLCM-only rows use just the two directional GLCM feature types.
- q0.985 is retained as the seed-distance percentile, applied to the new contrast/entropy channels because correlation is no longer a feature. This is an explicit channel adapter; old correlation/GLSZM behavior is unchanged.
- The selector still uses its existing relative 256-square shape-processing grid. Physical calibration applies to GLCM sampling; morphological rules were not re-tuned.

## Interpretation

Zero overlap means no predicted foreground pixel intersects the reference. Any overlap alone does not establish that the correct region was selected; Dice and visual review distinguish marginal overlap from useful segmentation. Dice >= 0.5 is a descriptive cutoff, not a clinical criterion.
This compares the updated workflow as a whole: descriptors, physical windows, directional handling, input domain and the named distance-gate channels differ from the earlier display-pixel implementation. It does not isolate resampling as the cause of a score change.
The configurations were fixed before the full run. Comparing them on this previously inspected dataset is exploratory; no independent generalization claim follows. Repeated captures can share an examination. Full-frame SSIM includes shared background.

See review.html for all images, scores/per_image.csv for every paired score, and failure_transitions.csv for the counts above. Runtime exceptions remain empty predictions in scoring.

Representative visual review: case 080 improves from zero overlap to Dice 0.895. Case 001 gains liver overlap but still includes substantial tissue below the reference (Dice 0.645). Case 029 regresses from Dice 0.858 to zero overlap. Fewer zero-overlap cases does not establish precise liver-only segmentation. See representative_comparison.png.

## Reproduce locally

The image/mask artifacts remain local under `clarius_annotations/calibrated_glcm_evaluation_20261119/`. From the repository root, run:

```powershell
python -B tools/run_calibrated_glcm_evaluation.py prepare
matlab -batch "addpath('clarius'); extract_calibrated_evaluation('clarius_annotations/calibrated_glcm_evaluation_20261119/jobs.json','clarius_annotations/calibrated_glcm_evaluation_20261119/features');"
python -B tools/run_calibrated_glcm_evaluation.py select
python -B tools/run_calibrated_glcm_evaluation.py score
python -B tools/report_calibrated_evaluation.py
```

The existing verified-reference experiment and original local acquisition files are prerequisites. Run in a fresh or matching audited output folder. The extraction cache reuses existing feature packets by filename, so remove stale packets deliberately before changing feature settings. Aggregate results are stored in `results/calibrated_glcm_20261119.json`. These historical results use contrast/entropy, not the later four-property measurement suite.

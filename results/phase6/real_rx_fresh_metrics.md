# Phase 6: fresh printed test set, an independent check of the final app

Generated once by `scripts/real_rx_eval.py eval --set real_v2` at commit `1543333`; checker code and config identical to the frozen app version `12b42d5` (checked before the run). Plan written before the run: `results/paper/methods_notes.md` section 8. Not re-run; nothing was fixed on this set.

- Images: 16 printed (11 prescriptions, 5 pharmacy/hospital bills), collected after the app freeze; none was used in development. Label lines: 83 (medicine 69, non_medicine 14); drafted from the images by eye (no OCR, app or brand database), all rows verified by one team member.
- Checker: the app's matching rules (`app_rules=True`, composition lines) and the Phase 5 alert policy (`config/rx_alerts.json`). Alerts counted as in version 1 (no brand-extension notes), plus one row as the app shows them.
- 95% CIs: bootstrap over 13 clusters (2,000 resamples, seed 42): prescriptions, with two same-patient groups resampled together (new_009/new_011/new_012; new_008/new_010). With this few pages the intervals are wide; the prescription/bill split is descriptive.
- Real prescriptions only; never pooled with the 39 or with the synthetic pages.

## Next to the 39 real prescriptions (all pages)

The 39 and the fresh 16 are different prescriptions, so this is a side-by-side, not a paired comparison. v1 is the main result on the 39; v2 is optimistic (rules written after its error analysis); the fresh set uses the frozen app (v2 rules plus the app rules), unseen during development.

| engine    | metric                           |   v1 on the 39 (main) |   v2 on the 39 (optimistic) |   fresh 16 (frozen app) |
|:----------|:---------------------------------|----------------------:|----------------------------:|------------------------:|
| paddleocr | brand-name character accuracy    |                 0.98  |                       0.98  |                   0.992 |
| paddleocr | brand match, stem                |                 0.722 |                       0.934 |                   0.821 |
| paddleocr | brand match, stem + variant      |                 0.656 |                       0.894 |                   0.786 |
| paddleocr | false matches per page           |                 1.179 |                       1.359 |                   0.562 |
| paddleocr | alerts per page                  |                 1.256 |                       1.795 |                   0.5   |
| paddleocr | share of alerts on false matches |                 0.204 |                       0.2   |                   0     |
| tesseract | brand-name character accuracy    |                 0.881 |                       0.881 |                   0.856 |
| tesseract | brand match, stem                |                 0.391 |                       0.497 |                   0.482 |
| tesseract | brand match, stem + variant      |                 0.205 |                       0.298 |                   0.411 |
| tesseract | false matches per page           |                 0.615 |                       0.872 |                   0.688 |
| tesseract | alerts per page                  |                 1.051 |                       1.179 |                   0.312 |
| tesseract | share of alerts on false matches |                 0.171 |                       0.196 |                   0     |

## Results (value [95% CI])

### PaddleOCR (main)

| metric                                                            | n (all / Rx / bill)   | all                     | prescription            | bill                    |
|:------------------------------------------------------------------|:----------------------|:------------------------|:------------------------|:------------------------|
| catalogue coverage (medicine lines)                               | 69 / 42 / 27          | 0.812 [0.705, 0.890]    | 0.786 [0.682, 0.884]    | 0.852 [0.700, 0.944]    |
| brand-name character accuracy                                     | 69 / 42 / 27          | 0.992 [0.982, 1.000]    | 1.000 [1.000, 1.000]    | 0.979 [0.959, 1.000]    |
| brand match, stem                                                 | 56 / 33 / 23          | 0.821 [0.709, 1.000]    | 0.879 [0.786, 1.000]    | 0.739 [0.526, 1.000]    |
| brand match, stem + variant                                       | 56 / 33 / 23          | 0.786 [0.667, 0.966]    | 0.879 [0.786, 1.000]    | 0.652 [0.421, 1.000]    |
| false matches per page                                            | 16 / 11 / 5           | 0.562 [0.231, 1.000]    | 0.545 [0.182, 0.909]    | 0.600 [0.000, 2.250]    |
| alerts per page                                                   | 16 / 11 / 5           | 0.500 [0.117, 0.882]    | 0.545 [0.000, 1.200]    | 0.400 [0.000, 0.750]    |
| alerts per page as shown in the app (incl. brand-extension notes) | 16 / 11 / 5           | 4.562 [2.845, 6.000]    | 5.000 [2.635, 7.636]    | 3.600 [2.000, 5.500]    |
| share of alerts on false matches                                  | 8 / 6 / 2             | 0.000 [0.000, 0.000]    | 0.000 [0.000, 0.000]    | 0.000 [0.000, 0.000]    |
| pages with any warning                                            | 16 / 11 / 5           | 0.375 [0.133, 0.600]    | 0.364 [0.091, 0.700]    | 0.400 [0.000, 0.750]    |
| known-pair alert recall, with list                                | 1 / 1 / 0             | 1.000 [1.000, 1.000]    | 1.000 [1.000, 1.000]    | –                       |
| known-pair alert recall, model only                               | 1 / 1 / 0             | 0.000 [0.000, 0.000]    | 0.000 [0.000, 0.000]    | –                       |
| known-pair alert precision                                        | 1 / 1 / 0             | 1.000 [1.000, 1.000]    | 1.000 [1.000, 1.000]    | –                       |
| seconds per image                                                 | 16 / 11 / 5           | 19.410 [13.527, 24.144] | 16.803 [10.499, 23.284] | 25.146 [20.006, 37.100] |

### Tesseract

| metric                                                            | n (all / Rx / bill)   | all                  | prescription         | bill                 |
|:------------------------------------------------------------------|:----------------------|:---------------------|:---------------------|:---------------------|
| catalogue coverage (medicine lines)                               | 69 / 42 / 27          | 0.812 [0.705, 0.890] | 0.786 [0.682, 0.884] | 0.852 [0.700, 0.944] |
| brand-name character accuracy                                     | 69 / 42 / 27          | 0.856 [0.766, 0.994] | 0.946 [0.868, 1.000] | 0.717 [0.518, 1.000] |
| brand match, stem                                                 | 56 / 33 / 23          | 0.482 [0.347, 0.750] | 0.545 [0.354, 0.808] | 0.391 [0.079, 0.857] |
| brand match, stem + variant                                       | 56 / 33 / 23          | 0.411 [0.278, 0.659] | 0.455 [0.229, 0.741] | 0.348 [0.079, 0.818] |
| false matches per page                                            | 16 / 11 / 5           | 0.688 [0.286, 1.111] | 0.727 [0.271, 1.273] | 0.600 [0.000, 2.250] |
| alerts per page                                                   | 16 / 11 / 5           | 0.312 [0.062, 0.625] | 0.364 [0.000, 0.800] | 0.200 [0.000, 0.750] |
| alerts per page as shown in the app (incl. brand-extension notes) | 16 / 11 / 5           | 2.688 [1.428, 3.737] | 3.091 [1.182, 5.600] | 1.800 [0.286, 4.750] |
| share of alerts on false matches                                  | 5 / 4 / 1             | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| pages with any warning                                            | 16 / 11 / 5           | 0.312 [0.111, 0.538] | 0.364 [0.091, 0.700] | 0.200 [0.000, 0.750] |
| known-pair alert recall, with list                                | 1 / 1 / 0             | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | –                    |
| known-pair alert recall, model only                               | 1 / 1 / 0             | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | –                    |
| known-pair alert precision                                        | 0 / 0 / 0             | –                    | –                    | –                    |
| seconds per image                                                 | 16 / 11 / 5           | 0.997 [0.781, 1.220] | 0.990 [0.712, 1.335] | 1.010 [0.819, 1.357] |

## Why medicine lines in the catalogue were not matched (number of lines, all pages)

Definitions in the script docstring.

| miss_reason    |   paddleocr |   tesseract |
|:---------------|------------:|------------:|
| brand not read |           0 |          12 |
| line not found |           9 |          12 |
| not matched    |           1 |           5 |
| total misses   |          10 |          29 |

# Astra04 · completion screening

16 December 2026. Keep stock Pi. These were short tests of when to stop drawing. They did not establish an improvement in complete geometry or desktop use.

A fixed threshold on the empty-array margin classified 32 complete and 256 incomplete examples per pass. [All ten passes](completion.csv) report correct stops, premature stops, balanced accuracy in percent and ROC AUC. Balanced accuracy averages the complete and incomplete recall rates. The repeat in each panel is stock Pi.

| Panel | Model | Correct stops | Premature stops | Balanced accuracy |
| --- | --- | --- | --- | --- |
| 04A | Pi | 27 | 52 | 82.03% |
| 04A | Base | 30 | 61 | 84.96% |
| 04A | Early attention reverted | 31 | 53 | 88.09% |
| 04A | Late attention reverted | 28 | 55 | 83.01% |
| Fast screen | Pi | 26 | 57 | 79.49% |
| Fast screen | Amplified | 31 | 57 | 87.30% |

Early reversion helped recognize completed canvases while premature stops persisted. Amplified correctly continued 5/8 partial generations versus 4/8 for stock and 6/8 for sham. All three correctly stopped on 4/4 complete generations. No study-wide promotion followed. Compare within each panel because the stock passes vary. The [verification script](../coordinate-interference/verify.py) checks the balanced accuracy calculation.

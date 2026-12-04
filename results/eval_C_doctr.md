| system | quality | templates | n_docs_sets | field_f1 | match_acc | disc_precision | disc_recall |
|---|---|---|---|---|---|---|---|
| C | clean | seen templates | 36 | 0.502 | 0.443 | 0.071 | 0.103 |
| C | clean | unseen (T4-5) | 120 | 0.470 | 0.363 | 0.054 | 0.113 |
| C | noisy | seen templates | 36 | 0.416 | 0.235 | 0.161 | 0.172 |
| C | noisy | unseen (T4-5) | 120 | 0.250 | 0.085 | 0.036 | 0.052 |
| C | skewed | seen templates | 36 | 0.495 | 0.360 | 0.188 | 0.103 |
| C | skewed | unseen (T4-5) | 120 | 0.448 | 0.310 | 0.059 | 0.113 |
| C | all | all | 468 | 0.414 | 0.273 | 0.061 | 0.101 |

Product matching on the true item text (no OCR):

| system | match_acc_on_true_text |
|---|---|
| C | 1.000 |
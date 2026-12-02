| system | quality | templates | n_docs_sets | field_f1 | match_acc | disc_precision | disc_recall |
|---|---|---|---|---|---|---|---|
| A | clean | seen (T1-3) | 36 | 0.502 | 0.083 | 0.273 | 0.103 |
| A | clean | unseen (T4-5) | 120 | 0.470 | 0.024 | 0.154 | 0.062 |
| A | noisy | seen (T1-3) | 36 | 0.416 | 0.025 | 0.222 | 0.138 |
| A | noisy | unseen (T4-5) | 120 | 0.250 | 0.000 | 0.082 | 0.052 |
| A | skewed | seen (T1-3) | 36 | 0.495 | 0.066 | 1.000 | 0.103 |
| A | skewed | unseen (T4-5) | 120 | 0.448 | 0.013 | 0.157 | 0.082 |
| A | all | all | 468 | 0.414 | 0.022 | 0.158 | 0.077 |
| B | clean | seen (T1-3) | 36 | 0.502 | 0.407 | 0.067 | 0.103 |
| B | clean | unseen (T4-5) | 120 | 0.470 | 0.327 | 0.045 | 0.093 |
| B | noisy | seen (T1-3) | 36 | 0.416 | 0.250 | 0.161 | 0.172 |
| B | noisy | unseen (T4-5) | 120 | 0.250 | 0.065 | 0.038 | 0.052 |
| B | skewed | seen (T1-3) | 36 | 0.495 | 0.341 | 0.158 | 0.103 |
| B | skewed | unseen (T4-5) | 120 | 0.448 | 0.283 | 0.058 | 0.113 |
| B | all | all | 468 | 0.414 | 0.249 | 0.059 | 0.095 |

Product matching on the true item text (no OCR):

| system | match_acc_on_true_text |
|---|---|
| A | 0.344 |
| B | 0.985 |
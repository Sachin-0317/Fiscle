| system | quality | templates | n_docs_sets | field_f1 | match_acc | disc_precision | disc_recall |
|---|---|---|---|---|---|---|---|
| A | clean | seen (T1-3) | 36 | 0.374 | 0.035 | 0.208 | 0.172 |
| A | clean | unseen (T4-5) | 120 | 0.240 | 0.001 | 0.130 | 0.062 |
| A | noisy | seen (T1-3) | 36 | 0.193 | 0.002 | 0.500 | 0.103 |
| A | noisy | unseen (T4-5) | 120 | 0.140 | 0.000 | 0.182 | 0.062 |
| A | skewed | seen (T1-3) | 36 | 0.360 | 0.019 | 0.238 | 0.172 |
| A | skewed | unseen (T4-5) | 120 | 0.231 | 0.000 | 0.171 | 0.072 |
| A | all | all | 468 | 0.231 | 0.004 | 0.187 | 0.085 |
| B | clean | seen (T1-3) | 36 | 0.374 | 0.168 | 0.156 | 0.172 |
| B | clean | unseen (T4-5) | 120 | 0.240 | 0.027 | 0.103 | 0.072 |
| B | noisy | seen (T1-3) | 36 | 0.193 | 0.017 | 0.500 | 0.103 |
| B | noisy | unseen (T4-5) | 120 | 0.140 | 0.015 | 0.130 | 0.072 |
| B | skewed | seen (T1-3) | 36 | 0.360 | 0.145 | 0.217 | 0.172 |
| B | skewed | unseen (T4-5) | 120 | 0.231 | 0.072 | 0.086 | 0.113 |
| B | all | all | 468 | 0.231 | 0.054 | 0.122 | 0.101 |

Product matching on the true item text (no OCR):

| system | match_acc_on_true_text |
|---|---|
| A | 0.344 |
| B | 0.985 |
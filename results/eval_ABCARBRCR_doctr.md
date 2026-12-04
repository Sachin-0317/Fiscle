| system | quality | templates | n_set_runs | field_f1 | match_acc | disc_precision | disc_recall |
|---|---|---|---|---|---|---|---|
| A | clean | seen templates | 36 | 0.502 | 0.083 | 0.273 | 0.103 |
| A | clean | unseen (T4-5) | 120 | 0.470 | 0.024 | 0.154 | 0.062 |
| A | noisy | seen templates | 36 | 0.416 | 0.025 | 0.222 | 0.138 |
| A | noisy | unseen (T4-5) | 120 | 0.250 | 0.000 | 0.082 | 0.052 |
| A | skewed | seen templates | 36 | 0.495 | 0.066 | 1.000 | 0.103 |
| A | skewed | unseen (T4-5) | 120 | 0.448 | 0.013 | 0.157 | 0.082 |
| A | all | all | 468 | 0.414 | 0.022 | 0.158 | 0.077 |
| B | clean | seen templates | 36 | 0.502 | 0.407 | 0.067 | 0.103 |
| B | clean | unseen (T4-5) | 120 | 0.470 | 0.327 | 0.045 | 0.093 |
| B | noisy | seen templates | 36 | 0.416 | 0.250 | 0.161 | 0.172 |
| B | noisy | unseen (T4-5) | 120 | 0.250 | 0.065 | 0.038 | 0.052 |
| B | skewed | seen templates | 36 | 0.495 | 0.341 | 0.158 | 0.103 |
| B | skewed | unseen (T4-5) | 120 | 0.448 | 0.283 | 0.058 | 0.113 |
| B | all | all | 468 | 0.414 | 0.249 | 0.059 | 0.095 |
| C | clean | seen templates | 36 | 0.502 | 0.443 | 0.071 | 0.103 |
| C | clean | unseen (T4-5) | 120 | 0.470 | 0.363 | 0.054 | 0.113 |
| C | noisy | seen templates | 36 | 0.416 | 0.235 | 0.161 | 0.172 |
| C | noisy | unseen (T4-5) | 120 | 0.250 | 0.085 | 0.036 | 0.052 |
| C | skewed | seen templates | 36 | 0.495 | 0.360 | 0.188 | 0.103 |
| C | skewed | unseen (T4-5) | 120 | 0.448 | 0.310 | 0.059 | 0.113 |
| C | all | all | 468 | 0.414 | 0.273 | 0.061 | 0.101 |
| A+R | clean | seen templates | 36 | 0.502 | 0.083 | 0.119 | 0.172 |
| A+R | clean | unseen (T4-5) | 120 | 0.470 | 0.024 | 0.041 | 0.052 |
| A+R | noisy | seen templates | 36 | 0.420 | 0.025 | 0.068 | 0.103 |
| A+R | noisy | unseen (T4-5) | 120 | 0.250 | 0.000 | 0.018 | 0.031 |
| A+R | skewed | seen templates | 36 | 0.495 | 0.066 | 0.103 | 0.138 |
| A+R | skewed | unseen (T4-5) | 120 | 0.449 | 0.013 | 0.058 | 0.082 |
| A+R | all | all | 468 | 0.414 | 0.022 | 0.051 | 0.074 |
| B+R | clean | seen templates | 36 | 0.502 | 0.407 | 0.076 | 0.172 |
| B+R | clean | unseen (T4-5) | 120 | 0.470 | 0.327 | 0.028 | 0.082 |
| B+R | noisy | seen templates | 36 | 0.420 | 0.250 | 0.075 | 0.138 |
| B+R | noisy | unseen (T4-5) | 120 | 0.250 | 0.065 | 0.013 | 0.031 |
| B+R | skewed | seen templates | 36 | 0.495 | 0.341 | 0.083 | 0.138 |
| B+R | skewed | unseen (T4-5) | 120 | 0.449 | 0.283 | 0.040 | 0.113 |
| B+R | all | all | 468 | 0.414 | 0.249 | 0.037 | 0.093 |
| C+R | clean | seen templates | 36 | 0.502 | 0.443 | 0.074 | 0.172 |
| C+R | clean | unseen (T4-5) | 120 | 0.470 | 0.363 | 0.035 | 0.103 |
| C+R | noisy | seen templates | 36 | 0.420 | 0.235 | 0.075 | 0.138 |
| C+R | noisy | unseen (T4-5) | 120 | 0.250 | 0.085 | 0.013 | 0.031 |
| C+R | skewed | seen templates | 36 | 0.495 | 0.360 | 0.083 | 0.138 |
| C+R | skewed | unseen (T4-5) | 120 | 0.449 | 0.310 | 0.040 | 0.113 |
| C+R | all | all | 468 | 0.414 | 0.273 | 0.038 | 0.098 |

Product matching on the true item text (no OCR):

| system | match_acc_on_true_text |
|---|---|
| A | 0.344 |
| B | 0.985 |
| C | 1.000 |
| A+R | 0.344 |
| B+R | 0.985 |
| C+R | 1.000 |
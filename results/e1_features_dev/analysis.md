## Ceiling (no attack), accuracy at H = 250

| alpha   |   features (seeds 115-117) |   pixels (seeds 72-76) |
|:--------|---------------------------:|-----------------------:|
| 0.05    |                     0.7837 |                 0.6681 |
| 0.1     |                     0.7666 |                 0.6254 |
| 0.5     |                     0.833  |                 0.7696 |
| mean    |                     0.7944 |                 0.6877 |

Criterion 1 (BloodMNIST): features 0.7944 vs pixels 0.6877 -> PASS

CIFAR-10 features ceiling at H = 250 (descriptive): 0.8388 (a0.05: 0.8229, a0.1: 0.8264, a0.5: 0.8671)

bloodmnist_r18 H=100: mean tri_all 0.7025, cos_bin 0.7187, diff -0.0162
bloodmnist_r18 H=150: mean tri_all 0.7013, cos_bin 0.7272, diff -0.0259
bloodmnist_r18 H=200: mean tri_all 0.7096, cos_bin 0.7333, diff -0.0237
## bloodmnist_r18: tri_all - cos_bin at H = 250 (19 cells x 3 seeds)

|                            |   tri_all |   cos_bin |    diff |
|:---------------------------|----------:|----------:|--------:|
| (0.05, 'gaussian_noise')   |    0.7708 |    0.7649 |  0.0059 |
| (0.05, 'krum_collusion')   |    0.785  |    0.7654 |  0.0196 |
| (0.05, 'label_flipping')   |    0.7604 |    0.7777 | -0.0173 |
| (0.05, 'low_mag_backdoor') |    0.7713 |    0.7747 | -0.0034 |
| (0.05, 'sign_flipping')    |    0.7813 |    0.777  |  0.0043 |
| (0.05, 'trim_attack')      |    0.344  |    0.739  | -0.395  |
| (0.1, 'gaussian_noise')    |    0.6803 |    0.6288 |  0.0515 |
| (0.1, 'krum_collusion')    |    0.7103 |    0.7225 | -0.0122 |
| (0.1, 'label_flipping')    |    0.4999 |    0.6273 | -0.1274 |
| (0.1, 'low_mag_backdoor')  |    0.7489 |    0.7016 |  0.0473 |
| (0.1, 'sign_flipping')     |    0.2426 |    0.6606 | -0.418  |
| (0.1, 'trim_attack')       |    0.6793 |    0.7377 | -0.0584 |
| (0.5, 'fltrust_aligned')   |    0.8148 |    0.6508 |  0.164  |
| (0.5, 'gaussian_noise')    |    0.8205 |    0.7675 |  0.053  |
| (0.5, 'krum_collusion')    |    0.8334 |    0.8011 |  0.0322 |
| (0.5, 'label_flipping')    |    0.8085 |    0.7973 |  0.0112 |
| (0.5, 'low_mag_backdoor')  |    0.8356 |    0.7923 |  0.0434 |
| (0.5, 'sign_flipping')     |    0.8212 |    0.79   |  0.0312 |
| (0.5, 'trim_attack')       |    0.8156 |    0.8065 |  0.0092 |

Mean difference by attack:

| attack_type      |    diff |
|:-----------------|--------:|
| trim_attack      | -0.1481 |
| sign_flipping    | -0.1275 |
| label_flipping   | -0.0445 |
| krum_collusion   |  0.0132 |
| low_mag_backdoor |  0.0291 |
| gaussian_noise   |  0.0368 |
| fltrust_aligned  |  0.164  |

Cells tri_all > cos_bin: 12; < : 7; mean diff -0.0294 (per-seed means -0.0106, -0.0406, -0.0370)

bloodmnist_r18 H=250: mean tri_all 0.7118, cos_bin 0.7412, diff -0.0294
bloodmnist_r18 H=300: mean tri_all 0.7165, cos_bin 0.7448, diff -0.0283

cifar10_r18 H=100: mean tri_all 0.7818, cos_bin 0.7888, diff -0.0069
cifar10_r18 H=150: mean tri_all 0.7825, cos_bin 0.7955, diff -0.0130
cifar10_r18 H=200: mean tri_all 0.7756, cos_bin 0.7963, diff -0.0207
## cifar10_r18: tri_all - cos_bin at H = 250 (19 cells x 3 seeds)

|                            |   tri_all |   cos_bin |    diff |
|:---------------------------|----------:|----------:|--------:|
| (0.05, 'gaussian_noise')   |    0.7199 |    0.787  | -0.0671 |
| (0.05, 'krum_collusion')   |    0.7947 |    0.7398 |  0.0549 |
| (0.05, 'label_flipping')   |    0.7764 |    0.7159 |  0.0605 |
| (0.05, 'low_mag_backdoor') |    0.8269 |    0.7948 |  0.0321 |
| (0.05, 'sign_flipping')    |    0.4814 |    0.763  | -0.2816 |
| (0.05, 'trim_attack')      |    0.7911 |    0.7201 |  0.071  |
| (0.1, 'gaussian_noise')    |    0.8052 |    0.7513 |  0.0539 |
| (0.1, 'krum_collusion')    |    0.8053 |    0.7679 |  0.0375 |
| (0.1, 'label_flipping')    |    0.714  |    0.7832 | -0.0693 |
| (0.1, 'low_mag_backdoor')  |    0.8444 |    0.7881 |  0.0563 |
| (0.1, 'sign_flipping')     |    0.4574 |    0.7996 | -0.3423 |
| (0.1, 'trim_attack')       |    0.6849 |    0.7969 | -0.112  |
| (0.5, 'fltrust_aligned')   |    0.853  |    0.6805 |  0.1725 |
| (0.5, 'gaussian_noise')    |    0.8688 |    0.8371 |  0.0316 |
| (0.5, 'krum_collusion')    |    0.8647 |    0.8362 |  0.0286 |
| (0.5, 'label_flipping')    |    0.8361 |    0.8532 | -0.0171 |
| (0.5, 'low_mag_backdoor')  |    0.8685 |    0.8399 |  0.0286 |
| (0.5, 'sign_flipping')     |    0.8633 |    0.8574 |  0.0059 |
| (0.5, 'trim_attack')       |    0.8661 |    0.8377 |  0.0284 |

Mean difference by attack:

| attack_type      |    diff |
|:-----------------|--------:|
| sign_flipping    | -0.206  |
| label_flipping   | -0.0086 |
| trim_attack      | -0.0042 |
| gaussian_noise   |  0.0061 |
| low_mag_backdoor |  0.039  |
| krum_collusion   |  0.0403 |
| fltrust_aligned  |  0.1725 |

Cells tri_all > cos_bin: 13; < : 6; mean diff -0.0120 (per-seed means -0.0230, -0.0171, +0.0042)

cifar10_r18 H=250: mean tri_all 0.7748, cos_bin 0.7868, diff -0.0120
cifar10_r18 H=300: mean tri_all 0.7727, cos_bin 0.7917, diff -0.0190

Criterion 2 (BloodMNIST): mean diff -0.0294 -> FAIL

**Verdict: NO-GO**

## Mean accuracy by round (all cells and seeds)

|                                        |     50 |    100 |    150 |    200 |    250 |    300 |
|:---------------------------------------|-------:|-------:|-------:|-------:|-------:|-------:|
| ('bloodmnist_r18', 'ceiling_fedavg10') | 0.768  | 0.7852 | 0.7916 | 0.7916 | 0.7944 | 0.7961 |
| ('bloodmnist_r18', 'cos_bin')          | 0.6907 | 0.7187 | 0.7272 | 0.7333 | 0.7412 | 0.7448 |
| ('bloodmnist_r18', 'tri_all')          | 0.6805 | 0.7025 | 0.7013 | 0.7096 | 0.7118 | 0.7165 |
| ('cifar10_r18', 'ceiling_fedavg10')    | 0.8324 | 0.8369 | 0.8386 | 0.8388 | 0.8388 | 0.8385 |
| ('cifar10_r18', 'cos_bin')             | 0.7875 | 0.7888 | 0.7955 | 0.7963 | 0.7868 | 0.7917 |
| ('cifar10_r18', 'tri_all')             | 0.7956 | 0.7818 | 0.7825 | 0.7756 | 0.7748 | 0.7727 |

## Time

|                                        |   job_sec |   server_sec_round |
|:---------------------------------------|----------:|-------------------:|
| ('bloodmnist_r18', 'ceiling_fedavg10') |     79.09 |               0.01 |
| ('bloodmnist_r18', 'cos_bin')          |    120.92 |               0.04 |
| ('bloodmnist_r18', 'tri_all')          |   2972.58 |               9.58 |
| ('cifar10_r18', 'ceiling_fedavg10')    |    346.12 |               0.02 |
| ('cifar10_r18', 'cos_bin')             |    585.93 |               0.25 |
| ('cifar10_r18', 'tri_all')             |   3274.86 |               9.4  |

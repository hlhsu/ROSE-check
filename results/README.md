# Results

Each number is the mean ± standard deviation of the return over 10 seeds (0 to 9). We report all 10 seeds for every method.
A seed is one separately trained agent, scored by its average return in each test. Bold marks the highest mean in the column.

- **Tests:** no disturbance, noise at level 0.5, and a new adversary trained against the frozen agent. They are described in
  section 8 of the [main README](../README.md).
- **k:** ROSE and ROSE-S were run with TRPO for both k = 3 and k = 5, and both are shown. RAP uses k = 3.
- **p-values:** from two-sided permutation tests over seeds, not corrected for the number of comparisons. Many differences are
  small compared with the spread between seeds, so the highest mean is not always a clear win.

| File | Contents |
|---|---|
| [scores.csv](scores.csv) | one row per trained agent, with its three scores |
| [make_tables.py](make_tables.py) | prints the tables on this page from the raw files, and writes `scores.csv` |
| `raw/<group>/training/` | `.csv`: progress per iteration. `.json`: settings, quick scores, and the mass and friction grid |
| `raw/<group>/noise/` | returns of all 50 episodes at each of the 11 noise levels |
| `raw/<group>/attack/` | returns against the trained adversary and constant pushes; `worst` is the reported score |

To print the tables again, activate the conda environment and run `python make_tables.py` in this folder.

## Main results

### InvertedPendulum, TRPO, 100 iterations

| Method | No disturbance | Noise 0.5 | Adversary 2.5 N |
|---|---|---|---|
| Baseline | **1000 ± 0** | 299 ± 289 | 649 ± 411 |
| RARL | **1000 ± 0** | 534 ± 383 | 786 ± 373 |
| RAP | **1000 ± 0** | 565 ± 283 | 813 ± 378 |
| ROSE-S, k = 3 | **1000 ± 0** | 461 ± 275 | 658 ± 441 |
| ROSE-S, k = 5 | **1000 ± 0** | 420 ± 340 | 736 ± 426 |
| ROSE, k = 3 | 960 ± 128 | **785 ± 203** | **841 ± 335** |
| ROSE, k = 5 | **1000 ± 0** | 682 ± 278 | 660 ± 443 |

p-values (no disturbance / noise / adversary):

| | vs Baseline | vs RARL | vs RAP |
|---|---|---|---|
| ROSE-S, k = 3 | 1.000 / 0.219 / 0.908 | 1.000 / 0.620 / 0.555 | 1.000 / 0.411 / 0.571 |
| ROSE-S, k = 5 | 1.000 / 0.405 / 0.671 | 1.000 / 0.483 / 0.816 | 1.000 / 0.308 / 0.926 |
| ROSE, k = 3 | 1.000 / 0.001 / 0.222 | 1.000 / 0.088 / 0.724 | 1.000 / 0.059 / 0.656 |
| ROSE, k = 5 | 1.000 / 0.009 / 0.956 | 1.000 / 0.331 / 0.530 | 1.000 / 0.359 / 0.541 |

### Hopper, TRPO, 500 iterations

| Method | No disturbance | Noise 0.5 | Adversary 1.25 N |
|---|---|---|---|
| Baseline | 1992 ± 765 | 1750 ± 683 | 1600 ± 572 |
| RARL | 2391 ± 666 | **2203 ± 609** | 1771 ± 820 |
| RAP | 2213 ± 747 | 2164 ± 422 | 1601 ± 721 |
| ROSE-S, k = 3 | 2185 ± 849 | 1931 ± 727 | 1668 ± 975 |
| ROSE-S, k = 5 | 2281 ± 755 | 2030 ± 709 | **1967 ± 730** |
| ROSE, k = 3 | 2373 ± 358 | 2150 ± 328 | 1854 ± 699 |
| ROSE, k = 5 | **2423 ± 613** | 2002 ± 718 | 1960 ± 704 |

p-values (no disturbance / noise / adversary):

| | vs Baseline | vs RARL | vs RAP |
|---|---|---|---|
| ROSE-S, k = 3 | 0.597 / 0.570 / 0.845 | 0.560 / 0.381 / 0.793 | 0.941 / 0.402 / 0.857 |
| ROSE-S, k = 5 | 0.403 / 0.383 / 0.227 | 0.765 / 0.563 / 0.569 | 0.897 / 0.626 / 0.263 |
| ROSE, k = 3 | 0.177 / 0.115 / 0.385 | 0.946 / 0.811 / 0.805 | 0.552 / 0.939 / 0.430 |
| ROSE, k = 5 | 0.184 / 0.434 / 0.224 | 0.909 / 0.508 / 0.578 | 0.495 / 0.553 / 0.266 |

### Walker2d, TRPO, 500 iterations

| Method | No disturbance | Noise 0.5 | Adversary 1.25 N |
|---|---|---|---|
| Baseline | 943 ± 463 | 757 ± 260 | 810 ± 439 |
| RARL | 1017 ± 537 | 945 ± 413 | 859 ± 507 |
| RAP | 1092 ± 592 | 908 ± 447 | 971 ± 547 |
| ROSE-S, k = 3 | 1003 ± 489 | 1020 ± 520 | 923 ± 498 |
| ROSE-S, k = 5 | **1207 ± 597** | 991 ± 454 | **1119 ± 583** |
| ROSE, k = 3 | 1179 ± 512 | 952 ± 399 | 1055 ± 476 |
| ROSE, k = 5 | 1128 ± 600 | **1081 ± 526** | 1055 ± 592 |

p-values (no disturbance / noise / adversary):

| | vs Baseline | vs RARL | vs RAP |
|---|---|---|---|
| ROSE-S, k = 3 | 0.780 / 0.169 / 0.596 | 0.951 / 0.724 / 0.779 | 0.716 / 0.601 / 0.843 |
| ROSE-S, k = 5 | 0.275 / 0.168 / 0.194 | 0.458 / 0.815 / 0.297 | 0.667 / 0.674 / 0.559 |
| ROSE, k = 3 | 0.289 / 0.207 / 0.243 | 0.498 / 0.969 / 0.388 | 0.733 / 0.818 / 0.718 |
| ROSE, k = 5 | 0.436 / 0.096 / 0.299 | 0.663 / 0.521 / 0.433 | 0.894 / 0.424 / 0.737 |

### HalfCheetah, TRPO, 500 iterations

| Method | No disturbance | Noise 0.5 | Adversary 1.25 N |
|---|---|---|---|
| Baseline | 1245 ± 562 | 821 ± 407 | 1152 ± 556 |
| RARL | 1273 ± 512 | 799 ± 384 | 1216 ± 493 |
| RAP | **1670 ± 569** | **1117 ± 441** | **1575 ± 517** |
| ROSE-S, k = 3 | 1546 ± 608 | 1064 ± 468 | 1485 ± 592 |
| ROSE-S, k = 5 | 1509 ± 633 | 1056 ± 446 | 1429 ± 583 |
| ROSE, k = 3 | 1500 ± 601 | 1051 ± 485 | 1459 ± 588 |
| ROSE, k = 5 | 1342 ± 345 | 880 ± 251 | 1282 ± 317 |

p-values (no disturbance / noise / adversary):

| | vs Baseline | vs RARL | vs RAP |
|---|---|---|---|
| ROSE-S, k = 3 | 0.259 / 0.227 / 0.210 | 0.300 / 0.187 / 0.290 | 0.644 / 0.803 / 0.718 |
| ROSE-S, k = 5 | 0.338 / 0.237 / 0.290 | 0.377 / 0.188 / 0.394 | 0.555 / 0.760 / 0.558 |
| ROSE, k = 3 | 0.339 / 0.265 / 0.249 | 0.380 / 0.214 / 0.333 | 0.525 / 0.751 / 0.646 |
| ROSE, k = 5 | 0.657 / 0.710 / 0.539 | 0.734 / 0.596 / 0.737 | 0.134 / 0.156 / 0.142 |

## Additional results

The runs with 1000 iterations were added after we had seen the results with 500 iterations.

### Walker2d, TRPO, 1000 iterations

| Method | No disturbance | Noise 0.5 | Adversary 1.25 N |
|---|---|---|---|
| Baseline | 1574 ± 378 | 1343 ± 355 | 1248 ± 505 |
| RARL | 1653 ± 353 | 1435 ± 443 | 1451 ± 438 |
| RAP | 1746 ± 682 | 1518 ± 334 | 1558 ± 680 |
| RAP (original) | 1532 ± 506 | 1347 ± 362 | 1393 ± 460 |
| ROSE-S, k = 3 | 1675 ± 385 | 1559 ± 334 | 1583 ± 381 |
| ROSE-S, k = 5 | 1871 ± 169 | 1630 ± 195 | 1770 ± 195 |
| ROSE, k = 3 | 1977 ± 297 | 1585 ± 320 | 1845 ± 327 |
| ROSE, k = 5 | **2126 ± 435** | **1721 ± 377** | **2022 ± 404** |

p-values (no disturbance / noise / adversary):

| | vs Baseline | vs RARL | vs RAP | vs RAP (original) |
|---|---|---|---|---|
| ROSE-S, k = 3 | 0.558 / 0.175 / 0.109 | 0.893 / 0.499 / 0.479 | 0.780 / 0.783 / 0.920 | 0.498 / 0.197 / 0.336 |
| ROSE-S, k = 5 | 0.037 / 0.041 / 0.007 | 0.097 / 0.233 / 0.051 | 0.595 / 0.383 / 0.376 | 0.049 / 0.025 / 0.019 |
| ROSE, k = 3 | 0.018 / 0.130 / 0.007 | 0.038 / 0.409 / 0.035 | 0.355 / 0.654 / 0.253 | 0.022 / 0.139 / 0.018 |
| ROSE, k = 5 | 0.007 / 0.035 / 0.001 | 0.015 / 0.139 / 0.006 | 0.159 / 0.219 / 0.081 | 0.008 / 0.031 / 0.002 |

### HalfCheetah, TRPO, 1000 iterations

| Method | No disturbance | Noise 0.5 | Adversary 1.25 N |
|---|---|---|---|
| Baseline | 1866 ± 917 | 1234 ± 625 | 1775 ± 912 |
| RARL | 2126 ± 945 | 1296 ± 603 | 1999 ± 957 |
| RAP | 2247 ± 891 | 1439 ± 700 | 2151 ± 862 |
| ROSE-S, k = 3 | **2321 ± 989** | **1512 ± 748** | **2249 ± 943** |
| ROSE-S, k = 5 | 2224 ± 1047 | 1389 ± 725 | 2122 ± 1015 |
| ROSE, k = 3 | 2214 ± 898 | 1377 ± 686 | 2148 ± 859 |
| ROSE, k = 5 | 2178 ± 811 | 1414 ± 672 | 2135 ± 800 |

p-values (no disturbance / noise / adversary):

| | vs Baseline | vs RARL | vs RAP |
|---|---|---|---|
| ROSE-S, k = 3 | 0.297 / 0.367 / 0.268 | 0.656 / 0.475 / 0.562 | 0.860 / 0.827 / 0.809 |
| ROSE-S, k = 5 | 0.436 / 0.614 / 0.441 | 0.829 / 0.756 / 0.784 | 0.958 / 0.875 / 0.944 |
| ROSE, k = 3 | 0.424 / 0.629 / 0.367 | 0.833 / 0.776 / 0.723 | 0.929 / 0.827 / 0.993 |
| ROSE, k = 5 | 0.423 / 0.543 / 0.356 | 0.896 / 0.683 / 0.739 | 0.859 / 0.937 / 0.966 |

### Hopper, PPO, 500 iterations

| Method | No disturbance | Noise 0.5 | Adversary 1.25 N |
|---|---|---|---|
| Baseline | 2370 ± 305 | 1127 ± 495 | 1646 ± 703 |
| RARL | 1811 ± 807 | 1094 ± 519 | 1329 ± 716 |
| RAP | 2097 ± 676 | 1067 ± 314 | 1757 ± 573 |
| ROSE-S, k = 3 | **2592 ± 605** | 1314 ± 498 | **2106 ± 676** |
| ROSE, k = 3 | 2522 ± 363 | **1388 ± 666** | 2036 ± 367 |

p-values (no disturbance / noise / adversary):

| | vs Baseline | vs RARL | vs RAP |
|---|---|---|---|
| ROSE-S, k = 3 | 0.317 / 0.405 / 0.152 | 0.027 / 0.349 / 0.024 | 0.104 / 0.196 / 0.229 |
| ROSE, k = 3 | 0.318 / 0.324 / 0.143 | 0.022 / 0.288 / 0.012 | 0.100 / 0.182 / 0.215 |

### Walker2d, PPO, 500 iterations

| Method | No disturbance | Noise 0.5 | Adversary 1.25 N |
|---|---|---|---|
| Baseline | 1217 ± 411 | 849 ± 293 | 989 ± 409 |
| RARL | 1212 ± 487 | 921 ± 342 | 1070 ± 464 |
| RAP | 1237 ± 490 | 811 ± 295 | 1055 ± 453 |
| ROSE-S, k = 3 | **1452 ± 515** | 932 ± 342 | 1314 ± 495 |
| ROSE, k = 3 | 1432 ± 564 | **963 ± 369** | **1321 ± 591** |

p-values (no disturbance / noise / adversary):

| | vs Baseline | vs RARL | vs RAP |
|---|---|---|---|
| ROSE-S, k = 3 | 0.271 / 0.569 / 0.127 | 0.292 / 0.945 / 0.262 | 0.348 / 0.408 / 0.236 |
| ROSE, k = 3 | 0.343 / 0.454 / 0.161 | 0.360 / 0.793 / 0.306 | 0.416 / 0.323 / 0.268 |

### RAP (original), TRPO

| Task | No disturbance | Noise 0.5 | Adversary |
|---|---|---|---|
| InvertedPendulum, 100 iterations | 908 ± 291 | 405 ± 319 | 721 ± 450 |
| Hopper, 500 iterations | 2281 ± 717 | 2194 ± 240 | 1768 ± 593 |
| Walker2d, 500 iterations | 1140 ± 424 | 938 ± 294 | 989 ± 350 |

### Changed mass and friction, TRPO, 500 iterations

| Method | Hopper | Walker2d |
|---|---|---|
| Baseline | 1211 ± 391 | 948 ± 486 |
| RARL | 1328 ± 529 | 968 ± 503 |
| RAP | 1371 ± 369 | 1078 ± 589 |
| RAP (original) | 1336 ± 182 | 1129 ± 374 |
| ROSE-S, k = 3 | 1263 ± 453 | 981 ± 483 |
| ROSE-S, k = 5 | **1405 ± 440** | **1201 ± 608** |
| ROSE, k = 3 | 1329 ± 325 | 1134 ± 490 |
| ROSE, k = 5 | 1398 ± 392 | 1134 ± 576 |

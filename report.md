# Generalization Gap in Machine-Learning Network Intrusion Detection

**Arya Pravin Joshi and Aditya More**, University at Buffalo · EAS 510 Basics of AI, Fall 2026, Project 2 (final report) · December 7, 2026 · Repository: <https://github.com/GitNinja4988/Project_NIDS>

## 1 Abstract

Machine-learning network intrusion detection systems (NIDS) are claimed to be able to detect more than 99% of attacks on CIC-IDS2017, but such numbers are usually obtained from random splits with the same days, hosts and attack campaigns. This project explores the extent to which that performance stands under stricter requirements for measurement, based on CIC-IDS2017 [1] and UNSW-NB15 [2]. A logistic regression model is taken as the baseline and the comparison is made with random forest, HistGradientBoosting, a benign-only Isolation Forest and a hybrid that reverts to the anomaly score, at a constant 1% false positive rate (FPR). On CIC-IDS2017, the recall from the random split is 1.000 for the tree ensembles, while it is about 0.38 when training on Monday to Wednesday and testing on Friday. In leave-one-attack-family-out (LOFO), where the held-out attack family is not trained on, the held-out family is detected at a mean of 0.44 (random forest) and 0.41 (HistGradientBoosting). There are only a few port scans (0.016) and botnet flows (0.001) that are caught. The gap for UNSW-NB15 is smaller (0.675 mean held-out recall for HistGradientBoosting). Unseen attacks are not detected by the Isolation Forest, and the hybrid becomes the supervised model virtually all the time. With port columns kept, the CIC Friday recall rises from 0.38 to 0.56, mainly due to shortcut learning on DDoS. Transfer between the two datasets fails in both directions.

## 2 Introduction

### 2.1 Problem and Motivation

An intrusion detector based on flows will generate an alert when a network flow appears suspicious, and published results on CIC-IDS2017 are often above 99%. Any deployed detector will however see traffic recorded after its training data, including types of attacks that were not observed in training; when the high score is brought about by a random combination of flows from the same campaign, it does not tell us much about deployment. All alerts also need to be checked by an analyst, so a low false positive rate is more important than accuracy.

### 2.2 Scope and Question

The question of interest is: **how much does detection performance at a given 1% false positive rate drop when flow-based NIDS models are tested on deployment-like splits (a later day, an unseen attack family, the official dataset partition or a different dataset) rather than a random split, and which design choices affect the difference?** The scope is binary classification of individual flows on two public datasets using five detectors, three seeds and controlled variations: an anomaly-detection alternative, a hybrid detector, a port-feature ablation, a check of a corrected version of CIC-IDS2017, validation-only tuning and a cross-dataset test.

## 3 Background and Related Work

### 3.1 Flow Datasets and Known Problems

CIC-IDS2017 [1] was recorded in a testbed over five working days with a new set of attacks on each day, and is released as CICFlowMeter features. UNSW-NB15 [2] was built with the IXIA PerfectStorm tool and is provided with an official training and testing partition. Engelen et al. [3] identified labelling errors and flow-construction errors in CIC-IDS2017 and published a fixed version, which Liu et al. [8] extended. Some of the typical machine learning pitfalls in security, as discussed by Arp et al. [4], include sampling bias, data snooping and spurious correlations, and Sommer and Paxson [5] argued that anomaly-based intrusion detection is difficult because of the low frequency of attacks, high variability of benign traffic and high cost of errors.

### 3.2 Our Contribution

A leakage-checked comparison of the same models run under five protocols on two datasets at a single alert budget is provided, along with a discussion of missed attacks and the reasons. The standard machine learning estimators in scikit-learn [7] are used, such as Isolation Forest [6].

## 4 Data

### 4.1 Sources and Permissions

CIC-IDS2017 [1] is the MachineLearningCSV release of the Canadian Institute for Cybersecurity (CIC). UNSW-NB15 is the official training and testing CSV pair from the authors [2] (MD5 verified) and the fixed version of CIC-IDS2017 [3], [8] can be downloaded from the authors' public site. All three are publicly available research datasets that must be cited upon use; only a small sample of them is redistributed in the repository.

### 4.2 Observations, Features and Target

Each observation is one bidirectional network flow. CIC-IDS2017 contains 78 numeric flow features such as packet counts, byte counts, inter-arrival times, flag counts and window sizes, and UNSW-NB15 has 42 features, including three categorical ones (`proto`, `service`, `state`). This is a binary target: 0 for benign and 1 for attack. An attack label is also given and it is mapped to a family (such as `DoS Hulk` to `dos` and `Bot` to `botnet`) which is used for stratification, LOFO and per-family analysis but never as a feature. Any identifier column (flow ID, IP addresses, timestamps) is always removed. By default, port columns are removed, since a destination port can identify an attack campaign rather than the attack behaviour (Section 6.4).

### 4.3 Cleaning and Sample Sizes

Infinite values are treated as missing (2,867 CIC rows) and are later imputed with medians (calculated using the training data only). Duplicate rows (308,381 in CIC-IDS2017 and 94,928 in UNSW-NB15) and label-conflicting rows (1,396 and 11,506) were removed, reducing CIC-IDS2017 from 2,830,743 to 2,520,966 rows and UNSW-NB15 from 257,673 to 151,239 rows. The clean CIC-IDS2017 data has 2,095,786 benign flows and 425,180 attack flows in eight families: DoS 193,617, DDoS 128,013, port scan 90,255, brute force 9,152, web attack 2,143, botnet 1,953, infiltration 36 and Heartbleed 11. Clean UNSW-NB15 contains 85,308 benign flows and nine attack families, from exploits (25,451) to worms (159), with 98,956 rows in the official training file and 52,283 rows in the testing file.

### 4.4 Bundled Sample

There are 40,000 CIC-IDS2017 flows and 10,000 UNSW-NB15 flows in the repository under `data/sample/` (a stratified sample). The sample is provided to show that the full pipeline runs; all conclusions in this report were made based on the full data.

### 4.5 Limitations and Biases

Both datasets are generated with scripted testbed attacks, so the benign traffic is not as varied as in an actual network. The distribution of families in CIC-IDS2017 is very skewed (11 Heartbleed flows as opposed to 193,617 DoS flows) and there are some mislabelling issues [3] as well.

## 5 Methodology

### 5.1 Baseline and Comparison Models

Class-weighted logistic regression, a simple linear model that is easy to interpret, is the baseline. Tree ensembles are the most frequently reported models for tabular flow data because they perform well on it, so the comparisons are a random forest (100 trees, max depth 20) and HistGradientBoosting (learning rate 0.1, 15 leaves, early stopping on 10% of the training rows), both class-weighted. To determine whether unseen attacks can be detected in the absence of labels, an Isolation Forest [6] trained on benign training flows only is used (100 trees, 1,024 samples per tree). The hybrid detector uses the HistGradientBoosting probability when it is far from 0.5 (by at least τ), and otherwise takes the larger of that probability and the Isolation Forest rank among the benign training scores. The margin τ is selected from {0, 0.1, ..., 0.5} using the validation data, and τ = 0 corresponds to the plain supervised model.

### 5.2 Preprocessing

Each model is a scikit-learn pipeline, which means that preprocessing is only ever fitted on the training rows of each split. Numeric features are median-imputed, and for logistic regression they are further transformed using the signed log, sign(x)·log(1+|x|), and standardised, as flow features are heavy-tailed. UNSW categorical features are one-hot encoded and rare categories are merged into a single category.

### 5.3 Evaluation Protocols

The same models and seeds (0, 1, 2) are used for five protocols. The **random split** (70/15/15), stratified by family, is the best-case benchmark. The **CIC time split** trains on Monday to Wednesday (1,527,133 flows), validates on Thursday (365,731) and tests on Friday (565,133); botnet, DDoS and port scan only occur on Friday. The **UNSW official split** trains on the authors' training file, with 15% of it reserved for validation, and tests on the authors' testing file. In **LOFO**, a single attack family is entirely eliminated from training and validation. The rest of the data is partitioned 70/15/15 and all the flows of the removed family are included in the test set; this is run on six CIC families and all nine UNSW families (Heartbleed and infiltration are too small). The **cross-dataset** test trains on one dataset and tests on all of the other, with twelve features shared by the two datasets after conversion to the same units.

### 5.4 Metrics and Threshold

The primary metric is recall at 1% FPR. The alert threshold is the score that flags 1% of the benign validation flows. This is then applied unchanged to the test set, so the test FPR may not equal 1% and is reported separately. AUROC (threshold-free ranking quality) is also reported and, for LOFO, the recall on the held-out family.

### 5.5 Leakage Safeguards

Identifier and port columns are dropped. As dropping columns can create new duplicate rows, validation or test rows that are identical to a training row are deleted per split (e.g., 53,306 test rows in the CIC random split, seed 0). A leakage check before every fit stops the run on any train/test or train/validation overlap, identifier or metadata column, held-out family in training, or wrong day order. Once the code has been fitted, it verifies that each preprocessing step saw exactly the training rows (or only the benign training rows for Isolation Forest). Thresholds and τ are calculated using only the validation data.

### 5.6 Tuning and Configuration

Hyperparameters were selected through a grid search (`src/tune.py`) on random-split validation data, using validation AUPRC (Section 6.8).

## 6 Results

### 6.1 Random Split versus Stricter Splits

**Table 1.** Recall at 1% FPR (AUROC in parentheses); higher values are better. LOFO rows give the recall on the held-out family, averaged over families. Last row: CIC time split with ports kept.

| Dataset / protocol | Log. regr. | Random forest | HistGrad. Boost. | Isol. Forest | Hybrid |
|---|---:|---:|---:|---:|---:|
| CIC random | 0.894 (0.994) | 1.000 (1.000) | 1.000 (1.000) | 0.019 (0.929) | 1.000 (1.000) |
| CIC time (test = Friday) | 0.373 (0.831) | 0.382 (0.909) | 0.381 (0.922) | 0.042 (0.837) | 0.381 (0.922) |
| CIC LOFO (held-out family) | 0.097 | 0.442 | 0.407 | 0.007 | 0.407 |
| UNSW random | 0.492 (0.960) | 0.757 (0.981) | 0.754 (0.980) | 0.035 (0.693) | 0.754 (0.980) |
| UNSW official split | 0.558 (0.930) | 0.777 (0.964) | 0.807 (0.968) | 0.068 (0.711) | 0.807 (0.968) |
| UNSW LOFO (held-out family) | 0.301 | 0.563 | 0.675 | 0.035 | 0.675 |
| CIC time, ports kept | 0.459 | 0.543 | 0.555 | | |

The tree ensembles have almost perfect detection on the random split of CIC-IDS2017, in agreement with published results. Under the time split, the recall of all three supervised models is 0.37–0.38 and the test FPR is greater than the 1% target (1.7–2.8%) (Figure 1). Despite their random-split recall varying between 0.894 and 1.000, all three models finish with an almost identical recall, hence the drop is not due to the model but to the evaluation. On UNSW-NB15 the official split shows a minor increase in recall, whereas the test FPR is 2.5–4.5% and the AUROC is lower, indicating that the benign traffic in the official test file is different from the benign traffic in the training file.

![Recall at 1% FPR by evaluation protocol](results/full/figures/recall_by_protocol.png)

*Figure 1. Recall at 1% FPR by evaluation protocol (full data, mean over seeds).*

### 6.2 Leave-One-Attack-Family-Out

LOFO is evaluated on a type of attack that was not seen in training (Table 2).

**Table 2.** HistGradientBoosting recall on each family: random split versus the same family held out (LOFO), mean of three seeds.

| CIC family | Random | LOFO | UNSW family | Random | LOFO |
|---|---:|---:|---|---:|---:|
| web attack | 0.994 | 0.935 | worms | 1.000 | 0.996 |
| DDoS | 1.000 | 0.638 | generic | 0.982 | 0.958 |
| DoS | 1.000 | 0.604 | backdoor | 0.893 | 0.875 |
| brute force | 1.000 | 0.249 | DoS | 0.887 | 0.874 |
| port scan | 0.995 | 0.016 | exploits | 0.928 | 0.846 |
| botnet | 0.984 | 0.001 | shellcode | 0.793 | 0.759 |
| | | | reconnaissance | 0.976 | 0.535 |
| | | | analysis | 0.172 | 0.135 |
| | | | fuzzers | 0.310 | 0.097 |

The gap varies between families. Families that resemble another training family transfer well (web attack in CIC; worms, generic and backdoor in UNSW), while port scans and botnet traffic in CIC are nearly entirely missed when their family is not present in training. Random forest has the best performance on CIC DoS (0.898 held out vs. 0.604 with HistGradientBoosting) and HistGradientBoosting is better on most of the UNSW families. Logistic regression generalizes the worst (mean held-out recall of 0.097 on CIC; Figure 2).

![CIC-IDS2017 LOFO heatmap](results/full/figures/lofo_heatmap_cic.png)

*Figure 2. CIC-IDS2017 LOFO: recall on the held-out family by model (full data, mean of three seeds).*

### 6.3 Isolation Forest and the Hybrid Detector

To identify unseen attacks without labels, the benign-only Isolation Forest was tested and it failed: at 1% FPR its recall is 0.019 on the CIC random split, 0.042 on the time split and at best 0.035 on held-out families, though its AUROC (0.84–0.93 on CIC) suggests that attacks are ranked higher than benign flows on average. Many benign flows are as unusual as the attacks, and thus the top 1% of anomaly scores is largely benign. The hybrid chose τ = 0 in all runs on the original datasets, hence it is identical to HistGradientBoosting: the validation data does not contain the unseen family, so falling back on a weak anomaly score never appears to be beneficial.

### 6.4 Port-Feature Ablation

The ablation is performed on each CIC random and time run with the port columns kept (all five models, three seeds). Keeping ports raises Friday recall on the tree models from about 0.38 to 0.54–0.56, mainly due to DDoS, whose flows all target port 80 (DDoS recall 0.643 → 0.934 for HistGradientBoosting), while port scans are still missed (0.015 → 0.029). The time-split AUROC decreases for HistGradientBoosting (0.922 to 0.810) and logistic regression (0.831 to 0.711), and port scans and botnets remain undetected. Ports are thus a campaign shortcut and remain dropped in all the main results (Figure 3).

![Port ablation](results/full/figures/ports_ablation.png)

*Figure 3. Port ablation on CIC-IDS2017: port columns dropped versus kept (full data, mean of three seeds).*

### 6.5 Corrected CIC-IDS2017 Release

We repeated the random and time splits on the corrected release [3], [8] with all models and three seeds. On the random split the tree models remain very close to perfect (1.000) and so does logistic regression (0.989). On the time split, recall is 0.375 for logistic regression and HistGradientBoosting, which is very similar to before, but what is detected changes: DDoS is now detected fully (1.000 vs 0.64 before), and the port scans, which constitute a larger portion of Friday after correction, are still missed (0.001). The time-split gap is thus not caused by labelling errors in the originally issued version.

### 6.6 Error Analysis of Missed Port Scans and Botnets

Port scans and botnets are undetected during the time split (recall at most 0.02 and 0.00) and LOFO for three reasons. First, once ports are removed, 37.7% of the port-scan flows and 10.2% of the botnet flows share the same feature values as at least one benign flow, hence they cannot be separated without ports or context; with ports kept, this share is 0%. Second, port-scan flows are tiny, like regular failed connections (median one forward packet, 0.05 ms, no payload in 50.5% of flows); it is the spread across 1,000 destination ports that makes them a scan, which a single-flow model cannot see. Third, botnet flows are statistically close to benign traffic: their features have a median Kolmogorov-Smirnov distance to benign flows of 0.28 over all features (compared to 0.59 for port scans), and only 6 features have a distance greater than 0.5. Such attacks are not typified by individual flows; they are characterised by behaviour patterns across large numbers of flows (a scan sweep, a command-and-control rhythm).

### 6.7 Cross-Dataset Test

Cross-dataset transfer fails. From CIC-IDS2017 to UNSW-NB15, recall at 1% FPR is at most 0.063 and AUROC is 0.39–0.52. From UNSW-NB15 to CIC-IDS2017, HistGradientBoosting finds 0.443 of attacks at a test FPR of 39.4%, so the validation threshold doesn't work on the new network. The two flow tools calculate the shared features differently and the benign traffic is entirely different.

### 6.8 Validation-Only Tuning

The grid search was executed on the random-split validation set of the CIC sample, and it chose exactly the values in `config.py` for all four models. The same random forest was selected on full UNSW-NB15 validation data, while other settings would have yielded only a minor improvement in validation AUPRC: HistGradientBoosting (learning rate 0.05, 63 leaves) from 0.977 to 0.978 and logistic regression from 0.945 to 0.946 (C = 10). These differences are considerably smaller than the gaps reported in Table 1.

### 6.9 Saved Artifacts

The results of all 375 full-data runs are saved as JSON files in `results/full/runs/`, with `summary*.csv` and `gap_table*.csv` summarising the results, along with tables and figures in `results/full/analysis/` and `results/full/figures/`. `python main.py --full` recreates them after `data/download.py` and `data/clean.py`.

## 7 Discussion

### 7.1 Answering the Question

Random splits significantly overestimate the performance of flow-based NIDS on CIC-IDS2017: recall at 1% FPR decreases from 0.89–1.00 to approximately 0.38 when tested on a later day, and to an average of only 0.10–0.44 when an attack family is unseen. On UNSW-NB15 the official split alters the false positive rate as opposed to recall, and LOFO exhibits a smaller yet still family-dependent gap (reconnaissance 0.976 to 0.535, fuzzers 0.310 to 0.097). Which attack is new is more important in determining the size of the gap than which model is applied: the tree ensembles performed better than logistic regression in all protocols, although no model could detect port scans or botnets once they are unseen. Port features inflate scores with shortcuts and repairing the CIC labels alters which attacks are missed but not the overall gap.

### 7.2 Errors, Failures and Trade-offs

Two efforts to make improvements failed. The Isolation Forest performed poorly with the 1% alert budget and the validation-selected hybrid hardly ever used it; this is the cost of honest selection, as the unseen family cannot be part of the validation data. The fixed threshold also varies when the test data is shifted (test FPR 1.7–2.8% on the CIC time split and 2.5–4.5% on the UNSW official split), such that an operator would get more alarms than expected.

### 7.3 Limitations of the Results

The findings are not indicative of behaviour in actual networks or with up-to-date attack tools. Per-flow recall is not per-attack detection: alerts may be triggered on some flows in a campaign and not on others. The cross-dataset failure mixes feature mismatch with true distribution shift, and three seeds quantify model and split randomness, rather than variation across networks.

### 7.4 Lessons and Next Steps

The conclusions changed more because of the evaluation design than the type of model used, so a reported NIDS score must declare its split, alert budget, and handling of duplicates and ports. Next steps are features that summarise many flows per host or per time window, perhaps displaying scans and botnet beacons, threshold recalibration on recent benign traffic, and more current captures.

## 8 Conclusion

Flow-based detectors on CIC-IDS2017 perform almost perfectly with random splits, yet with the false positive rate fixed at 1%, recall plummets to about 0.38 on a later day and to 0.41–0.44 on average for an unseen attack family, with virtually no port scans and virtually no botnets detected. In the case of UNSW-NB15, the gap is smaller and family-specific, and the test false positive rate is greater than the target. A benign-only anomaly detector and a validation-selected hybrid were not able to bridge the gap, port features inflated results through shortcuts, corrected labels fail to eliminate the gap, and models do not transfer between datasets. Random-split results should not be used to measure deployment performance.

## 9 References

[1] I. Sharafaldin, A. H. Lashkari, and A. A. Ghorbani, "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization," in *Proc. 4th Int. Conf. Information Systems Security and Privacy (ICISSP)*, 2018, pp. 108–116.

[2] N. Moustafa and J. Slay, "UNSW-NB15: A comprehensive data set for network intrusion detection systems (UNSW-NB15 network data set)," in *Proc. Military Communications and Information Systems Conf. (MilCIS)*, 2015, pp. 1–6.

[3] G. Engelen, V. Rimmer, and W. Joosen, "Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study," in *Proc. IEEE Security and Privacy Workshops (SPW)*, 2021, pp. 7–12.

[4] D. Arp et al., "Dos and Don'ts of Machine Learning in Computer Security," in *Proc. 31st USENIX Security Symposium*, 2022, pp. 3971–3988.

[5] R. Sommer and V. Paxson, "Outside the Closed World: On Using Machine Learning for Network Intrusion Detection," in *Proc. IEEE Symposium on Security and Privacy*, 2010, pp. 305–316.

[6] F. T. Liu, K. M. Ting, and Z.-H. Zhou, "Isolation Forest," in *Proc. 8th IEEE Int. Conf. Data Mining (ICDM)*, 2008, pp. 413–422.

[7] F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.

[8] L. Liu, G. Engelen, T. Lynar, D. Essam, and W. Joosen, "Error Prevalence in NIDS datasets: A Case Study on CIC-IDS-2017 and CSE-CIC-IDS-2018," in *Proc. IEEE Conf. Communications and Network Security (CNS)*, 2022, pp. 254–262.

## 10 Individual Contributions

The data pipeline was managed by **Arya Pravin Joshi**: the downloading of the datasets with MD5 verification, data cleaning, the bundled sample, and the random, time and official splits, leakage checks and metrics. He also added the logistic regression baseline, the smoke test, the single entry point `main.py` and the dashboard server. For the final work he ran the port-feature ablation and the corrected CIC-IDS2017 check, and contributed to the error analysis of missed port scans and botnets.

**Aditya More** ran the random forest and HistGradientBoosting experiments, drafted the analysis tables and figures and created the dashboard charts. For the final work he implemented and ran the leave-one-attack-family-out experiments on both datasets, the benign-only Isolation Forest and the hybrid detector, and shared the error analysis of missed port scans and botnets.

This is a collaborative report and the two authors conducted the validation-only tuning as well as the cross-dataset test.

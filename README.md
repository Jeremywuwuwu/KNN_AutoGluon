# Income Classification: KNN vs AutoGluon AutoML on Census Data

## Overview
A binary classification project predicting whether an individual earns more than $50K per year from US census demographic data, comparing a cross-validated K-Nearest Neighbors classifier against an AutoGluon AutoML ensemble trained on identical splits.

The KNN reached 83.81 percent accuracy. AutoGluon reached 87.38 percent in 44 seconds of training, and the gap between them is concentrated almost entirely in the minority class.

## Dataset
The UCI Adult census dataset: **48,842 records across 15 columns**, reduced to **45,222** after removing rows with missing values (encoded as `?` in the source file).

| Column | Type | Notes |
|---|---|---|
| `age` | Numerical | |
| `workclass` | Categorical | Employment sector |
| `ID` | Identifier | Dropped, no predictive value |
| `education` | Categorical | Dropped, redundant with `education_years` |
| `education_years` | Ordinal | Years of schooling, retained as the education signal |
| `marital_status` | Categorical | |
| `occupation` | Categorical | |
| `relationship` | Categorical | Household role |
| `race` | Categorical | |
| `sex` | Categorical | |
| `capital_gain` | Numerical | |
| `capital_loss` | Numerical | |
| `hours_worked_per_week` | Numerical | |
| `country` | Categorical | Country of origin |
| `income` | Binary | Target: 0 = ≤50K, 1 = >50K |

**Class balance:** 34,014 records at ≤50K against 11,208 at >50K, meaning the positive class is only **24.8 percent** of the data. This imbalance drives most of the difference between the two models.

## Preprocessing

The source file ships without headers, so columns were named on read. From there:

- `?` values replaced with `NaN` and dropped listwise, removing 3,620 rows
- `ID` dropped as a pure identifier, and `education` dropped as redundant: inspecting `education` against `education_years` confirmed a one-to-one mapping, so keeping both would duplicate the same signal
- Target `income` mapped from `<=50K` / `>50K` to 0 / 1
- Seven categorical columns label-encoded to integers
- 75/25 train/test split with `random_state=42`, producing 11,306 test records
- Features standardized with `StandardScaler`, fit on training data only and applied to test

Scaling matters specifically for KNN. The algorithm classifies by Euclidean distance, so an unscaled `capital_gain` ranging into the tens of thousands would overwhelm `hours_worked_per_week` capped near 100. AutoGluon handles its own preprocessing internally and needs no scaling.

## Model 1: K-Nearest Neighbors

K was chosen with 5-fold cross-validation on the training data only, testing every odd value from 1 to 41. **K=19** had the highest cross-validation accuracy (83.78%). The test set was then used once, to score the final model.

![Cross-validation accuracy by K](k_selection.png)

Accuracy is nearly flat from K=15 upward, so the result does not depend much on the exact K.

**Test accuracy: 83.81%**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| ≤50K | 0.87 | 0.92 | 0.89 | 8,456 |
| >50K | 0.71 | 0.60 | 0.65 | 2,850 |
| **Macro avg** | 0.79 | 0.76 | 0.77 | |

![KNN confusion matrix](knn_confusion_matrix.png)

| | Predicted ≤50K | Predicted >50K |
|---|---|---|
| **Actual ≤50K** | 7,776 | 680 |
| **Actual >50K** | 1,150 | 1,700 |

The headline accuracy conceals a lopsided result. Recall on the majority class is 0.92, but recall on the >50K class is only **0.60** — the model misses 1,150 of 2,850 high earners, roughly 40 percent of them. F1 on the minority class sits at 0.65 against 0.89 for the majority.

This is the expected failure mode for distance-based classifiers under class imbalance: with high earners making up a quarter of the data, any given neighborhood of 19 points is likely to be majority ≤50K, so borderline cases get pulled toward the majority label.

## Feature Importance

Absolute correlation between each feature and the target:

| Feature | \|r\| with income |
|---|---|
| education_years | 0.333 |
| relationship | 0.253 |
| age | 0.237 |
| hours_worked_per_week | 0.227 |
| capital_gain | 0.221 |
| sex | 0.216 |
| marital_status | 0.193 |
| capital_loss | 0.149 |
| race | 0.071 |
| occupation | 0.050 |
| country | 0.020 |
| workclass | 0.016 |

Education years leads, followed by relationship status, age, and hours worked. Occupation, country, and workclass sit near zero — but this measure has an important caveat noted in Limitations below.

## Model 2: AutoGluon AutoML

The same train/test split was passed to `TabularPredictor` with `presets='medium_quality'` and a 200 second time limit. AutoGluon trained 12 model families and stacked an ensemble on top, completing in **44 seconds**.

### Leaderboard

| Rank | Model | Test Accuracy |
|---|---|---|
| 1 | CatBoost | **0.8738** |
| 2 | WeightedEnsemble_L2 | 0.8738 |
| 3 | XGBoost | 0.8730 |
| 4 | LightGBM | 0.8723 |
| 5 | LightGBMLarge | 0.8710 |
| 6 | LightGBMXT | 0.8693 |
| 7 | RandomForestEntr | 0.8511 |
| 8 | RandomForestGini | 0.8509 |
| 9 | NeuralNetFastAI | 0.8495 |
| 10 | ExtraTreesGini | 0.8480 |
| 11 | ExtraTreesEntr | 0.8465 |
| 12 | NeuralNetTorch | 0.8457 |

Gradient-boosted trees occupy the top six positions. The weighted ensemble assigned CatBoost a weight of 1.0, meaning it found no combination that beat CatBoost alone — the boosted models were too correlated with each other for ensembling to add value.

Notably, the *worst* AutoGluon model (NeuralNetTorch at 84.57 percent) still edges out the tuned KNN.

**Accuracy: 87.38%**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| ≤50K | 0.89 | 0.95 | 0.92 | 8,456 |
| >50K | 0.81 | 0.65 | 0.72 | 2,850 |
| **Macro avg** | 0.85 | 0.80 | 0.82 | |

![AutoGluon confusion matrix](autogluon_confusion_matrix.png)

| | Predicted ≤50K | Predicted >50K |
|---|---|---|
| **Actual ≤50K** | 8,020 | 436 |
| **Actual >50K** | 991 | 1,859 |

## Model Comparison

| Metric | KNN (K=19) | AutoGluon (CatBoost) | Change |
|---|---|---|---|
| Accuracy | 83.81% | 87.38% | +3.57 pts |
| Precision (>50K) | 0.71 | 0.81 | **+0.10** |
| Recall (>50K) | 0.60 | 0.65 | +0.05 |
| F1 (>50K) | 0.65 | 0.72 | **+0.07** |
| False positives | 680 | 436 | −244 |
| False negatives | 1,150 | 991 | −159 |
| Tuning | 5-fold cross-validation over 21 values of K | Automatic, 44 seconds | |

**Where the improvement actually comes from:** the 3.57 point accuracy gain understates the difference. Precision on the minority class jumps 10 points, meaning AutoGluon's high-earner predictions are substantially more trustworthy — false positives fall by 36 percent while it simultaneously catches 159 more true high earners.

**What did not change:** both models struggle with minority-class recall, at 0.60 and 0.65. Neither reliably identifies high earners, because both were optimized for raw accuracy on a dataset where predicting ≤50K everywhere already scores 75 percent. Switching the evaluation metric to F1 or balanced accuracy, or applying class weights, would likely matter more than switching algorithms.

## Conclusion

An AutoML ensemble outperformed a cross-validated KNN by 3.57 accuracy points on identical data and splits, with the gain concentrated in minority-class precision rather than spread evenly.

The result illustrates two things. First, algorithm choice matters: gradient-boosted trees handle the mixed categorical and numerical feature space of census data far better than distance-based methods, and all six boosted variants beat KNN before any tuning. Second, AutoGluon reached that result in 44 seconds of unattended training without any manual model selection, which is a meaningful argument for using AutoML as a baseline before investing in hand-tuning.

Education years, relationship status, and age emerged as the strongest individual predictors of crossing the $50K threshold.

## Limitations

**Class imbalance was never addressed.** At 24.8 percent positive class, accuracy is a misleading headline metric — a model predicting ≤50K for every record scores 75.2 percent. Both models were optimized for accuracy, which is precisely why both show recall near 0.60 on the class that matters. SMOTE oversampling, class weighting, or threshold adjustment would likely improve minority-class performance more than any further model search.

**Label encoding imposes false ordinality.** Categorical variables such as `occupation`, `country`, and `workclass` were mapped to integers, which implies an ordering that does not exist — encoding Cambodia as 0 and Canada as 1 tells KNN those two are adjacent in feature space. This penalizes KNN specifically, since it computes distances directly on those integers. AutoGluon handles categoricals natively, which is part of why it performs better. One-hot encoding would be the fairer comparison.

**Feature importance measured by linear correlation.** The `corrwith()` approach captures only linear association with a binary target, so it will understate any feature with a non-monotonic or interaction-driven relationship. `occupation` scoring 0.050 almost certainly reflects the arbitrary label encoding rather than genuine irrelevance. AutoGluon's built-in `feature_importance()` method, which uses permutation importance, would give a more trustworthy ranking.

**Listwise deletion of 3,620 rows.** Records with missing values were dropped rather than imputed. If missingness correlates with income, this introduces bias.

**Single train/test split.** Both models were evaluated on one 75/25 split with a fixed seed. Cross-validation would give a more stable estimate of the performance gap.

## Methods and Tools
Analysis performed in **Python** using `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, and `autogluon.tabular`.

Techniques applied:
- Headerless CSV ingestion with explicit column naming
- Sentinel value replacement and listwise deletion of missing records
- Redundancy checking between `education` and `education_years` via `drop_duplicates()` before dropping the duplicate signal
- Binary target mapping and `LabelEncoder` transformation of seven categorical features
- Stratified-free 75/25 split via `train_test_split(random_state=42)`
- Feature standardization with `StandardScaler`, fit on train only to prevent leakage
- K-Nearest Neighbors classification, with K chosen by 5-fold cross-validation on the training data
- Evaluation via accuracy, precision, recall, F1, and confusion matrix heatmaps rendered with `seaborn.heatmap()`
- Correlation-based feature ranking with `DataFrame.corrwith()`
- AutoML training with `TabularPredictor(eval_metric='accuracy')` under `medium_quality` presets and a time budget
- Model leaderboard comparison across 12 algorithm families

## Repository Structure

| File | Contents |
|---|---|
| `knn+autogluon.ipynb` | Full pipeline: preprocessing, KNN classifier, and the AutoGluon comparison |
| `adult-all-1.csv` | Source dataset, headerless |

## Reference
Adult (Census Income) Dataset. UCI Machine Learning Repository.

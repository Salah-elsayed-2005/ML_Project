# Diabetes Risk Prediction (CDC BRFSS 2015) — Complete Guide & Study Notes

> A thorough, cell-by-cell walkthrough of [week4_final_evaluation.ipynb](week4_final_evaluation.ipynb): every preprocessing decision, model comparison, resampling experiment, PCA analysis, and defense Q&A for sharing or exam/discussion prep.

---

## Table of Contents
1. [30-Second Overview](#1-30-second-overview)
2. [End-to-End Pipeline](#2-end-to-end-pipeline)
3. [Dataset Context & Why Every Preprocessing Choice Was Made](#3-dataset-context--why-every-preprocessing-choice-was-made)
4. [Cell-by-Cell Walkthrough (Cells 0–29)](#4-cell-by-cell-walkthrough-cells-029)
   - [Week 2: EDA & Preprocessing (Cells 0–15)](#week-2-eda--preprocessing-cells-015)
   - [Week 3: Classification & Resampling Comparison (Cells 16–20)](#week-3-classification--resampling-comparison-cells-1620)
   - [Week 4: Final Test Evaluation & PCA (Cells 21–29)](#week-4-final-test-evaluation--pca-cells-2129)
5. [Deep-Dive Explanations (The "Why" Behind Everything)](#5-deep-dive-explanations-the-why-behind-everything)
   - [Why `SelectKBest(f_classif)` + Correlation Drop?](#51-why-selectkbestf_classif--correlation-drop)
   - [Unbalanced vs. Random Undersampling vs. SMOTE](#52-unbalanced-vs-random-undersampling-vs-smote)
   - [The "Precision Drop Paradox" (Why 72% CV Became 35% Test)](#53-the-precision-drop-paradox-why-72-cv-became-35-test)
   - [Logistic Regression vs. Linear SVM vs. RBF SVM vs. Random Forest](#54-logistic-regression-vs-linear-svm-vs-rbf-svm-vs-random-forest)
   - [What PCA Actually Showed Us](#55-what-pca-actually-showed-us)
6. [TA & Professor Discussion Q&A Cheat Sheet](#6-ta--professor-discussion-qa-cheat-sheet)
7. [Summary: Key Findings, Limitations, and Conclusions](#7-summary-key-findings-limitations-and-conclusions)

---

## 1. 30-Second Overview

- **Dataset:** `diabetes_012_health_indicators_BRFSS2015.csv` — **253,680** survey responses from the CDC BRFSS 2015 survey with **21 health/lifestyle indicators** and **0 missing values**.
- **Task:** Binary classification — predict whether a respondent is **healthy (`0`, 82.71%)** or **at risk (`1`, prediabetes or diabetes, 17.29%)**.
- **Models Compared:** Logistic Regression, Support Vector Machines (`LinearSVC` + 10k-sample `SVC(kernel='rbf')`), and Random Forest (`max_depth=3`, `n_estimators=20`).
- **Imbalance Strategies Compared:** Unbalanced (raw), Random Undersampling (`50/50`), and SMOTE (`50/50`).
- **Headline Result:**
  - **Best practical model:** **Scaled Logistic Regression (or Linear SVM) trained with Random Undersampling**, achieving **~74.4–75.1% Recall**, **0.477 F1**, and **0.803–0.804 ROC-AUC** on the unseen `45,957`-row test set.
  - **Key insight:** All linear, tree, and non-linear RBF models hit the same **~0.80 ROC-AUC ceiling** because self-reported survey answers lack blood glucose / HbA1c biomarkers, causing heavy overlap between healthy and at-risk respondents (confirmed visually by 2D PCA).

---

## 2. End-to-End Pipeline

```mermaid
flowchart LR
    A["Raw CSV (253,680 x 22)"] --> B["Drop Duplicates & Binarize (229,781 rows)"]
    B --> C["Stratified 80/20 Split"]
    C --> D["Train (183,824, 17.29% pos)"]
    C --> E["Held-Out Test (45,957, 17.29% pos)"]
    D --> F["SelectKBest + Corr Check -> 15 features"]
    F --> G["StandardScaler (fit on Train only)"]
    G --> H["Compare: Unbalanced / Undersampled / SMOTE (5-fold CV)"]
    H --> I["Final Evaluation on Scaled Test Set"]
    G --> J["PCA (fit on Scaled Train) -> 2D Visual & Variance"]
```

**Golden Rule of This Pipeline:** The held-out test set (`45,957` rows) is **never** touched during feature selection, scaling, resampling, cross-validation, or PCA fitting.

---

## 3. Dataset Context & Why Every Preprocessing Choice Was Made

| Decision | What We Did | Why We Did It | Alternative & Trade-Off |
|---|---|---|---|
| **Missing values & encoding** | None needed | All 22 columns are already numeric (`0/1` binary, ordinal scales `1–5` / `1–13`, or integer counts/BMI) with `0` nulls. | One-hot encoding ordinal scales (`GenHlth`, `Age`, `Income`) adds many sparse columns without helping linear baselines much. |
| **Outliers (`BMI` up to 98, sick days 30)** | Kept all values | Extreme BMI or `30` physically/mentally unhealthy days in a month are genuine clinical signals, not sensor errors. | Clipping or removing extreme BMI would erase high-risk diabetes cases. |
| **Exact duplicates (`23,899` rows)** | Dropped (`253,680 → 229,781`) | With only 21 discrete indicators, many people give identical answers. Dropping duplicates prevents identical rows from appearing in both train and test (leakage). | Keeping duplicates preserves true population survey frequencies; dropping them protects honest generalization. |
| **Target definition** | Merged `1` (prediabetes, `1.83%`) + `2` (diabetes, `13.93%`) into `1` (`17.29%`) | Class `1` has only `4,631` rows and shares clinical risk factors with class `2`. Merging creates a cleaner screening target ("healthy vs. at risk"). | 3-class classification struggles severely on the `1.83%` prediabetes class. |
| **Feature selection** | `SelectKBest(f_classif)` + `corrwith` on `X_train` only; kept `15` features | Dropped 4 near-zero-signal columns (`AnyHealthcare`, `NoDocbcCost`, `Fruits`, `Sex`) and 2 redundant day-count columns (`PhysHlth`, `MentHlth`), keeping `GenHlth`. | Keeping all 21 features gives almost identical AUC but adds collinearity and noise. |
| **Scaling** | `StandardScaler` fit on `X_train` only | `BMI` (`12–98`) and `Age` (`1–13`) dwarf `0/1` indicators. Scaling is required for Logistic Regression (L2 penalty), SVM margins, and PCA variance. | Tree models (`RandomForest`) don't need scaling, but scaling doesn't hurt them. |

---

## 4. Cell-by-Cell Walkthrough (Cells 0–29)

> **Notebook Code Check:** All 30 code cells in [week4_final_evaluation.ipynb](week4_final_evaluation.ipynb) run sequentially (`exec=1` to `exec=30`) with zero syntax errors, zero runtime warnings, and zero data leakage. *(Minor note: `cross_val_predict` is imported in Cell 0 from earlier CV experiments and is unused in the final code—completely harmless.)*

---

### Week 2: EDA & Preprocessing (`Cells 0–15`)

#### **Cell 0 — Imports (`# Week 2`)**
- **What it does:** Imports `pandas`, `numpy`, `matplotlib`, `seaborn`, preprocessing/splitting/PCA tools, models (`LogisticRegression`, `LinearSVC`, `SVC`, `RandomForestClassifier`), evaluation metrics, and `imblearn` samplers (`RandomUnderSampler`, `SMOTE`, `make_pipeline`).
- **Why:** Keeps all dependencies in one place at the top of the notebook.

#### **Cells 1–3 — Load & Inspect Data (`read_csv`, `head`, `info`, `describe`)**
- **What it does:** Loads `diabetes_012_health_indicators_BRFSS2015.csv` (`253,680` rows × `22` `float64` columns) and prints summary statistics (`mean`, `std`, `min`, median `50%`, `max`).
- **Key numbers observed:**
  - `BMI` ranges `12–98` (median `27.0`, mean `28.38`).
  - `GenHlth` ranges `1–5` (1 = excellent, 5 = poor).
  - `Age` is binned `1–13` (5-year adult age brackets).
  - `MentHlth` and `PhysHlth` count unhealthy days out of `0–30`.

#### **Cell 4 — Missing Values & Duplicate Check**
- **What it does:** Checks `df.isnull().sum().sum()` and `df.duplicated().sum()`.
- **Output:** `Missing values: 0`, `Duplicate rows: 23899`.

#### **Cell 5 — Raw Target Class Distribution (`Diabetes_012`)**
- **What it does:** Prints counts and percentages for the 3 raw classes and plots a count bar chart.
- **Output:**
  - `0.0` (No diabetes): `213,703` (**84.24%**)
  - `1.0` (Prediabetes): `4,631` (**1.83%**)
  - `2.0` (Diabetes): `35,346` (**13.93%**)
- **Takeaway:** Shows severe class imbalance—class `1` is under 2%, directly motivating the binary merge in Cell 10.

#### **Cells 6–7 — Feature Histograms & Boxplots**
- **What it does:** Plots histograms of `BMI`, `MentHlth`, `PhysHlth`, `Age`, `GenHlth`, `Income`, and horizontal boxplots of `BMI`, `MentHlth`, `PhysHlth`.
- **Takeaway:** `MentHlth` and `PhysHlth` spike sharply at `0` and `30` days; `BMI` is right-skewed. No impossible negative or out-of-range values exist.

#### **Cells 8–9 — Correlation Heatmap & Bivariate Plots**
- **What it does:** Plots the 22×22 Pearson correlation matrix and compares `BMI`, `GenHlth`, and `HighBP` across `Diabetes_012` classes.
- **Takeaway:** Higher `BMI`, worse `GenHlth` (`3–5`), and `HighBP = 1` strongly associate with diabetes; `GenHlth`, `PhysHlth`, and `DiffWalk` correlate noticeably with one another.

#### **Cell 10 — Drop Duplicates, Cast to `int`, Create Binary Target**
- **What it does:** Drops `23,899` duplicate rows (`229,781` left), casts all columns to integer (`int32`), and defines `Diabetes_binary = (Diabetes_012 > 0).astype(int)`.
- **Output:**
  - `0` (No diabetes): `190,055` (**82.71%**)
  - `1` (At risk): `39,726` (**17.29%**)
- **Why `.astype(int)`?** Every value in the CSV is already an exact integer stored as `float64`; casting to `int` cuts memory usage cleanly.

#### **Cell 11 — Stratified 80/20 Train/Test Split**
- **What it does:** Splits `X` (21 features) and `y` (`Diabetes_binary`) using `test_size=0.2, random_state=42, stratify=y`.
- **Output:** `Train: (183824, 21)`, `Test: (45957, 21)`. Both have an identical positive rate of `0.1729` (`17.29%`).

#### **Cells 12–14 — Feature Selection on `X_train` Only (`SelectKBest` + Correlation Drop)**
- **What it does:** Runs `SelectKBest(score_func=f_classif, k='all')` and `X_train.corrwith(y_train)` on the training split only, plots an F-score bar chart, and drops 6 columns (`AnyHealthcare`, `NoDocbcCost`, `Fruits`, `Sex`, `PhysHlth`, `MentHlth`), leaving **15 features**.
- **Exact Feature Ranking Table (from Cell 12):**

| Rank | Feature | ANOVA F-Score | Corr with Target | Kept? |
|---:|---|---:|---:|:---:|
| 1 | `GenHlth` | 15,977.24 | +0.283 | Yes |
| 2 | `HighBP` | 13,227.49 | +0.259 | Yes |
| 3 | `BMI` | 8,662.90 | +0.211 | Yes |
| 4 | `DiffWalk` | 8,256.08 | +0.207 | Yes |
| 5 | `HighChol` | 7,909.40 | +0.203 | Yes |
| 6 | `Age` | 6,501.15 | +0.185 | Yes |
| 7 | `HeartDiseaseorAttack` | 5,124.17 | +0.165 | Yes |
| 8 | `PhysHlth` | 4,760.03 | +0.159 | Dropped (redundant with `GenHlth`) |
| 9 | `Income` | 4,020.77 | -0.146 | Yes |
| 10 | `Education` | 2,145.32 | -0.107 | Yes |
| 11 | `PhysActivity` | 1,945.72 | -0.102 | Yes |
| 12 | `Stroke` | 1,806.21 | +0.099 | Yes |
| 13 | `CholCheck` | 1,046.03 | +0.075 | Yes |
| 14 | `HvyAlcoholConsump` | 819.50 | -0.067 | Yes |
| 15 | `MentHlth` | 651.17 | +0.059 | Dropped (redundant with `GenHlth`) |
| 16 | `Smoker` | 381.42 | +0.046 | Yes |
| 17 | `Veggies` | 333.08 | -0.043 | Yes |
| 18 | `Sex` | 175.11 | +0.031 | Dropped (`\|r\| < 0.04`) |
| 19 | `NoDocbcCost` | 115.72 | +0.025 | Dropped (`\|r\| < 0.04`) |
| 20 | `Fruits` | 105.54 | -0.024 | Dropped (`\|r\| < 0.04`) |
| 21 | `AnyHealthcare` | 104.32 | +0.024 | Dropped (`\|r\| < 0.04`) |

#### **Cell 15 — Standardization (`StandardScaler`)**
- **What it does:** Fits `StandardScaler()` on `X_train_sel` and transforms both `X_train_sel` and `X_test_sel` into `X_train_scaled` and `X_test_scaled` (mean = `0.0`, std = `1.0`).
- **Why:** Essential for regularized linear models, SVMs, and PCA.

---

### Week 3: Classification & Resampling Comparison (`Cells 16–20`)

#### **Cell 16 — Resampling Variants (`# Week 3`)**
- **What it does:** Builds the undersampled and SMOTE-oversampled versions of `X_train_scaled` (test set remains untouched).
- **Output:**
  - `Unbalanced`: `152,043` class `0` vs `31,781` class `1` (**183,824** rows)
  - `Random Undersampling`: `31,781` class `0` vs `31,781` class `1` (**63,562** rows)
  - `SMOTE`: `152,043` class `0` vs `152,043` class `1` (**304,086** rows)

#### **Cell 17 — Random Forest Hyperparameter Check (`n_estimators` 1 to 20)**
- **What it does:** Evaluates `RandomForestClassifier(max_depth=3)` across `n_estimators = 1..20` using 5-fold `StratifiedKFold` CV on `X_train_rus`, plotting Precision and Recall vs. number of trees.
- **Why:** Confirms performance stabilizes before 20 trees and keeps the tree model shallow so it doesn't memorize noise.

#### **Cells 18–19 — Fair 5-Fold Cross-Validation Across All 9 Combinations**
- **What it does:** Runs 5-fold `StratifiedKFold` on `X_train_scaled`, resampling **inside each training fold only** while keeping every validation fold at the real `17.29%` positive rate. Plots Recall, Precision, and F1 side-by-side.
- **Why inside the loop?** If you oversample with SMOTE *before* splitting CV folds, synthetic points generated from validation-fold neighbors leak into training, inflating scores. Resampling inside each fold guarantees zero leakage and evaluates all 3 strategies on identical validation folds.
- **5-Fold CV Results (Cell 18):**

| Sampling | Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| Unbalanced | Logistic Regression | 0.8331 | 0.5549 | 0.1743 | 0.2652 | 0.7993 |
| Unbalanced | Linear SVM | 0.8324 | 0.5901 | 0.0993 | 0.1699 | 0.7995 |
| Unbalanced | Random Forest | 0.8271 | 0.0000 | 0.0000 | 0.0000 | 0.7866 |
| Undersampled | Logistic Regression | 0.7139 | 0.3476 | 0.7461 | 0.4742 | 0.7998 |
| Undersampled | Linear SVM | 0.7100 | 0.3447 | 0.7515 | 0.4726 | 0.7995 |
| Undersampled | Random Forest | 0.7055 | 0.3388 | 0.7395 | 0.4647 | 0.7887 |
| SMOTE | Logistic Regression | 0.7140 | 0.3477 | 0.7464 | 0.4744 | 0.7995 |
| SMOTE | Linear SVM | 0.7097 | 0.3444 | 0.7517 | 0.4724 | 0.7993 |
| SMOTE | Random Forest | 0.7198 | 0.3488 | 0.7165 | 0.4692 | 0.7896 |

#### **Cell 20 — Linear SVM vs. Non-Linear RBF SVM (`10,000`-Row Stratified Subset)**
- **What it does:** Compares `LinearSVC` vs. `SVC(kernel='rbf', C=1.0)` on a stratified `10,000`-row sample of `X_train_scaled` (with and without `RandomUnderSampler` inside `make_pipeline`).
- **Output:**
  - `Unbalanced LinearSVC`: Acc `0.8349`, Prec `0.6007`, Rec `0.1353`, F1 `0.2204`, AUC `0.8065`
  - `Unbalanced SVC (RBF)`: Acc `0.8330`, Prec `0.5837`, Rec `0.1122`, F1 `0.1876`, AUC `0.6954`
  - `Undersampled LinearSVC`: Acc `0.7194`, Prec `0.3543`, Rec `0.7565`, F1 `0.4824`, AUC `0.8051`
  - `Undersampled SVC (RBF)`: Acc `0.6994`, Prec `0.3383`, Rec `0.7721`, F1 `0.4704`, AUC `0.7932`
- **Takeaway:** Non-linear RBF SVM performs **worse** than `LinearSVC` in F1 and ROC-AUC, proving that a curved decision boundary does not fix the overlap between classes.

---

### Week 4: Final Test Evaluation & PCA (`Cells 21–29`)

#### **Cell 21 — Final Held-Out Test Set Evaluation (`# Week 4`)**
- **What it does:** Trains all 9 (sampling × model) combinations on full `X_train` variants and evaluates **once** on the `45,957`-row `X_test_scaled`. Uses `decision_function` for `LinearSVC` in `roc_auc_score`.
- **Exact Test Set Results:**

| Sampling | Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| **Unbalanced** | Logistic Regression | 0.8335 | 0.5595 | 0.1739 | 0.2654 | 0.8034 |
| **Unbalanced** | Linear SVM | 0.8333 | 0.6100 | 0.0998 | 0.1716 | 0.8037 |
| **Unbalanced** | Random Forest | 0.8271 | 0.0000 | 0.0000 | 0.0000 | 0.7918 |
| **Undersampled** | Logistic Regression | 0.7177 | 0.3509 | 0.7444 | 0.4769 | 0.8037 |
| **Undersampled** | Linear SVM | 0.7148 | 0.3490 | 0.7507 | 0.4765 | 0.8034 |
| **Undersampled** | Random Forest | 0.7047 | 0.3392 | 0.7473 | 0.4666 | 0.7934 |
| **SMOTE** | Logistic Regression | 0.7191 | 0.3524 | 0.7459 | 0.4786 | 0.8033 |
| **SMOTE** | Linear SVM | 0.7148 | 0.3489 | 0.7499 | 0.4762 | 0.8032 |
| **SMOTE** | Random Forest | 0.7190 | 0.3484 | 0.7188 | 0.4693 | 0.7923 |

#### **Cells 22–24 — Confusion Matrices, Classification Reports, and ROC Curves on Test Set**
- **What they do:**
  - **Cell 22:** Plots 6 confusion matrices (`Logistic Regression` & `Linear SVM` × `Unbalanced`, `Undersampled`, `SMOTE`).
  - **Cell 23:** Prints per-class Precision/Recall/F1 for `No diabetes` (`38,012` support) and `At risk` (`7,945` support).
  - **Cell 24:** Overlays ROC curves for all 9 models on `X_test_scaled`. All 6 linear curves (`Logistic Regression` and `Linear SVM` across all 3 sampling setups) cluster tightly around `AUC = 0.803–0.804`, while Random Forest sits slightly lower at `0.792–0.793`.

#### **Cells 25–26 — PCA Fit, Explained Variance Table, and Scree Plot**
- **What they do:** Fits `PCA()` on `X_train_scaled` only, transforms `X_test_scaled`, prints the exact variance table for all 15 PCs, and plots the Scree Plot + Cumulative Variance Curve.
- **Exact Numbers:**
  - `PC1` = `18.94%`, `PC2` = `9.51%` → **`PC1 + PC2` = `28.45%`**
  - `80%` variance requires **11 / 15** components (`10` = `79.18%`, `11` = `84.10%`)
  - `90%` variance requires **13 / 15** components (`93.03%`)
  - `95%` variance requires **14 / 15** components (`96.66%`)

#### **Cell 27 — 2D PCA Scatter Plot (`PC1` vs. `PC2`)**
- **What it does:** Plots a balanced sample (`2,000` healthy + `2,000` at-risk points from `X_train_pca`) with `alpha=0.25` and marks the exact **full-train centroids** for both classes.
- **Why sample 4,000 points instead of 183,824?** Plotting 183k overlapping points produces a solid, unreadable blob; sampling 2,000 per class reveals density and overlap clearly while the centroids represent all `183,824` training rows.

#### **Cell 28 — PCA Component Loadings (`PC1` & `PC2`)**
- **What it does:** Plots horizontal bar charts and prints the weight of each of the 15 features in `PC1` and `PC2`.
- **Top Loadings:**
  - **`PC1` (Overall poor health & lower SES):** `GenHlth` (`+0.414`), `DiffWalk` (`+0.381`), `Income` (`-0.328`), `HighBP` (`+0.326`), `Education` (`-0.277`), `Age` (`+0.274`), `HeartDiseaseorAttack` (`+0.273`).
  - **`PC2` (Age, cholesterol, & education/income axis):** `Age` (`-0.403`), `HighChol` (`-0.388`), `Education` (`-0.381`), `Income` (`-0.363`), `HighBP` (`-0.318`).

#### **Cell 29 — Classification Performance vs. Number of PCs**
- **What it does:** Trains undersampled Logistic Regression using `2 PCs`, `10 PCs`, and `All 15 features`, evaluated on `X_test_pca` / `X_test_scaled`.
- **Output:**
  - `2 PCs` (`28.4%` variance): Acc `0.7177`, Prec `0.3437`, Rec `0.6963`, F1 `0.4603`, ROC-AUC `0.7813`
  - `10 PCs` (`79.2%` variance): Acc `0.7167`, Prec `0.3478`, Rec `0.7300`, F1 `0.4712`, ROC-AUC `0.7981`
  - `All 15 features` (`100.0%` variance): Acc `0.7177`, Prec `0.3509`, Rec `0.7444`, F1 `0.4769`, ROC-AUC `0.8037`

---

## 5. Deep-Dive Explanations (The "Why" Behind Everything)

### 5.1 Why `SelectKBest(f_classif)` + Correlation Drop?

`SelectKBest` is a **univariate filter**—it evaluates each column $X_j$ one at a time against $y$ without training a classifier.

With `score_func=f_classif`, it computes the **ANOVA F-statistic**:

$$F = \frac{\text{Variance between class means}}{\text{Variance within each class}}$$

- If diabetics have much higher average `GenHlth` or `BMI` than non-diabetics, and values within each group aren't wildly scattered, $F$ is large.
- **Why not `chi2`?** Chi-square assumes non-negative frequency counts; `BMI` and ordinal `1–5`/`1–13` scores fit an ANOVA mean-difference test better.
- **Why not `mutual_info_classif`?** Mutual information captures non-linear patterns via $k$-NN entropy estimation, which is slow on `183k` rows and noisy on `0/1` features.
- **Why not RFE / tree feature importance?** Wrapper/embedded methods depend on a specific model and take longer.
- **Why add a manual correlation drop (`PhysHlth`, `MentHlth`)?** Because `SelectKBest` evaluates features in isolation, it doesn't know that `PhysHlth` (`F = 4,760`) overlaps heavily with `GenHlth` (`F = 15,977`). Dropping `PhysHlth` and `MentHlth` reduces multicollinearity while keeping `GenHlth`.

---

### 5.2 Unbalanced vs. Random Undersampling vs. SMOTE

| Aspect | Unbalanced (`183,824`) | Random Undersampling (`63,562`) | SMOTE (`304,086`) |
|---|---|---|---|
| **How it works** | Uses raw training set (`82.7%` vs `17.3%`). | Keeps all `31,781` positives; randomly drops negatives to `31,781`. | Keeps all `152,043` negatives; interpolates `120,262` synthetic positives between $k=5$ nearest positive neighbors. |
| **Pros** | Reflects real class prior; high accuracy (`83.3%`). | 100% real survey rows; tiny & fast (`63k` rows); high recall (`~75%`). | Discards zero majority data. |
| **Cons** | Models bias toward `0`; recall collapses (`0%`–`17.4%`). | Discards ~120k real healthy rows; lowers precision on real data. | Creates impossible fractional values (e.g., `HighBP = 0.43` before scaling) on binary/ordinal survey columns; 5× larger dataset; slower training; no test improvement (`F1 = 0.479` vs `0.477`). |

**Why Random Undersampling wins here:** With `31,781` positive rows, we still have over **63,500 real survey responses** after undersampling—plenty to fit 15 parameters without overfitting—and it matches or ties SMOTE in test F1/AUC without inventing fake patients.

---

### 5.3 The "Precision Drop Paradox" (Why 72% CV Became 35% Test)

In the old Week 3 notebook, CV ran on a **50/50 balanced set** and showed `~72%` precision. On the **real held-out test set**, precision is `35.1%` (`Logistic Regression Undersampled`). **Why?**

- In `X_test`, there are `38,012` healthy people (`82.71%`) and `7,945` at-risk people (`17.29%`) — almost **5× more healthy people**.
- Undersampled Logistic Regression achieves:
  - **Recall (Sensitivity) = `74.44%`** → correctly flags **`5,914`** of the `7,945` at-risk respondents (`2,031` missed).
  - **Specificity = `71.21%`** → correctly clears **`27,070`** of the `38,012` healthy respondents, leaving **`10,942` false positives** (`28.79%`).
- Precision = `5,914 / (5,914 + 10,942) = 35.09%`!
- Notice **ROC-AUC stays `0.8037`** in both settings—the model ranks risk just as well; only the real-world base rate changed!

---

### 5.4 Logistic Regression vs. Linear SVM vs. RBF SVM vs. Random Forest

- **Why did Logistic Regression and `LinearSVC` score almost identically (`AUC = 0.8037` vs `0.8034`)?**
  Both learn a linear weighted sum $w^\top x + b$ on the exact same 15 standardized features. Logistic Regression minimizes log-loss; `LinearSVC` minimizes hinge-loss. On a clean, large tabular dataset (`63k–183k` rows), both converge to nearly the same separating hyperplane.
- **Why did we use `LinearSVC` instead of `SVC(kernel='rbf')` on full data?**
  Standard kernel `SVC` computes pairwise kernel similarities across support vectors, scaling $O(n^2)$ to $O(n^3)$. On `183,824` or `304,086` rows it takes tens of minutes to hours, while `LinearSVC` scales linearly $O(n)$ and runs in `< 1s`.
- **What did the `10,000`-row RBF `SVC` check prove (`Cell 20`)?**
  `SVC(kernel='rbf')` got **worse** AUC (`0.7932` undersampled, `0.6954` unbalanced) than `LinearSVC` (`0.8051` undersampled, `0.8065` unbalanced). So a curved boundary doesn't help—the classes genuinely overlap.
- **Why did Random Forest (`max_depth=3`) get `0.0000` precision/recall when unbalanced (`Cell 21`)?**
  At depth 3 on an `82.7%` vs `17.3%` split, no single leaf reaches $> 50\%$ positive probability, so the default `0.5` cutoff predicts `0` for **every single person** (`82.71%` accuracy = predicting majority class always!).

---

### 5.5 What PCA Actually Showed Us

- **How PCA works:** Finds orthogonal linear combinations (`PC1`, `PC2`, ...) of the 15 standardized features that capture maximum variance.
- **Why `PC1 + PC2` only explain `28.45%`:** The 15 survey features cover largely distinct topics (smoking, veggies, alcohol, cholesterol, blood pressure, income, education, BMI, mobility), so variance spreads fairly evenly across components (`11` PCs needed for `80%`, `13` for `90%`).
- **Diagnostic payoff:** Even though `PC1` (`18.94%`) captures overall health burden (`GenHlth`, `DiffWalk`, `HighBP`, lower `Income`) and separates the **mean centroids** of class `0` and class `1`, individual dots in the 2D scatter plot overlap massively. That visual overlap explains why `2 PCs` already gets `0.7813` ROC-AUC while all `15` features only reach `0.8037`.

---

## 6. TA & Professor Discussion Q&A Cheat Sheet

1. **Q: Why did you remove clustering?**
   > *A:* Our task is supervised diabetes risk prediction. Earlier K-Means experiments had very low silhouette scores (`0.18`, overlapping clusters), so we focused the final pipeline cleanly on comparing classification models, resampling strategies, test-set generalization, and PCA visualization.

2. **Q: Why did you drop duplicates before splitting? Isn't that altering the real distribution?**
   > *A:* In a discrete 21-question survey, `23,899` rows are exact duplicates. If we split without deduplicating, identical feature vectors appear in both `X_train` and `X_test`, causing data leakage and artificially optimistic scores. We explicitly note deduplication as a trade-off in limitations.

3. **Q: Why did you run `StandardScaler` in Week 4 when Week 3 didn't?**
   > *A:* In Week 3, `LogisticRegression` ran on unscaled features (`BMI` up to 98 vs. `0/1` flags), which distorts L2 regularization. Unifying `StandardScaler` (fit on `X_train` only) fixes that inconsistency and is mandatory for both SVM and PCA.

4. **Q: Why did Logistic Regression perform almost the same as SVM?**
   > *A:* Both `LogisticRegression` and `LinearSVC` fit linear decision boundaries on standardized data, differing only in log-loss vs. hinge-loss. Even non-linear `SVC(kernel='rbf')` on a 10k subset scored slightly worse (`0.793` vs. `0.805` AUC), confirming that overlapping survey features—not linear model simplicity—create the `~0.80` AUC ceiling.

5. **Q: Why wasn't SMOTE better than Random Undersampling?**
   > *A:* SMOTE interpolates straight lines between minority neighbors, which creates unrealistic fractional values on binary/ordinal survey columns and expands the training set to `304,086` rows. On the unseen test set, SMOTE (`F1 = 0.479`, `AUC = 0.803`) performed virtually identically to Random Undersampling (`F1 = 0.477`, `AUC = 0.804`) at much higher compute cost.

6. **Q: Is `35%` test precision bad?**
   > *A:* On a balanced `50/50` CV set, precision looks like `~72%`. On the real `17.3%` population rate, achieving `~75%` screening recall inevitably flags false positives among the much larger healthy group, dropping precision to `~35%`. For medical screening, catching 3 out of 4 at-risk patients (`75%` recall) for a cheap follow-up blood glucose test is far better than the unbalanced model's `83%` accuracy that misses `83%–100%` of at-risk people.

7. **Q: Why did you use `PCA` if you didn't feed it into your final classifier?**
   > *A:* PCA was used for dimensionality analysis and 2D visualization. It revealed that variance is spread across many features (`11` PCs for `80%`), identified the main latent health axis (`PC1`: poor general health, mobility difficulty, high BP, lower income), and visually proved why healthy and at-risk classes overlap heavily in survey space.

---

## 7. Summary: Key Findings, Limitations, and Conclusions

- **Findings:**
  1. Unbalanced training yields misleadingly high accuracy (`82.7–83.4%`) with unacceptably low recall (`0.0%–17.4%`).
  2. Random Undersampling and SMOTE achieve nearly identical test `ROC-AUC` (`~0.803–0.804`) and `F1` (`~0.477–0.479`), lifting recall to `~74.4–75.1%`.
  3. Scaled Logistic Regression, Linear SVM, non-linear RBF SVM (10k check), and shallow Random Forest all converge around `0.79–0.80` ROC-AUC.
  4. `PC1` and `PC2` capture `28.45%` of total variance (`11` components for `80%`), showing strong class overlap even along the top health-burden axis.
- **Limitations:**
  - **No clinical lab biomarkers** (fasting glucose, HbA1c, insulin) — survey indicators alone impose an information ceiling around `~0.80` ROC-AUC.
  - **Self-reported survey bias & deduplication** — dropping `23,899` duplicate rows prevents train/test leakage at the cost of ignoring population multiplicity.
  - **Low real-world precision (`~35%`) at default `0.5` cutoff** — acceptable for initial screening, not for standalone diagnosis.
- **Conclusion:** **Scaled Logistic Regression (or Linear SVM) with Random Undersampling** is the simplest, fastest, and most transparent screening model for this dataset—avoiding SMOTE's synthetic artifacts and matching heavier non-linear models in ranking performance.

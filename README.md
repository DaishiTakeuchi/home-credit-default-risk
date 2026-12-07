# Home Credit Default Risk: Credit Risk Scoring

[ภาษาไทย](README_th.md) | **English**

Notebooks: [`home_credit_default_risk_en.ipynb`](home_credit_default_risk_en.ipynb) (English) | [`home_credit_default_risk.ipynb`](home_credit_default_risk.ipynb) (Thai)

A portfolio project to practice classification on imbalanced data. It uses the Kaggle *Home Credit Default Risk* competition data. The task is to predict whether each loan applicant will have repayment problems.

**Summary:** A HistGradientBoosting model using four tables (applications, credit bureau history, previous applications, instalment payments) reaches **ROC-AUC 0.772 and PR-AUC 0.259** in 5-fold cross-validation, versus 0.757 and 0.241 with the application table alone. The improvement passes a bootstrap test (95% interval entirely above zero). I also chose an approval cut-off from assumed business costs, checked calibration, and explained the model with SHAP.

---

## 1. Problem

- Predict `TARGET` (1 = payment difficulties, 0 = repaid normally) for each loan applicant.
- The output is a risk score (probability of default) that a lender could use to approve, decline, or set terms. This use case is my own framing, not Home Credit's actual task.

## 2. Data

Data comes from the Kaggle competition *Home Credit Default Risk*. I do not redistribute it: you need a Kaggle account, accept the competition rules, and download it yourself.

| Table | One row is | Size | Customers with no history |
|---|---|---|---|
| `application_train` | one application (main table) | 307,511 rows, 122 columns | none |
| `bureau` | one loan from another institution | 1,716,428 rows | 44,020 (14.3%) |
| `previous_application` | one earlier application with Home Credit | 1,670,214 rows, 37 columns | 16,454 (5.4%) |
| `installments_payments` | one instalment | 13,605,401 rows (5 columns read) | 15,868 (5.2%) |

Main table facts:

| Item | Value |
|---|---|
| `TARGET = 1` | 24,825 rows (8.07%) |
| `TARGET = 0` | 282,686 rows (91.93%) |
| Columns with missing values | 67 of 122 (up to about 70%, mostly housing data) |
| Column types | numeric 106 (float 65, int 41), text 16 |

Only about 1 in 12 applicants defaults, so the metrics must be chosen with that in mind.

## 3. Method

### 3.1 Application table only (Steps 1 to 8)

1. **Accuracy is misleading.** Predicting "repaid" for everyone gives accuracy 0.9193 but recall 0 for defaulters. I use ROC-AUC and PR-AUC as the main metrics, compared against the random-guess baseline (ROC-AUC 0.5, PR-AUC 0.081).
2. **Anomalies and missing values**
   - `DAYS_EMPLOYED = 365243` (equal to 1,000 years, impossible) appears in 55,374 rows (18.0%). I set it to missing and added a flag `DAYS_EMPLOYED_ANOM`, because this group has a 5.4% default rate versus 8.66% for the rest. Dropping them would lose almost 1 in 5 rows and this signal.
   - `CODE_GENDER = XNA` (4 rows) set to missing.
   - The maximum income is 117 million, far above the second highest but plausible, so I kept it. Tree models are insensitive to extreme values; Logistic Regression uses `log1p` on money columns.
3. **Categorical columns.** Logistic Regression uses one-hot encoding (labels 1, 2, 3 would imply a false order). Tree models use the `category` dtype directly.
4. **Logistic Regression baseline.** Stratified 80/20 train/validation split. Pipeline: median imputation, `StandardScaler`, one-hot, then `LogisticRegression(class_weight="balanced")`. Everything is learned from the training set only, so nothing leaks from validation.
5. **HistGradientBoostingClassifier** with missing values and categories handled natively: `learning_rate=0.05`, `max_iter=500`, `max_leaf_nodes=15`, `min_samples_leaf=100`, `early_stopping=True`. Same train/validation rows as Logistic.
6. **Stratified 5-fold cross-validation**, using the same folds for every model in the project (`random_state=0`).

### 3.2 Features from three more tables (Step 9)

A customer has many rows in these tables, so I aggregate to one row per customer with `groupby`, then left-join to the application table on `SK_ID_CURR`. An `assert` checks that the row count stays at 307,511. Customers without history get missing values, except count columns which are set to 0. All features are built from the customer's own history; no `TARGET` information is used.

| Table | Features created |
|---|---|
| `bureau` (9) | number of loans, share still active, most recent and oldest loan dates, max days overdue, total credit, total debt, total overdue amount, debt-to-credit ratio |
| `previous_application` (9) | number of past applications, approved and refused shares, refusal count, mean amount requested and granted, latest decision date, mean number of instalments, granted-to-requested ratio |
| `installments_payments` (6) | number of instalments, mean and max days late (early payments count as 0), share of late instalments, share of underpaid instalments, total underpaid amount |

The final table has 147 columns (145 used as features).

### 3.3 Rule for keeping a change (Step 10)

I set the rule before experimenting: keep a change only if the 95% interval of the AUC difference (new minus old) is entirely above zero. I collected out-of-fold predictions (every customer scored by a model that never saw them), then ran 1,000 bootstrap rounds, resampling 307,511 customers with replacement and recomputing the difference each round.

### 3.4 Choosing the approval cut-off from costs (Step 11)

The model outputs a probability, but a lender must approve or decline. I assume costs (arbitrary units, not real money): approving a defaulter costs `c_fn`, declining a good customer costs 1. The theoretical rule is to decline when p is at least 1 / (1 + c_fn). I scanned thresholds from 0.01 to 0.495 to find the one with minimum total cost, and compared against not using the model (approve everyone or decline everyone, whichever is cheaper). I tried cost ratios 5:1, 10:1 and 20:1.

### 3.5 Explaining the model (Step 12)

SHAP (permutation explainer) on 500 random customers (100 reference customers) using a model trained on all data. Values are in probability points (for example +0.05 raises risk by 5 points).

## 4. Results

### 4.1 5-fold cross-validation (main result)

| Model | ROC-AUC (mean) | PR-AUC (mean) |
|---|---|---|
| Random guess | 0.500 | 0.081 |
| Logistic Regression (one table) | 0.7473 ± 0.0039 | 0.2223 ± 0.0044 |
| HistGradientBoosting (one table) | 0.7568 ± 0.0031 | 0.2411 ± 0.0019 |
| + bureau | 0.7606 | 0.2476 |
| + bureau + previous_application | 0.7674 | 0.2554 |
| + bureau + previous_application + installments | **0.7717** | **0.2592** |

HistGradientBoosting beat Logistic in all 5 folds (mean ROC-AUC +0.0095, PR-AUC +0.0188). Adding the tables raised ROC-AUC by +0.0149 and PR-AUC by +0.0181 over the single-table model, winning every fold (ROC +0.0137 to +0.0166, PR +0.0155 to +0.0222). I did not re-run Logistic on the new features, so Logistic and the final model are not compared on equal footing.

### 4.2 Bootstrap test (three-table features vs single-table model)

| Metric | Mean difference | 95% interval | Entirely above zero |
|---|---|---|---|
| ROC-AUC | +0.0149 | [+0.0136, +0.0161] | yes |
| PR-AUC | +0.0184 | [+0.0163, +0.0205] | yes |

Under the rule I set, the three-table features are kept.

### 4.3 Calibration

The mean predicted score is 0.0805 versus an actual default rate of 0.0807. Splitting customers into 10 groups by score:

| Group (low to high) | Model says | Actual default rate |
|---|---|---|
| 1 | 0.0145 | 0.0105 |
| 2 | 0.0219 | 0.0185 |
| 3 | 0.0285 | 0.0239 |
| 4 | 0.0361 | 0.0339 |
| 5 | 0.0452 | 0.0439 |
| 6 | 0.0572 | 0.0565 |
| 7 | 0.0739 | 0.0770 |
| 8 | 0.0995 | 0.1067 |
| 9 | 0.1454 | 0.1522 |
| 10 | 0.2830 | 0.2843 |

The largest gap is about 0.007. The model slightly over-estimates low-risk groups and under-estimates medium-risk groups. The top group actually defaults about 28% of the time and the bottom group about 1%.

### 4.4 Cost-based approval cut-off

| Cost ratio (approve a defaulter : decline a good customer) | Theoretical threshold | Threshold with minimum cost | Defaulters approved | Good customers declined | Cost reduction vs no model |
|---|---|---|---|---|---|
| 5 : 1 | 0.167 | 0.160 | 14,725 | 28,567 | 17.7% |
| 10 : 1 | 0.091 | 0.085 | 8,167 | 75,164 | 36.8% |
| 20 : 1 | 0.048 | 0.050 | 3,934 | 134,471 | 24.6% |

The data-driven thresholds are close to the formula in every row, consistent with the calibration result. The best cut-off moves a lot with the assumed cost; a real lender's costs must come from business data.

### 4.5 What the model uses (SHAP)

| Rank | Feature | Mean importance (probability points) | Table |
|---|---|---|---|
| 1 | `EXT_SOURCE_3` | 0.0240 | application |
| 2 | `EXT_SOURCE_2` | 0.0238 | application |
| 3 | `EXT_SOURCE_1` | 0.0100 | application |
| 4 | `AMT_GOODS_PRICE` | 0.0095 | application |
| 5 | `AMT_CREDIT` | 0.0085 | application |
| 6 | `INST_LATE_SHARE` | 0.0075 | instalments |
| 7 | `PREV_CNT_PAYMENT_MEAN` | 0.0071 | previous applications |
| 8 | `DAYS_EMPLOYED` | 0.0070 | application |
| 9 | `CODE_GENDER` | 0.0068 | application |
| 10 | `BUR_DEBT_RATIO` | 0.0063 | bureau |

Share of total influence by table: application 72.5%, previous applications 11.2%, bureau 8.5%, instalments 7.8%.

Example: the highest-risk customer in the sample scores 0.617 against a base score of 0.086, driven mostly by `EXT_SOURCE_3` (+0.195) and `EXT_SOURCE_2` (+0.180), then `PREV_REFUSED_SHARE` (+0.037), `AMT_CREDIT` (+0.032) and `BUR_DEBT_RATIO` (+0.030). `OWN_CAR_AGE` lowers the risk (-0.033).

The SHAP step takes about 13 minutes on my machine. Because it samples, re-running may change the third or fourth decimal, but the main ranking stays the same.

## 5. Limitations

- **No separate test set.** Kaggle's test file has no labels, so every number comes from cross-validation or out-of-fold scores on the same data.
- **The bootstrap only covers customer sampling,** not variation from model training (for example a different seed). I also added tables one at a time while watching results (every table I tried was kept; none were dropped), so confidence is lower than for a fully pre-planned test.
- **HistGradientBoosting is not tuned,** and was not re-tuned after adding features.
- **The features from the other tables are simple** (counts, means, maxima, shares). I did not use loan types, time windows or monthly history, and did not use the competition's other tables (`bureau_balance`, `POS_CASH_balance`, `credit_card_balance`).
- **The costs in section 4.4 are my own assumptions,** and I chose the cut-off and evaluated it on the same data, so the numbers may be slightly optimistic (though the chosen thresholds are close to the formula, which does not look at the data).
- **SHAP uses 500 sample customers,** so it is an estimate, not a value over all 307,511, and it shows what the model uses, not what causes default.
- **The model uses `CODE_GENDER`** (rank 9 by importance). In real lending, using gender is often restricted by law and raises fairness concerns. I have not checked this or assessed fairness across customer groups.
- Not production-ready. For learning only.

## 6. How to re-run

1. Create a Kaggle account, open the *Home Credit Default Risk* competition, accept the rules, and download `application_train.csv`, `bureau.csv`, `previous_application.csv` and `installments_payments.csv` into the same folder as the notebook.
2. Keep data and saved files out of Git via `.gitignore`: `*.csv`, `*.pkl`, `*.npy`.
3. Install: `pip install pandas numpy scikit-learn matplotlib shap`
4. Run `home_credit_default_risk.ipynb` from the first cell in order (every step is explained in the notebook). The instalments table has 13.6 million rows and needs several GB of RAM; cross-validation and SHAP take several minutes per cell.

## Data credit

Data from the Kaggle competition *Home Credit Default Risk*, used under the competition rules and not redistributed.

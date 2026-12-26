# Credit Risk & Default Prediction

Predicting which borrowers will default, using Logistic Regression and Random Forest on a 150,000-row credit history dataset.

## Problem
Lenders lose money when borrowers default, so predicting default risk helps them decide who to approve, decline, or price higher.

The challenge: only about **7% of borrowers default**. With this kind of class imbalance, accuracy is misleading. A model that predicts "no default" for everyone is 93% accurate but catches zero defaulters.

## Data
"Give Me Some Credit" dataset from Kaggle: 150,000 borrowers with income, debt, credit utilization, and payment history.
[Dataset on Kaggle](https://www.kaggle.com/c/GiveMeSomeCredit)

## Approach
1. **Cleaning:** handled missing values in `MonthlyIncome` and `NumberOfDependents`
2. **Outliers:** clipped extreme values in `MonthlyIncome`, `DebtRatio`, and `RevolvingUtilizationOfUnsecuredLines` at the 99th percentile
3. **Exploration:** compared defaulters and non-defaulters on age, income, credit utilization, and payment history
4. **Stratified train/test split** to keep the 7% default rate in both sets
5. **Three models compared:**
   - Baseline Logistic Regression (no adjustment for imbalance)
   - Rebalanced Logistic Regression (`class_weight='balanced'`)
   - Random Forest (balanced)

## Results
| Model | Accuracy | Recall (defaults caught) | ROC-AUC |
|---|---:|---:|---:|
| Baseline Logistic Regression | 93.5% | 5.6% | 0.81 |
| **Rebalanced Logistic Regression** | 76.1% | **75%** | **0.83** |
| Random Forest (balanced) | 93.6% | 15% | — |

## Why I chose the rebalanced Logistic Regression
For a lender, missing a real defaulter (a false negative) costs far more than flagging a safe borrower for review (a false positive). The baseline model and Random Forest look accurate but miss most real defaulters.

The rebalanced model gives up some accuracy but catches **75% of defaulters**, compared with 6% for the baseline and 15% for Random Forest. Late payment history and credit utilization were the strongest signals of default.

## Impact
Choosing the metric that matches the business problem, not just the highest accuracy, leads to better and more responsible lending decisions.

## Tools
Python (pandas, NumPy, scikit-learn) · seaborn · matplotlib · Jupyter Notebook

## How to run
1. Download `cs-training.csv` from the Kaggle link above
2. Install requirements: `pip install -r requirements.txt`
3. Open `give_me_credit_cleaned.ipynb` and run all cells

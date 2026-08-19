# Titanic Survival Prediction 🚢

A complete end-to-end Machine Learning classification project that predicts whether a
Titanic passenger survived, based on features like class, gender, age, and family size.

## Problem Statement
Given passenger details (age, sex, ticket class, fare, family size, etc.), predict
whether the passenger **survived (1)** or **did not survive (0)** the Titanic disaster.
This is a binary classification problem.

## Dataset
- Source: Titanic dataset (891 passengers, 12 original columns)
- Target column: `Survived`

## Approach
1. **EDA** — Explored survival rate by gender, passenger class, and overall distribution
   (see `eda_overview.png`). Found that gender and class were strongly correlated with survival.
2. **Data Cleaning**
   - Filled missing `Age` with median (robust to outliers)
   - Filled missing `Embarked` with the most frequent port
   - Dropped `Cabin` (77% missing), `Name`, `Ticket`, `PassengerId` (not predictive as-is)
3. **Feature Engineering**
   - Created `FamilySize` = SibSp + Parch + 1
   - Created `IsAlone` flag (traveling alone is a strong survival signal)
   - Encoded `Sex` as binary, one-hot encoded `Embarked`
4. **Modeling**
   - Baseline: Logistic Regression (with feature scaling)
   - Improved: Random Forest Classifier with `GridSearchCV` hyperparameter tuning
     (tuned `n_estimators`, `max_depth`, `min_samples_split`)
5. **Evaluation**
   - Metrics used: Accuracy, Precision, Recall, F1-score, Confusion Matrix
   - Chose these because the classes are moderately imbalanced (~38% survived), so
     accuracy alone isn't fully sufficient — precision/recall matter for judging model quality.

## Results

| Model                | Accuracy |
|-----------------------|----------|
| Logistic Regression   | 80.4%    |
| Random Forest (tuned) | 78.2%    |

**Top predictive features:** `Sex`, `Fare`, `Pclass` — confirming the historical
"women and children first, and first-class passengers had priority" pattern.

## Files
- `titanic_ml_pipeline.py` — full pipeline: load → clean → engineer → train → evaluate
- `titanic.csv` — dataset
- `titanic_model.pkl` — saved trained Random Forest model
- `eda_overview.png` — exploratory data analysis plots
- `confusion_matrix.png` — confusion matrix of final model
- `feature_importance.png` — which features mattered most

## How to Run
```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib
python titanic_ml_pipeline.py
```

## What I'd Improve With More Time
- Try XGBoost / Gradient Boosting for potentially higher accuracy
- Extract title (Mr/Mrs/Miss) from the `Name` column as a feature — often boosts accuracy
- Use cross-validation more extensively to reduce variance in reported accuracy
- Handle class imbalance explicitly (e.g. class weights)

## Interview Talking Points
- **Why Logistic Regression first?** Simple, interpretable baseline before trying complex models.
- **Why Random Forest?** Handles non-linear relationships and feature interactions well, and gives feature importance for free.
- **Why GridSearchCV?** To systematically find the best hyperparameters instead of guessing.
- **Why these evaluation metrics?** Accuracy alone can be misleading on imbalanced data, so precision/recall/F1 give a fuller picture.

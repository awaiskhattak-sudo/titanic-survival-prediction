"""
Titanic Survival Prediction - Full ML Pipeline
================================================
Steps: EDA -> Cleaning -> Feature Engineering -> Modeling -> Evaluation
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # save plots to file instead of showing
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, ConfusionMatrixDisplay
from sklearn.preprocessing import StandardScaler
import joblib

# ---------------------------------------------------------
# STEP 1: Load data
# ---------------------------------------------------------
df = pd.read_csv("titanic.csv")
print("Shape of data:", df.shape)
print(df.head())

# ---------------------------------------------------------
# STEP 2: EDA (Exploratory Data Analysis)
# ---------------------------------------------------------
print("\n--- Missing values ---")
print(df.isnull().sum())

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
sns.countplot(x="Survived", data=df, ax=axes[0])
axes[0].set_title("Survival Count")

sns.barplot(x="Sex", y="Survived", data=df, ax=axes[1])
axes[1].set_title("Survival Rate by Gender")

sns.barplot(x="Pclass", y="Survived", data=df, ax=axes[2])
axes[2].set_title("Survival Rate by Passenger Class")

plt.tight_layout()
plt.savefig("eda_overview.png", dpi=120)
plt.close()
print("Saved eda_overview.png")

# ---------------------------------------------------------
# STEP 3: Data Cleaning
# ---------------------------------------------------------
# Fill missing Age with median (robust to outliers)
df["Age"] = df["Age"].fillna(df["Age"].median())

# Fill missing Embarked with the most common port
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Cabin has too many missing values -> drop it
df = df.drop(columns=["Cabin", "Ticket", "Name", "PassengerId"])

# ---------------------------------------------------------
# STEP 4: Feature Engineering
# ---------------------------------------------------------
# Family size = siblings/spouse + parents/children + self
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

# IsAlone flag - often a strong predictor
df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

# Encode categorical variables
df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
df = pd.get_dummies(df, columns=["Embarked"], drop_first=True)

print("\n--- Data after cleaning & feature engineering ---")
print(df.head())

# ---------------------------------------------------------
# STEP 5: Train/Test split
# ---------------------------------------------------------
X = df.drop(columns=["Survived"])
y = df["Survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale features (helps Logistic Regression converge better)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------------
# STEP 6: Model 1 - Logistic Regression (baseline)
# ---------------------------------------------------------
log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train_scaled, y_train)
log_preds = log_model.predict(X_test_scaled)
log_acc = accuracy_score(y_test, log_preds)
print(f"\nLogistic Regression Accuracy: {log_acc:.4f}")

# ---------------------------------------------------------
# STEP 7: Model 2 - Random Forest (with hyperparameter tuning)
# ---------------------------------------------------------
param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [4, 6, 8, None],
    "min_samples_split": [2, 5],
}
rf = RandomForestClassifier(random_state=42)
grid_search = GridSearchCV(rf, param_grid, cv=5, scoring="accuracy", n_jobs=-1)
grid_search.fit(X_train, y_train)  # tree models don't need scaling

best_rf = grid_search.best_estimator_
rf_preds = best_rf.predict(X_test)
rf_acc = accuracy_score(y_test, rf_preds)

print(f"Best Random Forest params: {grid_search.best_params_}")
print(f"Random Forest Accuracy: {rf_acc:.4f}")

# ---------------------------------------------------------
# STEP 8: Evaluation - pick the winner
# ---------------------------------------------------------
print("\n--- Classification Report (Random Forest) ---")
print(classification_report(y_test, rf_preds))

cm = confusion_matrix(y_test, rf_preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Died", "Survived"])
disp.plot(cmap="Blues")
plt.title("Confusion Matrix - Random Forest")
plt.savefig("confusion_matrix.png", dpi=120)
plt.close()
print("Saved confusion_matrix.png")

# Feature importance plot
importances = pd.Series(best_rf.feature_importances_, index=X.columns).sort_values(ascending=False)
plt.figure(figsize=(8, 5))
sns.barplot(x=importances.values, y=importances.index)
plt.title("Feature Importance - Random Forest")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=120)
plt.close()
print("Saved feature_importance.png")

# ---------------------------------------------------------
# STEP 9: Save the best model for reuse/deployment
# ---------------------------------------------------------
joblib.dump(best_rf, "titanic_model.pkl")
joblib.dump(scaler, "scaler.pkl")  # in case logistic model is used later
print("\nModel saved as titanic_model.pkl")

print("\n=== SUMMARY ===")
print(f"Logistic Regression Accuracy: {log_acc:.4f}")
print(f"Random Forest Accuracy:       {rf_acc:.4f}")
print(f"Top features: {list(importances.index[:3])}")

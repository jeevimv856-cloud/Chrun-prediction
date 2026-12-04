import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

df = pd.read_csv("clean_churn.csv")
X = df.drop(columns=["Churn"])
y = df["Churn"]

# Split columns into numbers and text
num_cols = X.select_dtypes(include="number").columns.tolist()
cat_cols = [c for c in X.columns if c not in num_cols]

# Preparation steps: scale numbers, convert text to 0/1 columns
prep = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])

model = Pipeline([
    ("prep", prep),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
])

# Check the score on unseen data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
model.fit(X_train, y_train)
print("ROC-AUC:", round(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]), 3))

# Train again on all the data for the final app
model.fit(X, y)

# Default values for columns we don't ask about in the app
defaults = {}
for col in X.columns:
    defaults[col] = X[col].median() if col in num_cols else X[col].mode()[0]

options = {c: sorted(X[c].unique().tolist())
           for c in ["Contract", "Internet Type", "Payment Method"]}

joblib.dump({"model": model, "columns": X.columns.tolist(),
             "defaults": defaults, "options": options}, "churn_model.joblib")
print("Saved churn_model.joblib")
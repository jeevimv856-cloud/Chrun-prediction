import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score

df = pd.read_csv("clean_churn.csv")

# 1. Split into inputs (X) and the answer (y)
X = df.drop(columns=["Churn"])
y = df["Churn"]

# 2. Turn text columns into numbers
X = pd.get_dummies(X, drop_first=True)

# 3. Split into training data (80%) and test data (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Scale the numbers (needed for Logistic Regression)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. Model 1: Logistic Regression
log_model = LogisticRegression(max_iter=1000, class_weight="balanced")
log_model.fit(X_train_scaled, y_train)
log_pred = log_model.predict(X_test_scaled)
log_prob = log_model.predict_proba(X_test_scaled)[:, 1]

print("=== Logistic Regression ===")
print(classification_report(y_test, log_pred))
print("ROC-AUC:", round(roc_auc_score(y_test, log_prob), 3))

# 6. Model 2: Random Forest
rf_model = RandomForestClassifier(
    n_estimators=200, class_weight="balanced", random_state=42
)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_prob = rf_model.predict_proba(X_test)[:, 1]

print("=== Random Forest ===")
print(classification_report(y_test, rf_pred))
print("ROC-AUC:", round(roc_auc_score(y_test, rf_prob), 3))

# 7. Top 10 reasons customers leave
importance = pd.Series(rf_model.feature_importances_, index=X.columns)
print("=== Top 10 important features ===")
print(importance.sort_values(ascending=False).head(10))
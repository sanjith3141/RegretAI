import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report

# =========================
# LOAD DATA (same folder)
# =========================
df = pd.read_excel("regret_dataset.xlsx")

# =========================
# BASIC CLEANING
# =========================
df = df.drop_duplicates()
df = df.dropna()

# =========================
# FEATURE ENGINEERING
# =========================
df["price_income_ratio"] = df["price"] / df["income"]
df["price_savings_ratio"] = df["price"] / (df["savings"] + 1000)

# =========================
# FEATURES & TARGET
# =========================
X = df.drop("regret", axis=1)
y = df["regret"]

# =========================
# COLUMN TYPES
# =========================
categorical_cols = ["category"]
numerical_cols = [col for col in X.columns if col not in categorical_cols]

# =========================
# PREPROCESSOR
# =========================
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ("num", StandardScaler(), numerical_cols)
    ]
)

# =========================
# MODEL PIPELINE
# =========================
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42
    ))
])

# =========================
# TRAIN-TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =========================
# TRAIN
# =========================
model.fit(X_train, y_train)

# =========================
# EVALUATION
# =========================
y_pred = model.predict(X_test)

print("\n===== MODEL PERFORMANCE =====")
print(classification_report(y_test, y_pred))

# =========================
# FEATURE IMPORTANCE
# =========================
try:
    feature_names = model.named_steps["preprocessor"].get_feature_names_out()
    importances = model.named_steps["classifier"].feature_importances_

    feat_imp = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values(by="importance", ascending=False)

    print("\n===== TOP FEATURES =====")
    print(feat_imp.head(10))

except:
    print("\nFeature importance not available")

# =========================
# SAVE MODEL (same folder)
# =========================
os.makedirs("saved_model", exist_ok=True)
joblib.dump(model, "saved_model/model.pkl")

print("\n✅ Model trained and saved successfully!")

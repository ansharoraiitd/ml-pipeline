# day3_week3_pipeline.py
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from data_loader import load_adult_income
from preprocessing import clean_columns, handle_missing
from feature_pipeline import FeatureEngineer, build_pipeline

df = load_adult_income()
df = clean_columns(df)
df = handle_missing(df)

X = df.drop(columns=["income"])
y = (df["income"] == ">50K").astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Preview the engineered features directly, before they disappear
# into the encoded pipeline output — worth SEEING what got created
print("=" * 60)
print("PREVIEW: ENGINEERED FEATURES")
print("=" * 60)
engineer = FeatureEngineer()
X_train_engineered = engineer.fit_transform(X_train)
print(X_train_engineered[["age", "age_bracket", "hours-per-week",
                            "education-num", "hours_x_education"]].head(8))

# Define column groups for the ColumnTransformer
numeric_cols = ["age", "education-num", "capital-gain", "capital-loss",
                 "hours-per-week", "hours_x_education"]
cat_cols = X_train_engineered.select_dtypes(include=["object", "category"]).columns
low_card_cols = [c for c in cat_cols if X_train_engineered[c].nunique() < 10]
high_card_cols = [c for c in cat_cols if X_train_engineered[c].nunique() >= 10]

print(f"\nNumeric columns: {numeric_cols}")
print(f"Low-cardinality categoricals: {low_card_cols}")
print(f"High-cardinality categoricals: {high_card_cols}")

pipeline = build_pipeline(low_card_cols, high_card_cols, numeric_cols)

print("\n" + "=" * 60)
print("FULL PIPELINE: FIT + TRANSFORM CHECK")
print("=" * 60)
X_train_final = pipeline.fit_transform(X_train)
print(f"Final feature count after full pipeline: {X_train_final.shape[1]}")

print("\n" + "=" * 60)
print("CROSS-VALIDATION — model attached to the SAME pipeline object")
print("=" * 60)
# The model becomes just one more step, chained onto preprocessing —
# calling cross_val_score on THIS combined pipeline means every
# fold refits feature engineering + encoding + scaling + model,
# correctly, automatically, with zero manual leakage-prevention code
full_model_pipeline = Pipeline(steps=[
    ("feature_engineering", FeatureEngineer()),
    ("preprocessing", pipeline.named_steps["preprocessing"]),
    ("model", RandomForestClassifier(n_estimators=100, random_state=42)),
])

kfold = KFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(full_model_pipeline, X_train, y_train, cv=kfold, scoring="accuracy")
print(f"Cross-validated accuracy: {scores.mean():.4f} ± {scores.std():.4f}")

# Compare against the SAME model with NO engineered features, to
# confirm the engineering actually helped rather than assuming it did
print("\n" + "=" * 60)
print("BASELINE CHECK: same model, WITHOUT engineered features")
print("=" * 60)
raw_numeric = ["age", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
raw_cat = X_train.select_dtypes(include=["object"]).columns
raw_low_card = [c for c in raw_cat if X_train[c].nunique() < 10]
raw_high_card = [c for c in raw_cat if X_train[c].nunique() >= 10]

baseline_preprocessor = ColumnTransformer(transformers=[
    ("numeric", StandardScaler(), raw_numeric),
    ("low_card_cat", OneHotEncoder(handle_unknown="ignore"), raw_low_card),
    ("high_card_cat", OneHotEncoder(handle_unknown="ignore"), raw_high_card),
], remainder="drop")

baseline_pipeline = Pipeline(steps=[
    ("preprocessing", baseline_preprocessor),
    ("model", RandomForestClassifier(n_estimators=100, random_state=42)),
])

baseline_scores = cross_val_score(baseline_pipeline, X_train, y_train, cv=kfold, scoring="accuracy")
print(f"Baseline (no engineered features): {baseline_scores.mean():.4f} ± {baseline_scores.std():.4f}")
print(f"With engineered features:          {scores.mean():.4f} ± {scores.std():.4f}")
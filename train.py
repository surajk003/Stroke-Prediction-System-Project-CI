# =======================================================
# Stroke Prediction (Enhanced ML Pipeline)
# =======================================================

# 1️⃣ Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, roc_curve
)
from imblearn.over_sampling import SMOTE

# Define paths
output_dir = os.path.dirname(os.path.abspath(__file__))
file_path = r"C:\Software Projects\Software Projects\synthetic_stroke_prediction\synthetic_stroke_data.csv"

# 2️⃣ Load dataset
df = pd.read_csv(file_path)
print("✅ Dataset loaded successfully:", df.shape)

# 3️⃣ Handle missing BMI values
imputer = SimpleImputer(strategy="median")
df["bmi"] = imputer.fit_transform(df[["bmi"]])

# 4️⃣ Encode categorical variables (save encoders)
categorical_cols = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]
encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le
joblib.dump(encoders, os.path.join(output_dir, "encoders.pkl"))
print("✅ Encoders saved.")

# 5️⃣ Feature-target split
X = df.drop(columns=["stroke", "id"])
y = df["stroke"]

# 6️⃣ Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 7️⃣ Handle imbalance
smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

print("Before SMOTE:", np.bincount(y_train))
print("After SMOTE:", np.bincount(y_train_bal))

# 8️⃣ Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_bal)
X_test_scaled = scaler.transform(X_test)
joblib.dump(scaler, os.path.join(output_dir, "scaler.pkl"))
print("✅ Scaler saved.")

# 🔟 Train improved Random Forest
rf_model = RandomForestClassifier(
    n_estimators=400,
    max_depth=10,
    min_samples_split=5,
    class_weight="balanced_subsample",
    random_state=42
)
rf_model.fit(X_train_scaled, y_train_bal)
joblib.dump(rf_model, os.path.join(output_dir, "stroke_random_forest_model.pkl"))
print("✅ Random Forest trained and saved.")

# 11️⃣ Evaluate Random Forest
y_prob_rf = rf_model.predict_proba(X_test_scaled)[:, 1]
y_pred_rf = (y_prob_rf >= 0.3).astype(int)  # Lower threshold for better recall

print("\n=== RANDOM FOREST RESULTS ===")
print(classification_report(y_test, y_pred_rf))
print("ROC-AUC Score:", roc_auc_score(y_test, y_prob_rf))

sns.heatmap(confusion_matrix(y_test, y_pred_rf), annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix - Random Forest")
plt.savefig(os.path.join(output_dir, "confusion_matrix_rf.png"), dpi=300)
plt.show()

# 12️⃣ Compare with XGBoost
xgb_model = XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    scale_pos_weight=10,
    eval_metric="logloss",
    random_state=42
)
xgb_model.fit(X_train_scaled, y_train_bal)
joblib.dump(xgb_model, os.path.join(output_dir, "stroke_xgb_model.pkl"))
print("✅ XGBoost trained and saved.")

y_prob_xgb = xgb_model.predict_proba(X_test_scaled)[:, 1]
y_pred_xgb = (y_prob_xgb >= 0.3).astype(int)

print("\n=== XGBOOST RESULTS ===")
print(classification_report(y_test, y_pred_xgb))
print("ROC-AUC Score:", roc_auc_score(y_test, y_prob_xgb))

# ROC Curve comparison
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_prob_rf)
fpr_xgb, tpr_xgb, _ = roc_curve(y_test, y_prob_xgb)
plt.figure(figsize=(7,5))
plt.plot(fpr_rf, tpr_rf, label="Random Forest")
plt.plot(fpr_xgb, tpr_xgb, label="XGBoost")
plt.title("ROC Curve Comparison")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.savefig(os.path.join(output_dir, "roc_curve_comparison.png"), dpi=300)
plt.show()

# 13️⃣ Deployment-ready prediction function
def predict_stroke(sample_input):
    """
    Predict stroke risk for a single patient input.
    Returns: "Stroke likely" or "No stroke detected"
    """
    rf_model = joblib.load(os.path.join(output_dir, "stroke_random_forest_model.pkl"))
    scaler = joblib.load(os.path.join(output_dir, "scaler.pkl"))
    encoders = joblib.load(os.path.join(output_dir, "encoders.pkl"))

    input_df = pd.DataFrame([sample_input])

    # Encode categorical features
    for col in encoders:
        if col in input_df.columns:
            input_df[col] = encoders[col].transform(input_df[col].astype(str))

    # Scale numeric features
    input_scaled = scaler.transform(input_df)
    prob = rf_model.predict_proba(input_scaled)[0][1]
    prediction = 1 if prob >= 0.3 else 0

    result = "Stroke likely ⚠️ (High Risk)" if prediction == 1 else "No Stroke Detected ✅"
    return result, round(prob, 3)

# 14️⃣ Test example
test_patient = {
    "gender": "Female",
    "age": 61,
    "hypertension": 1,
    "heart_disease": 0,
    "ever_married": "Yes",
    "work_type": "Private",
    "Residence_type": "Urban",
    "avg_glucose_level": 21,
    "bmi": 26,
    "smoking_status": "smokes"
}

result, prob = predict_stroke(test_patient)
print(f"\n🧍 Test Result: {result} (Probability: {prob})")

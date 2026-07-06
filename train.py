import pandas as pd

# Load Dataset
data = pd.read_csv("data/diabetes.csv")

# First 5 Rows
print(data.head())

# Shape
print("\nDataset Shape:")
print(data.shape)

# Dataset Information
print("\nDataset Info:")
print(data.info())

# Statistical Summary
print("\nDataset Description:")
print(data.describe())

# Missing Values
print("\nMissing Values:")
print(data.isnull().sum())

# Replace invalid 0 values with median

data["Glucose"] = data["Glucose"].replace(0, data["Glucose"].median())
data["BloodPressure"] = data["BloodPressure"].replace(0, data["BloodPressure"].median())
data["SkinThickness"] = data["SkinThickness"].replace(0, data["SkinThickness"].median())
data["Insulin"] = data["Insulin"].replace(0, data["Insulin"].median())
data["BMI"] = data["BMI"].replace(0, data["BMI"].median())

print("\nDataset After Cleaning:\n")
print(data.describe())

from sklearn.model_selection import train_test_split

# Features and Target
X = data.drop("Outcome", axis=1)
y = data["Outcome"]

print("\nFeatures Shape:", X.shape)
print("Target Shape:", y.shape)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)

from sklearn.preprocessing import StandardScaler

# Feature Scaling

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

print("\nFeature Scaling Completed!")
print("Scaled Training Shape:", X_train.shape)
print("Scaled Testing Shape:", X_test.shape)

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Train Logistic Regression Model

lr_model = LogisticRegression(random_state=42)

lr_model.fit(X_train, y_train)

print("\nModel Trained Successfully!")

# Prediction

y_pred = lr_model.predict(X_test)

print("\nFirst 10 Predictions:")

print(y_pred[:10])

# Accuracy

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)

# Classification Report

print("\nClassification Report:\n")

print(classification_report(y_test, y_pred))

# Confusion Matrix

print("\nConfusion Matrix:\n")

print(confusion_matrix(y_test, y_pred))

from sklearn.ensemble import RandomForestClassifier

# Random Forest Model

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

print("\nRandom Forest Accuracy:")

print(accuracy_score(y_test, rf_pred))

print("\nRandom Forest Classification Report:\n")

print(classification_report(y_test, rf_pred))

print("\nRandom Forest Confusion Matrix:\n")

print(confusion_matrix(y_test, rf_pred))

from sklearn.metrics import roc_auc_score

# ROC-AUC Score

rf_prob = rf_model.predict_proba(X_test)[:, 1]

roc_score = roc_auc_score(y_test, rf_prob)

print("\nROC-AUC Score:", roc_score)
import joblib

# Save Model
joblib.dump(rf_model, "model/diabetes_model.pkl")

# Save Scaler
joblib.dump(scaler, "model/scaler.pkl")

print("\nModel Saved Successfully!")

import matplotlib.pyplot as plt

importance = rf_model.feature_importances_

features = X.columns

plt.figure(figsize=(10,5))
plt.bar(features, importance)
plt.xticks(rotation=45)
plt.title("Feature Importance")
plt.tight_layout()

plt.savefig("feature_importance.png")
plt.show()
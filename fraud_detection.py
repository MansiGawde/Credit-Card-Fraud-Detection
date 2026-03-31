# Credit Card Fraud Detection Training Script

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler


# -----------------------------
# 1. Load Dataset
# -----------------------------
data = pd.read_csv("creditcard.csv")

print("Dataset Loaded Successfully")
print("Dataset Shape:", data.shape)


# -----------------------------
# 2. Reduce Dataset Size
# (faster training for low-end laptops)
# -----------------------------
data = data.sample(n=20000, random_state=1)

print("Reduced Dataset Shape:", data.shape)


# -----------------------------
# 3. Check Class Distribution
# -----------------------------
print("\nTransaction Class Distribution:")
print(data['Class'].value_counts())


# -----------------------------
# 4. Separate Legitimate and Fraud
# -----------------------------
legit = data[data.Class == 0]
fraud = data[data.Class == 1]

print("\nLegitimate Transactions:", legit.shape)
print("Fraud Transactions:", fraud.shape)


# -----------------------------
# 5. Balance Dataset
# -----------------------------
legit_sample = legit.sample(n=len(fraud))

new_dataset = pd.concat([legit_sample, fraud], axis=0)

print("\nBalanced Dataset:")
print(new_dataset['Class'].value_counts())


# -----------------------------
# 6. Split Features and Target
# -----------------------------
X = new_dataset.drop(columns=['Class'])
Y = new_dataset['Class']


# -----------------------------
# 7. Train-Test Split
# -----------------------------
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y,
    test_size=0.2,
    stratify=Y,
    random_state=2
)


# -----------------------------
# 8. Feature Scaling
# -----------------------------
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# -----------------------------
# 9. Train Model
# -----------------------------
model = LogisticRegression(max_iter=2000)

model.fit(X_train, Y_train)

print("\nModel Training Completed")


# -----------------------------
# 10. Accuracy Evaluation
# -----------------------------
train_pred = model.predict(X_train)
test_pred = model.predict(X_test)

print("\nTraining Accuracy:", accuracy_score(train_pred, Y_train))
print("Test Accuracy:", accuracy_score(test_pred, Y_test))


# -----------------------------
# 11. Confusion Matrix
# -----------------------------
print("\nConfusion Matrix:")
print(confusion_matrix(Y_test, test_pred))


# -----------------------------
# 12. Classification Report
# -----------------------------
print("\nClassification Report:")
print(classification_report(Y_test, test_pred))


# -----------------------------
# 13. Save Trained Model
# -----------------------------
joblib.dump(model, "fraud_model.pkl")

print("\nModel saved successfully as fraud_model.pkl")


# -----------------------------
# 14. Test Prediction
# -----------------------------
sample = X_test[0]

sample = np.asarray(sample).reshape(1, -1)

prediction = model.predict(sample)

print("\nPrediction for Sample Transaction:")

if prediction[0] == 0:
    print("Legitimate Transaction")
else:
    print("Fraudulent Transaction")
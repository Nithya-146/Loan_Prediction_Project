# ============================================
# Loan Approval Prediction using Logistic Regression
# Intermediate AI/ML Project
# ============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

print("Loan Approval Prediction System")
print("----------------------------------")

# STEP 1: Create Dataset
data = {
    "Income": [25000, 50000, 40000, 80000, 30000, 90000, 60000, 20000, 75000, 45000],
    "LoanAmount": [10000, 20000, 15000, 30000, 12000, 35000, 25000, 8000, 27000, 16000],
    "CreditHistory": [1, 1, 0, 1, 0, 1, 1, 0, 1, 0],
    "Approved": [0, 1, 0, 1, 0, 1, 1, 0, 1, 0]
}

df = pd.DataFrame(data)

# STEP 2: Define Features (X) and Target (y)
X = df[["Income", "LoanAmount", "CreditHistory"]]
y = df["Approved"]

# STEP 3: Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# STEP 4: Train Model
model = LogisticRegression()
model.fit(X_train, y_train)

# STEP 5: Test Model
y_pred = model.predict(X_test)

print("\nModel Evaluation")
print("------------------")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# STEP 6: Visualization (Income vs Loan Amount)
plt.scatter(df["Income"], df["LoanAmount"])
plt.xlabel("Income")
plt.ylabel("Loan Amount")
plt.title("Income vs Loan Amount Distribution")
plt.show()

# STEP 7: Custom User Prediction
print("\nTry Your Own Prediction")
print("--------------------------")

income = float(input("Enter Applicant Income: "))
loan = float(input("Enter Loan Amount: "))
credit = int(input("Enter Credit History (1=Good, 0=Bad): "))

prediction = model.predict([[income, loan, credit]])

if prediction[0] == 1:
    print("Result: Loan Approved ✅")
else:
    print("Result: Loan Not Approved ❌")
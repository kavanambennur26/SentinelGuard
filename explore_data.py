
from sklearn.metrics import confusion_matrix
import pandas as pd

# Load the banking transaction dataset
data = pd.read_csv("data/creditcard.csv")

# Display the first five transactions
print("\n FIRST FIVE TRANSACTIONS")
print(data.head())

# Display dataset information
print("\n DATASET INFORMATION")
print(data.info())

# Check dataset size
print("\n DATASET SHAPE")
print(data.shape)

# Check for missing values
print("\n MISSING VALUES")
print(data.isnull().sum())

# Count legitimate and fraudulent transactions
print("\n TRANSACTION CLASS COUNT")
print(data["Class"].value_counts())

import matplotlib.pyplot as plt
import seaborn as sns

# Visualize transaction distribution
plt.figure(figsize=(7, 5))

sns.countplot(data=data, x="Class")

plt.title("Legitimate vs Fraudulent Transactions")
plt.xlabel("Transaction Class (0 = Legitimate, 1 = Fraud)")
plt.ylabel("Number of Transactions")

plt.show()
print("Dataset Shape:", data.shape)

print("\nDataset Information:")
data.info()

print("\nMissing Values:")
print(data.isnull().sum().sum())

print("\nFraud Distribution:")
print(data['Class'].value_counts())
# CHECK DUPLICATE TRANSACTIONS

print("\nDUPLICATE TRANSACTIONS")

duplicates = data.duplicated().sum()

print("Total Duplicate Records:", duplicates)
# DISPLAY DUPLICATE RECORDS

duplicate_data = data[data.duplicated(keep=False)]

print("\nFIRST 10 DUPLICATE RECORDS")
print(duplicate_data.head(10))
# CHECK DUPLICATES BY TRANSACTION CLASS

duplicate_rows = data[data.duplicated()]

print("\nDUPLICATES BY CLASS")
print(duplicate_rows['Class'].value_counts())
# REMOVE DUPLICATE RECORDS

df_cleaned = data.drop_duplicates()

print("\nDATASET AFTER REMOVING DUPLICATES")
print("Original Dataset:", data.shape)
print("Cleaned Dataset:", df_cleaned.shape)

print("\nRemaining Duplicates:",
      df_cleaned.duplicated().sum())
# ANALYZE TRANSACTION AMOUNTS

print("\nTRANSACTION AMOUNT STATISTICS")

print(df_cleaned['Amount'].describe())

print("\nAVERAGE AMOUNT BY CLASS")

print(df_cleaned.groupby('Class')['Amount'].mean())
# TRANSACTION AMOUNT COMPARISON

import matplotlib.pyplot as plt

plt.figure(figsize=(8, 5))

df_cleaned.boxplot(
    column='Amount',
    by='Class'
)

plt.title("Transaction Amount by Class")
plt.suptitle("")
plt.xlabel("Transaction Class")
plt.ylabel("Transaction Amount")

plt.show()
# FRAUD DISTRIBUTION AFTER CLEANING

print("\nCLASS DISTRIBUTION AFTER CLEANING")
print(df_cleaned['Class'].value_counts())
# SEPARATE FEATURES AND TARGET

X = df_cleaned.drop('Class', axis=1)
y = df_cleaned['Class']

print("\nFEATURE SHAPE:", X.shape)
print("TARGET SHAPE:", y.shape)

print("\nFEATURE COLUMNS:")
print(X.columns.tolist())
# SPLIT DATA INTO TRAINING AND TESTING SETS

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTRAINING DATA SHAPE:", X_train.shape)
print("TESTING DATA SHAPE:", X_test.shape)

print("\nTRAINING CLASS DISTRIBUTION:")
print(y_train.value_counts())

print("\nTESTING CLASS DISTRIBUTION:")
print(y_test.value_counts())
# FEATURE SCALING

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()

# Scale Time and Amount
X_train_scaled[['Time', 'Amount']] = scaler.fit_transform(
    X_train[['Time', 'Amount']]
)

X_test_scaled[['Time', 'Amount']] = scaler.transform(
    X_test[['Time', 'Amount']]
)

print("\nFEATURE SCALING COMPLETED")

print("\nTRAINING DATA:")
print(X_train_scaled[['Time', 'Amount']].head())

print("\nTESTING DATA:")
print(X_test_scaled[['Time', 'Amount']].head())
# TRAIN LOGISTIC REGRESSION MODEL

from sklearn.linear_model import LogisticRegression

model = LogisticRegression(
    class_weight='balanced',
    max_iter=1000,
    random_state=42
)

model.fit(X_train_scaled, y_train)

print("\nMODEL TRAINING COMPLETED SUCCESSFULLY!")
# MAKE PREDICTIONS

y_pred = model.predict(X_test_scaled)

print("\nFIRST 20 PREDICTIONS:")
print(y_pred[:20])

print("\nACTUAL VALUES:")
print(y_test.values[:20])
# MODEL EVALUATION

from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

print("\nMODEL ACCURACY:")
print(accuracy_score(y_test, y_pred))

print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, y_pred))

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, y_pred))
# CREATE VALIDATION DATA

from sklearn.model_selection import train_test_split

X_subtrain, X_val, y_subtrain, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)

print("\nSUBTRAINING DATA:", X_subtrain.shape)
print("VALIDATION DATA:", X_val.shape)

print("\nVALIDATION CLASS DISTRIBUTION:")
print(y_val.value_counts())
# SCALE SUBTRAINING AND VALIDATION DATA

from sklearn.preprocessing import StandardScaler

validation_scaler = StandardScaler()

X_subtrain_scaled = X_subtrain.copy()
X_val_scaled = X_val.copy()

X_subtrain_scaled[['Time', 'Amount']] = validation_scaler.fit_transform(
    X_subtrain[['Time', 'Amount']]
)

X_val_scaled[['Time', 'Amount']] = validation_scaler.transform(
    X_val[['Time', 'Amount']]
)

print("\nSUBTRAINING DATA SCALED SUCCESSFULLY!")
print("\nVALIDATION DATA SCALED SUCCESSFULLY!")
# TRAIN VALIDATION MODEL

from sklearn.linear_model import LogisticRegression

validation_model = LogisticRegression(
    class_weight='balanced',
    max_iter=1000,
    random_state=42
)

validation_model.fit(X_subtrain_scaled, y_subtrain)

print("\nVALIDATION MODEL TRAINED SUCCESSFULLY!")
# PREDICT FRAUD PROBABILITIES

y_val_prob = validation_model.predict_proba(X_val_scaled)[:, 1]

print("\nFIRST 10 FRAUD PROBABILITIES:")
print(y_val_prob[:10])
# TEST DIFFERENT CLASSIFICATION THRESHOLDS

from sklearn.metrics import precision_score, recall_score, f1_score

thresholds = [0.1, 0.2, 0.3, 0.4, 0.5]

print("\nTHRESHOLD PERFORMANCE:")

for threshold in thresholds:
    y_val_pred = (y_val_prob >= threshold).astype(int)

    precision = precision_score(y_val, y_val_pred, zero_division=0)
    recall = recall_score(y_val, y_val_pred, zero_division=0)
    f1 = f1_score(y_val, y_val_pred, zero_division=0)

    print("\nThreshold:", threshold)
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    # FINAL VALIDATION PREDICTIONS

best_threshold = 0.5

y_val_final = (y_val_prob >= best_threshold).astype(int)

from sklearn.metrics import confusion_matrix

print("\nVALIDATION CONFUSION MATRIX:")
print(confusion_matrix(y_val, y_val_final))
# FINAL TEST PREDICTIONS

best_threshold = 0.5

y_test_prob = model.predict_proba(X_test_scaled)[:, 1]

y_test_final = (y_test_prob >= best_threshold).astype(int)

print("\nFINAL TEST PREDICTIONS COMPLETED!")
# FINAL MODEL EVALUATION

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("\nFINAL MODEL ACCURACY:")
print(accuracy_score(y_test, y_test_final))

print("\nFINAL CLASSIFICATION REPORT:")
print(classification_report(y_test, y_test_final))

print("\nFINAL CONFUSION MATRIX:")
print(confusion_matrix(y_test, y_test_final))
# RANDOM FOREST MODEL

from sklearn.ensemble import RandomForestClassifier

print("\nRANDOM FOREST IMPORTED SUCCESSFULLY!")
# TRAIN RANDOM FOREST MODEL

rf_model = RandomForestClassifier(
    n_estimators=100,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train_scaled, y_train)

print("\nRANDOM FOREST MODEL TRAINED SUCCESSFULLY!")
# RANDOM FOREST PREDICTIONS

rf_y_pred = rf_model.predict(X_test_scaled)

print("\nRANDOM FOREST PREDICTIONS COMPLETED!")

print("\nFIRST 20 PREDICTIONS:")
print(rf_y_pred[:20])
# RANDOM FOREST MODEL EVALUATION

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("\nRANDOM FOREST ACCURACY:")
print(accuracy_score(y_test, rf_y_pred))

print("\nRANDOM FOREST CLASSIFICATION REPORT:")
print(classification_report(y_test, rf_y_pred))

print("\nRANDOM FOREST CONFUSION MATRIX:")
print(confusion_matrix(y_test, rf_y_pred))
# RANDOM FOREST VALIDATION MODEL

rf_validation_model = RandomForestClassifier(
    n_estimators=100,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)

rf_validation_model.fit(X_subtrain_scaled, y_subtrain)

print("\nRANDOM FOREST VALIDATION MODEL TRAINED!")
# RANDOM FOREST VALIDATION PROBABILITIES

rf_val_prob = rf_validation_model.predict_proba(X_val_scaled)[:, 1]

print("\nFIRST 10 RANDOM FOREST FRAUD PROBABILITIES:")
print(rf_val_prob[:10])
# RANDOM FOREST THRESHOLD COMPARISON

from sklearn.metrics import precision_score, recall_score, f1_score

rf_thresholds = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5]

print("\nRANDOM FOREST THRESHOLD PERFORMANCE:")

for threshold in rf_thresholds:
    rf_val_pred = (rf_val_prob >= threshold).astype(int)

    precision = precision_score(y_val, rf_val_pred, zero_division=0)
    recall = recall_score(y_val, rf_val_pred, zero_division=0)
    f1 = f1_score(y_val, rf_val_pred, zero_division=0)

    print("\nThreshold:", threshold)
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("Fraud Cases Predicted:", rf_val_pred.sum())
    # RANDOM FOREST VALIDATION CONFUSION MATRIX

rf_best_threshold = 0.5

rf_val_final = (rf_val_prob >= rf_best_threshold).astype(int)

print("\nRANDOM FOREST VALIDATION CONFUSION MATRIX:")
print(confusion_matrix(y_val, rf_val_final))
# FINAL RANDOM FOREST TEST PREDICTIONS

rf_best_threshold = 0.4

rf_test_prob = rf_model.predict_proba(X_test_scaled)[:, 1]

rf_test_final = (rf_test_prob >= rf_best_threshold).astype(int)

print("\nFINAL RANDOM FOREST TEST PREDICTIONS COMPLETED!")
# FINAL RANDOM FOREST EVALUATION

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("\nRANDOM FOREST FINAL ACCURACY:")
print(accuracy_score(y_test, rf_test_final))

print("\nRANDOM FOREST FINAL CLASSIFICATION REPORT:")
print(classification_report(y_test, rf_test_final))

print("\nRANDOM FOREST FINAL CONFUSION MATRIX:")
print(confusion_matrix(y_test, rf_test_final))
# MODEL COMPARISON GRAPH

import matplotlib.pyplot as plt
import numpy as np

models = ['Logistic Regression', 'Random Forest']

accuracy = [
    accuracy_score(y_test, y_test_final),
    accuracy_score(y_test, rf_test_final)
]

x = np.arange(len(models))

plt.figure(figsize=(8, 5))

plt.bar(x, accuracy)

plt.xticks(x, models)
plt.ylabel("Accuracy")
plt.title("Model Accuracy Comparison")
plt.ylim(0, 1.05)

plt.show()
# PRECISION, RECALL AND F1 COMPARISON

from sklearn.metrics import precision_score, recall_score, f1_score
import numpy as np
import matplotlib.pyplot as plt

metrics = ['Precision', 'Recall', 'F1 Score']

logistic_scores = [
    precision_score(y_test, y_test_final),
    recall_score(y_test, y_test_final),
    f1_score(y_test, y_test_final)
]

rf_scores = [
    precision_score(y_test, rf_test_final),
    recall_score(y_test, rf_test_final),
    f1_score(y_test, rf_test_final)
]

x = np.arange(len(metrics))
width = 0.35

plt.figure(figsize=(9, 5))

plt.bar(x - width/2, logistic_scores, width, label='Logistic Regression')
plt.bar(x + width/2, rf_scores, width, label='Random Forest')

plt.xticks(x, metrics)
plt.ylabel("Score")
plt.title("Fraud Detection Performance Comparison")
plt.ylim(0, 1.1)
plt.legend()

plt.show()
# SAVE SENTINELGUARD MODEL

import joblib

sentinelguard_data = {
    'model': rf_model,
    'scaler': scaler,
    'features': list(X.columns),
    'threshold': 0.4
}

joblib.dump(sentinelguard_data, 'sentinelguard_model.pkl')

print("\nSENTINELGUARD MODEL SAVED SUCCESSFULLY!")
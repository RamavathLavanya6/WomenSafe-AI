import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, learning_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score
)

# ------------------------------------------
# STEP 1: Create Dataset
# ------------------------------------------

np.random.seed(42)

data_size = 1000

data = pd.DataFrame({
    'Location_Risk': np.random.randint(1, 10, data_size),
    'Time_Risk': np.random.randint(1, 10, data_size),
    'Crowd_Density': np.random.randint(1, 10, data_size),
    'Lighting_Condition': np.random.randint(1, 10, data_size),
    'Emergency_Facility': np.random.randint(0, 2, data_size)
})

# Safety Score Formula
safety_score = (
    data['Location_Risk'] +
    data['Time_Risk'] +
    data['Crowd_Density'] -
    data['Lighting_Condition'] -
    data['Emergency_Facility']
)

# Target Variable
data['Unsafe'] = np.where(safety_score > 12, 1, 0)

print("\nDataset Sample:")
print(data.head())

# ------------------------------------------
# STEP 2: Split Dataset
# ------------------------------------------

X = data.drop('Unsafe', axis=1)
y = data['Unsafe']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ------------------------------------------
# STEP 3: Train Model
# ------------------------------------------

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# ------------------------------------------
# STEP 4: Validation
# ------------------------------------------

train_sizes, train_scores, validation_scores = learning_curve(
    model,
    X,
    y,
    cv=5,
    scoring='accuracy'
)

train_mean = train_scores.mean(axis=1)
validation_mean = validation_scores.mean(axis=1)

# ------------------------------------------
# STEP 5: Testing
# ------------------------------------------

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n===== MODEL RESULTS =====")
print("Accuracy :", round(accuracy,4))
print("Precision:", round(precision,4))
print("Recall   :", round(recall,4))
print("F1 Score :", round(f1,4))

print("\nClassification Report")
print(classification_report(y_test, y_pred))

# ------------------------------------------
# GRAPH 1
# Training vs Validation Accuracy
# ------------------------------------------

plt.figure(figsize=(8,5))
plt.plot(train_sizes, train_mean,
         marker='o',
         label='Training Accuracy')

plt.plot(train_sizes, validation_mean,
         marker='s',
         label='Validation Accuracy')

plt.title("Training vs Validation Accuracy")
plt.xlabel("Training Samples")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.show()

# ------------------------------------------
# GRAPH 2
# Feature Importance
# ------------------------------------------

importance = model.feature_importances_

feature_df = pd.DataFrame({
    'Feature': X.columns,
    'Importance': importance
})

feature_df = feature_df.sort_values(
    by='Importance',
    ascending=False
)

plt.figure(figsize=(8,5))
sns.barplot(
    x='Importance',
    y='Feature',
    data=feature_df
)

plt.title("Feature Importance")
plt.show()

# ------------------------------------------
# GRAPH 3
# Confusion Matrix
# ------------------------------------------

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,5))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues'
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ------------------------------------------
# Real-Time Prediction
# ------------------------------------------

print("\n===== REAL-TIME SAFETY CHECK =====")

sample = pd.DataFrame({
    'Location_Risk':[8],
    'Time_Risk':[9],
    'Crowd_Density':[7],
    'Lighting_Condition':[2],
    'Emergency_Facility':[0]
})

prediction = model.predict(sample)

if prediction[0] == 1:
    print("⚠ ALERT: Unsafe Area Detected")
else:
    print("✅ Safe Area")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

# Load data
df = pd.read_csv('vgsales.csv')

# Drop missing values
df.dropna(inplace=True)

# Label Encoding
le_genre = LabelEncoder()
df['Genre'] = le_genre.fit_transform(df['Genre'])

le_platform = LabelEncoder()
df['Platform'] = le_platform.fit_transform(df['Platform'])

le_publisher = LabelEncoder()
df['Publisher'] = le_publisher.fit_transform(df['Publisher'])

# Features and Target
X = df[['Platform', 'Publisher', 'Year', 'NA_Sales', 'EU_Sales', 'JP_Sales', 'Other_Sales', 'Global_Sales']]
y = df['Genre']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Random Forest Classifier
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train_scaled, y_train)

# Prediction
y_pred = rf_model.predict(X_test_scaled)

# Evaluation Metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
recall = recall_score(y_test, y_pred, average='weighted')
f1 = f1_score(y_test, y_pred, average='weighted')

# Output
print("=== Evaluation Metrics ===")
print(f"Akurasi  : {accuracy*100:.2f}%")
print(f"Precision : {precision*100:.2f}")
print(f"Recall    : {recall*100:.2f}")
print(f"F1 Score  : {f1*100 :.2f}\n")

print("=== Classification Report ===")
print(classification_report(y_test, y_pred, target_names=le_genre.classes_))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=le_genre.classes_, yticklabels=le_genre.classes_)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix - Random Forest Genre Classification')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Feature Importance
importances = rf_model.feature_importances_
feature_names = X.columns
feat_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
feat_df = feat_df.sort_values(by='Importance', ascending=False)

# Plot
plt.figure(figsize=(8, 5))
sns.barplot(data=feat_df, x='Importance', y='Feature', palette='viridis')
plt.title('Feature Importance - Random Forest')
plt.tight_layout()
plt.show()

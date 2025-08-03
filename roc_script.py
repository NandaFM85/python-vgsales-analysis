import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve, auc, RocCurveDisplay

# Load dataset
df = pd.read_csv('vgsales.csv')

# Drop missing values
df.dropna(inplace=True)

# Fokus ke genre 'Action' sebagai kelas positif (1), lainnya negatif (0)
df['Genre_Binary'] = df['Genre'].apply(lambda x: 1 if x == 'Action' else 0)

# Encode fitur kategorikal
le_platform = LabelEncoder()
df['Platform'] = le_platform.fit_transform(df['Platform'])

le_publisher = LabelEncoder()
df['Publisher'] = le_publisher.fit_transform(df['Publisher'])

# Feature & Target
X = df[['Platform', 'Publisher', 'Year', 'NA_Sales', 'EU_Sales', 'JP_Sales', 'Other_Sales', 'Global_Sales']]
y = df['Genre_Binary']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Predict probabilities
y_prob = model.predict_proba(X_test)[:, 1]  # Probabilitas kelas positif (Action)

# ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

# Plot ROC Curve
plt.figure(figsize=(8,6))
plt.plot(fpr, tpr, color='blue', label=f'ROC Curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], linestyle='--', color='gray')  # Garis random
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve - Genre "Action" Classification')
plt.legend(loc='lower right')
plt.grid()
plt.show()

# ===============================
# 1. IMPORT LIBRARY
# ===============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, mean_absolute_percentage_error
from sklearn.decomposition import PCA

import warnings
warnings.filterwarnings('ignore')
sns.set(style="whitegrid")

# ===============================
# 2. LOAD DATA
# ===============================
df = pd.read_csv("vgsales.csv")

print("Dimensi dataset:", df.shape)
print("Kolom:\n", df.columns)
print("\nSample data:\n", df.head())

# ===============================
# 3. EDA (Exploratory Data Analysis)
# ===============================
print("\nInfo data:")
df.info()

print("\nStatistik deskriptif:")
print(df.describe())

# ==== Visualisasi jumlah game per Genre ====
plt.figure(figsize=(10,5))
sns.countplot(data=df, x='Genre', order=df['Genre'].value_counts().index)
plt.title("Jumlah Game per Genre")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# ==== Visualisasi Penjualan Global ====
plt.figure(figsize=(8,5))
sns.histplot(df['Global_Sales'], bins=30, kde=True, color='orange')
plt.title("Distribusi Global Sales")
plt.xlabel("Global Sales (juta unit)")
plt.show()

# ==== Heatmap Korelasi ====
plt.figure(figsize=(8,6))
sns.heatmap(df[['NA_Sales','EU_Sales','JP_Sales','Other_Sales','Global_Sales']].corr(), annot=True, cmap='coolwarm')
plt.title("Korelasi antar fitur penjualan")
plt.show()

# ===============================
# 4. PREPROCESSING (Before-After)
# ===============================
print("\nMissing Values Sebelum:")
print(df.isnull().sum())

# Drop baris dengan missing value pada Year & Publisher
df_clean = df.dropna()

print("\nMissing Values Setelah:")
print(df_clean.isnull().sum())

# Before preprocessing
print("\nSebelum Encoding:")
print(df_clean[['Platform', 'Genre', 'Publisher']].head())

# Label Encoding
label_cols = ['Platform', 'Genre', 'Publisher']
le = LabelEncoder()
for col in label_cols:
    df_clean[col] = le.fit_transform(df_clean[col])

# After preprocessing
print("\nSetelah Encoding:")
print(df_clean[['Platform', 'Genre', 'Publisher']].head())

# Scaling
scaler = StandardScaler()
numerical_cols = ['NA_Sales', 'EU_Sales', 'JP_Sales', 'Other_Sales', 'Global_Sales']
df_scaled = df_clean.copy()
df_scaled[numerical_cols] = scaler.fit_transform(df_scaled[numerical_cols])

# ===============================
# 5. CLUSTERING + ELBOW METHOD
# ===============================
X_cluster = df_scaled[numerical_cols]

# Elbow method
wcss = []
K = range(1, 11)
for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_cluster)
    wcss.append(kmeans.inertia_)

# Visualisasi Elbow
plt.figure(figsize=(7,5))
plt.plot(K, wcss, 'bo-')
plt.xlabel('Jumlah Cluster (k)')
plt.ylabel('WCSS')
plt.title('Metode Elbow untuk Menentukan K')
plt.grid(True)
plt.show()

# Clustering dengan k=4
kmeans = KMeans(n_clusters=4, random_state=42)
df_scaled['Cluster'] = kmeans.fit_predict(X_cluster)
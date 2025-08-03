# === IMPORT LIBRARY ===
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

sns.set(style='whitegrid')

# === LOAD DATA ===
df = pd.read_csv('vgsales.csv')
print("Data Loaded. Shape:", df.shape)

# === 1. EDA ===
print("\n--- Informasi Umum ---")
print(df.info())

print("\n--- Deskripsi Statistik Numerik ---")
print(df[['NA_Sales', 'EU_Sales', 'JP_Sales', 'Other_Sales', 'Global_Sales']].describe())

# Visualisasi korelasi penjualan
plt.figure(figsize=(8,6))
sns.heatmap(df[['NA_Sales','EU_Sales','JP_Sales','Other_Sales','Global_Sales']].corr(), annot=True, cmap='coolwarm')
plt.title('Korelasi Penjualan Regional dan Global')
plt.tight_layout()
plt.show()

# === 2. PRE-PROCESSING ===
# Salin data sebelum
df_before = df.copy()

# Buang baris dengan nilai kosong pada kolom target
df = df.dropna(subset=['Year', 'Publisher', 'Genre'])

# Konversi kolom numerik
df['Year'] = pd.to_numeric(df['Year'], errors='coerce')
df = df.dropna(subset=['Year'])

# Pilih hanya kolom numerik penjualan
sales_cols = ['NA_Sales', 'EU_Sales', 'JP_Sales', 'Other_Sales', 'Global_Sales']
df_sales_before = df[sales_cols].copy()

# Scaling
scaler = StandardScaler()
df_scaled = df.copy()
df_scaled[sales_cols] = scaler.fit_transform(df[sales_cols])

# Visualisasi distribusi sebelum vs sesudah scaling
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
sns.histplot(df_sales_before['Global_Sales'], kde=True, color='skyblue')
plt.title("Distribusi Global_Sales Sebelum Scaling")

plt.subplot(1,2,2)
sns.histplot(df_scaled['Global_Sales'], kde=True, color='orange')
plt.title("Distribusi Global_Sales Setelah Scaling")
plt.tight_layout()
plt.show()

# === 3. DATA MINING - CLUSTERING ===
X_cluster = df_scaled[sales_cols]

# Elbow Method
inertia = []
for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_cluster)
    inertia.append(kmeans.inertia_)

plt.figure(figsize=(8,5))
plt.plot(range(1, 11), inertia, marker='o')
plt.title('Elbow Method untuk Menentukan Jumlah Klaster')
plt.xlabel('Jumlah Klaster')
plt.ylabel('Inertia')
plt.tight_layout()
plt.show()

# Terapkan KMeans
kmeans = KMeans(n_clusters=3, random_state=42)
df_scaled['Cluster'] = kmeans.fit_predict(X_cluster)

# Visualisasi Hasil Klaster
plt.figure(figsize=(8,6))
sns.scatterplot(data=df_scaled, x='NA_Sales', y='EU_Sales', hue='Cluster', palette='Set2')
plt.title('Klaster berdasarkan NA_Sales vs EU_Sales')
plt.tight_layout()
plt.show()

# === 4. DATA MINING - CLASSIFICATION ===
# Buat label: apakah penjualan global tinggi
threshold = df_scaled['Global_Sales'].median()
df_scaled['High_Global_Sales'] = (df_scaled['Global_Sales'] > threshold).astype(int)

X = df_scaled[sales_cols]
y = df_scaled['High_Global_Sales']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)

# === 5. EVALUASI ===
print("\n--- Evaluasi Model Random Forest ---")
print("Akurasi:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
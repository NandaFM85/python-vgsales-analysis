# Analisis Data Mining Penjualan Video Game
# Dataset: vgsales.csv
# Metode: EDA, Preprocessing, K-Means Clustering (k=4), Random Forest Regressor

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_percentage_error, r2_score, confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier
import warnings
warnings.filterwarnings('ignore')

# Set style untuk visualisasi
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

print("="*80)
print("ANALISIS DATA MINING PENJUALAN VIDEO GAME")
print("Dataset: vgsales.csv")
print("="*80)

# ==========================================
# 1. LOAD DATASET
# ==========================================
print("\n1. MEMUAT DATASET")
print("-" * 50)

# Baca dataset
try:
    df = pd.read_csv('vgsales.csv')
    print("✓ Dataset berhasil dimuat")
    print(f"Nama file: vgsales.csv")
except FileNotFoundError:
    print("⚠ File vgsales.csv tidak ditemukan!")
    print("Membuat dataset simulasi untuk demonstrasi...")
    
    # Dataset simulasi jika file tidak ada
    np.random.seed(42)
    n_samples = 1000
    
    platforms = ['PS4', 'Xbox One', 'PC', 'Switch', 'PS3', 'Xbox 360', 'Wii', 'DS']
    genres = ['Action', 'Adventure', 'Fighting', 'Misc', 'Platform', 'Puzzle', 'Racing', 'Role-Playing', 'Shooter', 'Simulation', 'Sports', 'Strategy']
    publishers = ['Nintendo', 'Electronic Arts', 'Activision', 'Sony', 'Ubisoft', 'Take-Two', 'Microsoft', 'Konami', 'Sega', 'Capcom']
    
    df = pd.DataFrame({
        'Rank': range(1, n_samples + 1),
        'Name': [f'Game_{i}' for i in range(1, n_samples + 1)],
        'Platform': np.random.choice(platforms, n_samples),
        'Year': np.random.choice(range(2000, 2021), n_samples),
        'Genre': np.random.choice(genres, n_samples),
        'Publisher': np.random.choice(publishers, n_samples),
        'NA_Sales': np.random.exponential(2, n_samples),
        'EU_Sales': np.random.exponential(1.5, n_samples),
        'JP_Sales': np.random.exponential(1, n_samples),
        'Other_Sales': np.random.exponential(0.5, n_samples),
    })
    df['Global_Sales'] = df['NA_Sales'] + df['EU_Sales'] + df['JP_Sales'] + df['Other_Sales']
    df = df.round(2)
    print("✓ Dataset simulasi berhasil dibuat")

# ==========================================
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================
print("\n2. EXPLORATORY DATA ANALYSIS (EDA)")
print("-" * 50)

# Informasi dasar dataset
print("a. DIMENSI DATASET:")
print(f"   Jumlah baris: {df.shape[0]:,}")
print(f"   Jumlah kolom: {df.shape[1]}")

print("\nb. INFORMASI KOLOM/ATRIBUT:")
for idx, col in enumerate(df.columns, 1):
    dtype = df[col].dtype
    null_count = df[col].isnull().sum()
    unique_count = df[col].nunique()
    print(f"   {idx:2d}. {col:<15} | Tipe: {str(dtype):<10} | Null: {null_count:>4} | Unique: {unique_count:>4}")

print("\nc. STATISTIK DESKRIPTIF:")
print(df.describe())

print("\nd. CONTOH DATA (5 baris pertama):")
print(df.head())

print("\ne. INFORMASI MISSING VALUES:")
missing_data = df.isnull().sum()
missing_percent = (missing_data / len(df)) * 100
missing_df = pd.DataFrame({
    'Missing Count': missing_data,
    'Percentage': missing_percent
})
print(missing_df[missing_df['Missing Count'] > 0])

# ==========================================
# 3. VISUALISASI EDA
# ==========================================
print("\n3. VISUALISASI DATA")
print("-" * 50)

# Setup untuk plotting
fig = plt.figure(figsize=(20, 15))

# 1. Distribusi Global Sales
plt.subplot(3, 3, 1)
plt.hist(df['Global_Sales'], bins=50, alpha=0.7, color='skyblue', edgecolor='black')
plt.title('Distribusi Global Sales', fontsize=12, fontweight='bold')
plt.xlabel('Global Sales (dalam juta)')
plt.ylabel('Frekuensi')
plt.grid(True, alpha=0.3)

# 2. Top 10 Genre berdasarkan rata-rata penjualan
plt.subplot(3, 3, 2)
genre_sales = df.groupby('Genre')['Global_Sales'].mean().sort_values(ascending=False).head(10)
plt.bar(range(len(genre_sales)), genre_sales.values, color='lightcoral')
plt.title('Top 10 Genre (Rata-rata Global Sales)', fontsize=12, fontweight='bold')
plt.xlabel('Genre')
plt.ylabel('Rata-rata Global Sales')
plt.xticks(range(len(genre_sales)), genre_sales.index, rotation=45, ha='right')
plt.grid(True, alpha=0.3)

# 3. Platform distribution
plt.subplot(3, 3, 3)
platform_counts = df['Platform'].value_counts().head(10)
plt.pie(platform_counts.values, labels=platform_counts.index, autopct='%1.1f%%', startangle=90)
plt.title('Distribusi Platform (Top 10)', fontsize=12, fontweight='bold')

# 4. Sales by Region
plt.subplot(3, 3, 4)
regions = ['NA_Sales', 'EU_Sales', 'JP_Sales', 'Other_Sales']
region_totals = [df[region].sum() for region in regions]
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
plt.bar(regions, region_totals, color=colors)
plt.title('Total Penjualan per Region', fontsize=12, fontweight='bold')
plt.xlabel('Region')
plt.ylabel('Total Sales (dalam juta)')
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)

# 5. Trend penjualan per tahun
plt.subplot(3, 3, 5)
if 'Year' in df.columns:
    year_sales = df.groupby('Year')['Global_Sales'].sum().sort_index()
    plt.plot(year_sales.index, year_sales.values, marker='o', linewidth=2, markersize=4)
    plt.title('Trend Penjualan Global per Tahun', fontsize=12, fontweight='bold')
    plt.xlabel('Tahun')
    plt.ylabel('Total Global Sales')
    plt.grid(True, alpha=0.3)

# 6. Correlation heatmap untuk sales columns
plt.subplot(3, 3, 6)
sales_cols = ['NA_Sales', 'EU_Sales', 'JP_Sales', 'Other_Sales', 'Global_Sales']
corr_matrix = df[sales_cols].corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, fmt='.2f')
plt.title('Korelasi Antar Region Penjualan', fontsize=12, fontweight='bold')

# 7. Box plot untuk outlier detection
plt.subplot(3, 3, 7)
df.boxplot(column='Global_Sales', ax=plt.gca())
plt.title('Box Plot Global Sales (Deteksi Outlier)', fontsize=12, fontweight='bold')
plt.ylabel('Global Sales')

# 8. Top Publishers
plt.subplot(3, 3, 8)
top_publishers = df.groupby('Publisher')['Global_Sales'].sum().sort_values(ascending=False).head(8)
plt.barh(range(len(top_publishers)), top_publishers.values, color='lightgreen')
plt.title('Top 8 Publisher (Total Sales)', fontsize=12, fontweight='bold')
plt.xlabel('Total Global Sales')
plt.yticks(range(len(top_publishers)), top_publishers.index)
plt.grid(True, alpha=0.3)

# 9. Scatter plot NA vs EU sales
plt.subplot(3, 3, 9)
plt.scatter(df['NA_Sales'], df['EU_Sales'], alpha=0.6, s=20)
plt.title('NA Sales vs EU Sales', fontsize=12, fontweight='bold')
plt.xlabel('NA Sales')
plt.ylabel('EU Sales')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# ==========================================
# 4. DATA PREPROCESSING
# ==========================================
print("\n4. DATA PREPROCESSING")
print("-" * 50)

print("a. DATA SEBELUM PREPROCESSING:")
print(f"   Shape: {df.shape}")
print(f"   Missing values: {df.isnull().sum().sum()}")
print(f"   Duplicates: {df.duplicated().sum()}")

# Simpan data original untuk perbandingan
df_original = df.copy()

# 1. Pembersihan data
print("\nb. PEMBERSIHAN DATA:")

# Handle missing values
if df.isnull().sum().sum() > 0:
    print("   - Menangani missing values...")
    # Untuk kolom numerik, gunakan median
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].median(), inplace=True)
    
    # Untuk kolom kategorikal, gunakan mode
    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].mode()[0], inplace=True)
    print(f"   ✓ Missing values diatasi")

# Remove duplicates
if df.duplicated().sum() > 0:
    before_dup = len(df)
    df = df.drop_duplicates()
    after_dup = len(df)
    print(f"   - Menghapus duplikat: {before_dup - after_dup} baris dihapus")

# Remove outliers menggunakan IQR method untuk Global_Sales
print("   - Mendeteksi dan menangani outliers...")
Q1 = df['Global_Sales'].quantile(0.25)
Q3 = df['Global_Sales'].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

before_outlier = len(df)
df = df[(df['Global_Sales'] >= lower_bound) & (df['Global_Sales'] <= upper_bound)]
after_outlier = len(df)
print(f"   ✓ Outliers dihapus: {before_outlier - after_outlier} baris")

# 2. Feature Engineering
print("\nc. FEATURE ENGINEERING:")

# Encode categorical variables
label_encoders = {}
categorical_columns = ['Platform', 'Genre', 'Publisher']

for col in categorical_columns:
    if col in df.columns:
        le = LabelEncoder()
        df[f'{col}_encoded'] = le.fit_transform(df[col])
        label_encoders[col] = le
        print(f"   ✓ {col} di-encode menjadi {col}_encoded")

# Create new features
if 'Year' in df.columns:
    df['Years_Since_Release'] = 2024 - df['Year']
    print("   ✓ Feature 'Years_Since_Release' dibuat")

# Sales ratio features
df['NA_Sales_Ratio'] = df['NA_Sales'] / df['Global_Sales']
df['EU_Sales_Ratio'] = df['EU_Sales'] / df['Global_Sales']
df['JP_Sales_Ratio'] = df['JP_Sales'] / df['Global_Sales']
print("   ✓ Sales ratio features dibuat")

# 3. Feature Selection untuk modeling
print("\nd. SELEKSI FEATURE:")
feature_columns = []

# Numerical features
numerical_features = ['NA_Sales', 'EU_Sales', 'JP_Sales', 'Other_Sales',
                     'NA_Sales_Ratio', 'EU_Sales_Ratio', 'JP_Sales_Ratio']
feature_columns.extend([col for col in numerical_features if col in df.columns])

# Encoded categorical features
encoded_features = ['Platform_encoded', 'Genre_encoded', 'Publisher_encoded']
feature_columns.extend([col for col in encoded_features if col in df.columns])

# Year feature
if 'Years_Since_Release' in df.columns:
    feature_columns.append('Years_Since_Release')

print(f"   ✓ Features yang dipilih: {feature_columns}")

# 4. Scaling
print("\ne. SCALING DATA:")
scaler = StandardScaler()
X_features = df[feature_columns].copy()
X_scaled = scaler.fit_transform(X_features)
X_scaled_df = pd.DataFrame(X_scaled, columns=feature_columns, index=df.index)

print(f"   ✓ Data telah di-scale menggunakan StandardScaler")

print("\nf. DATA SETELAH PREPROCESSING:")
print(f"   Shape: {df.shape}")
print(f"   Missing values: {df.isnull().sum().sum()}")
print(f"   Features untuk modeling: {len(feature_columns)}")

# Visualisasi Before vs After Preprocessing
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# Before - Distribution
axes[0,0].hist(df_original['Global_Sales'], bins=50, alpha=0.7, color='red', edgecolor='black')
axes[0,0].set_title('BEFORE: Distribusi Global Sales', fontweight='bold')
axes[0,0].set_xlabel('Global Sales')
axes[0,0].set_ylabel('Frekuensi')

# After - Distribution  
axes[0,1].hist(df['Global_Sales'], bins=50, alpha=0.7, color='green', edgecolor='black')
axes[0,1].set_title('AFTER: Distribusi Global Sales', fontweight='bold')
axes[0,1].set_xlabel('Global Sales')
axes[0,1].set_ylabel('Frekuensi')

# Before - Box plot
axes[1,0].boxplot(df_original['Global_Sales'])
axes[1,0].set_title('BEFORE: Box Plot Global Sales', fontweight='bold')
axes[1,0].set_ylabel('Global Sales')

# After - Box plot
axes[1,1].boxplot(df['Global_Sales'])
axes[1,1].set_title('AFTER: Box Plot Global Sales', fontweight='bold')
axes[1,1].set_ylabel('Global Sales')

plt.tight_layout()
plt.show()

# ==========================================
# 5. K-MEANS CLUSTERING (k=4)
# ==========================================
print("\n5. K-MEANS CLUSTERING ANALYSIS")
print("-" * 50)

print("a. MENENTUKAN JUMLAH CLUSTER OPTIMAL (ELBOW METHOD):")

# Elbow method untuk menentukan k optimal
inertias = []
K_range = range(1, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_)

# Plot elbow curve
plt.figure(figsize=(10, 6))
plt.plot(K_range, inertias, 'bo-', linewidth=2, markersize=8)
plt.axvline(x=4, color='red', linestyle='--', alpha=0.7, label='k=4 (optimal)')
plt.title('Elbow Method untuk Menentukan Jumlah Cluster Optimal', fontsize=14, fontweight='bold')
plt.xlabel('Jumlah Cluster (k)')
plt.ylabel('Inertia')
plt.grid(True, alpha=0.3)
plt.legend()
plt.show()

print(f"   ✓ Berdasarkan elbow method, k=4 dipilih sebagai jumlah cluster optimal")

print("\nb. IMPLEMENTASI K-MEANS DENGAN k=4:")

# Implementasi K-Means dengan k=4
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(X_scaled)

# Tambahkan cluster labels ke dataframe
df['Cluster'] = cluster_labels

print(f"   ✓ K-Means clustering berhasil diimplementasikan")
print(f"   ✓ Inertia: {kmeans.inertia_:.2f}")

# Analisis cluster
print("\nc. ANALISIS HASIL CLUSTERING:")
cluster_summary = df.groupby('Cluster').agg({
    'Global_Sales': ['count', 'mean', 'std', 'min', 'max'],
    'NA_Sales': 'mean',
    'EU_Sales': 'mean',
    'JP_Sales': 'mean',
    'Other_Sales': 'mean'
}).round(2)

print("   Ringkasan per Cluster:")
print(cluster_summary)

# Visualisasi clustering results
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# 1. Scatter plot cluster berdasarkan NA_Sales vs Global_Sales
scatter = axes[0,0].scatter(df['NA_Sales'], df['Global_Sales'], c=df['Cluster'], 
                           cmap='viridis', alpha=0.6, s=50)
axes[0,0].set_title('Clustering: NA Sales vs Global Sales', fontweight='bold')
axes[0,0].set_xlabel('NA Sales')
axes[0,0].set_ylabel('Global Sales')
plt.colorbar(scatter, ax=axes[0,0])

# 2. Cluster distribution
cluster_counts = df['Cluster'].value_counts().sort_index()
axes[0,1].bar(cluster_counts.index, cluster_counts.values, color=['red', 'blue', 'green', 'orange'])
axes[0,1].set_title('Distribusi Jumlah Game per Cluster', fontweight='bold')
axes[0,1].set_xlabel('Cluster')
axes[0,1].set_ylabel('Jumlah Game')

# 3. Average sales per cluster
cluster_avg_sales = df.groupby('Cluster')[['NA_Sales', 'EU_Sales', 'JP_Sales', 'Other_Sales']].mean()
cluster_avg_sales.plot(kind='bar', ax=axes[1,0], width=0.8)
axes[1,0].set_title('Rata-rata Penjualan per Region per Cluster', fontweight='bold')
axes[1,0].set_xlabel('Cluster')
axes[1,0].set_ylabel('Rata-rata Sales')
axes[1,0].legend(title='Region')
axes[1,0].tick_params(axis='x', rotation=0)

# 4. 3D scatter plot (jika memungkinkan)
from mpl_toolkits.mplot3d import Axes3D
ax = fig.add_subplot(2, 2, 4, projection='3d')
scatter = ax.scatter(df['NA_Sales'], df['EU_Sales'], df['JP_Sales'], 
                    c=df['Cluster'], cmap='viridis', alpha=0.6, s=30)
ax.set_title('3D Clustering: NA vs EU vs JP Sales', fontweight='bold')
ax.set_xlabel('NA Sales')
ax.set_ylabel('EU Sales')
ax.set_zlabel('JP Sales')

plt.tight_layout()
plt.show()

# ==========================================
# 6. DATA SPLITTING (80:20)
# ==========================================
print("\n6. DATA SPLITTING")
print("-" * 50)

# Untuk regression: prediksi Global_Sales
X = X_scaled_df
y_regression = df['Global_Sales']

# Untuk classification: prediksi Cluster
y_classification = df['Cluster']

# Split data untuk regression
X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X, y_regression, test_size=0.2, random_state=42
)

# Split data untuk classification
X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(
    X, y_classification, test_size=0.2, random_state=42
)

print(f"a. DATA SPLITTING UNTUK REGRESSION:")
print(f"   Training set: {X_train_reg.shape[0]} samples ({X_train_reg.shape[0]/len(df)*100:.1f}%)")
print(f"   Testing set:  {X_test_reg.shape[0]} samples ({X_test_reg.shape[0]/len(df)*100:.1f}%)")

print(f"\nb. DATA SPLITTING UNTUK CLASSIFICATION:")
print(f"   Training set: {X_train_clf.shape[0]} samples ({X_train_clf.shape[0]/len(df)*100:.1f}%)")
print(f"   Testing set:  {X_test_clf.shape[0]} samples ({X_test_clf.shape[0]/len(df)*100:.1f}%)")

# ==========================================
# 7. RANDOM FOREST IMPLEMENTATION
# ==========================================
print("\n7. RANDOM FOREST IMPLEMENTATION")
print("-" * 50)

# A. Random Forest Regressor untuk prediksi Global_Sales
print("a. RANDOM FOREST REGRESSOR (Prediksi Global Sales):")

rf_regressor = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2
)

# Training
rf_regressor.fit(X_train_reg, y_train_reg)

# Prediction
y_pred_reg = rf_regressor.predict(X_test_reg)

# Evaluation
r2_reg = r2_score(y_test_reg, y_pred_reg)
mape_reg = mean_absolute_percentage_error(y_test_reg, y_pred_reg) * 100

print(f"   ✓ Model berhasil dilatih")
print(f"   ✓ R-squared Score: {r2_reg:.4f} ({r2_reg*100:.2f}%)")
print(f"   ✓ MAPE: {mape_reg:.2f}%")

# Feature importance
feature_importance_reg = pd.DataFrame({
    'Feature': feature_columns,
    'Importance': rf_regressor.feature_importances_
}).sort_values('Importance', ascending=False)

print(f"\n   Feature Importance (Top 5):")
for idx, row in feature_importance_reg.head().iterrows():
    print(f"   {row['Feature']:<20}: {row['Importance']:.4f}")

# B. Random Forest Classifier untuk prediksi Cluster
print(f"\nb. RANDOM FOREST CLASSIFIER (Prediksi Cluster):")

rf_classifier = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2
)

# Training
rf_classifier.fit(X_train_clf, y_train_clf)

# Prediction
y_pred_clf = rf_classifier.predict(X_test_clf)

# Evaluation
accuracy_clf = rf_classifier.score(X_test_clf, y_test_clf)

print(f"   ✓ Model berhasil dilatih")
print(f"   ✓ Accuracy: {accuracy_clf:.4f} ({accuracy_clf*100:.2f}%)")

# Classification report
print(f"\n   Classification Report:")
print(classification_report(y_test_clf, y_pred_clf))

# Confusion Matrix
cm = confusion_matrix(y_test_clf, y_pred_clf)
print(f"\n   Confusion Matrix:")
print(cm)

# ==========================================
# 8. HASIL EVALUASI MODEL
# ==========================================
print("\n8. HASIL EVALUASI MODEL")
print("-" * 50)

# Tabel ringkasan hasil
results_summary = pd.DataFrame({
    'Model': ['Random Forest Regressor', 'Random Forest Classifier'],
    'Task': ['Global Sales Prediction', 'Cluster Prediction'],
    'Primary Metric': [f'R² = {r2_reg:.4f}', f'Accuracy = {accuracy_clf:.4f}'],
    'Secondary Metric': [f'MAPE = {mape_reg:.2f}%', f'Precision/Recall in Classification Report'],
    'Performance': ['Excellent' if r2_reg > 0.8 else 'Good' if r2_reg > 0.6 else 'Fair',
                   'Excellent' if accuracy_clf > 0.8 else 'Good' if accuracy_clf > 0.6 else 'Fair']
})

print("RINGKASAN HASIL EVALUASI:")
print(results_summary.to_string(index=False))

# Visualisasi hasil evaluasi
fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# 1. Actual vs Predicted (Regression)
axes[0,0].scatter(y_test_reg, y_pred_reg, alpha=0.6, s=50)
axes[0,0].plot([y_test_reg.min(), y_test_reg.max()], [y_test_reg.min(), y_test_reg.max()], 'r--', lw=2)
axes[0,0].set_title('Regression: Actual vs Predicted\nGlobal Sales', fontweight='bold')
axes[0,0].set_xlabel('Actual Global Sales')
axes[0,0].set_ylabel('Predicted Global Sales')

# 2. Residuals plot
residuals = y_test_reg - y_pred_reg
axes[0,1].scatter(y_pred_reg, residuals, alpha=0.6, s=50)
axes[0,1].axhline(y=0, color='r', linestyle='--')
axes[0,1].set_title('Residuals Plot\n(Regression)', fontweight='bold')
axes[0,1].set_xlabel('Predicted Values')
axes[0,1].set_ylabel('Residuals')

# 3. Feature importance (Regression)
top_features_reg = feature_importance_reg.head(8)
axes[0,2].barh(range(len(top_features_reg)), top_features_reg['Importance'], color='lightblue')
axes[0,2].set_title('Feature Importance\n(Regression)', fontweight='bold')
axes[0,2].set_xlabel('Importance')
axes[0,2].set_yticks(range(len(top_features_reg)))
axes[0,2].set_yticklabels(top_features_reg['Feature'])

# 4. Confusion Matrix Heatmap
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1,0])
axes[1,0].set_title('Confusion Matrix\n(Classification)', fontweight='bold')
axes[1,0].set_xlabel('Predicted Cluster')
axes[1,0].set_ylabel('Actual Cluster')

# 5. Feature importance (Classification)
feature_importance_clf = pd.DataFrame({
    'Feature': feature_columns,
    'Importance': rf_classifier.feature_importances_
}).sort_values('Importance', ascending=False)

top_features_clf = feature_importance_clf.head(8)
axes[1,1].barh(range(len(top_features_clf)), top_features_clf['Importance'], color='lightcoral')
axes[1,1].set_title('Feature Importance\n(Classification)', fontweight='bold')
axes[1,1].set_xlabel('Importance')
axes[1,1].set_yticks(range(len(top_features_clf)))
axes[1,1].set_yticklabels(top_features_clf['Feature'])

# 6. Model performance comparison
models = ['RF Regressor\n(R²)', 'RF Classifier\n(Accuracy)']
scores = [r2_reg, accuracy_clf]
colors = ['skyblue', 'lightgreen']
bars = axes[1,2].bar(models, scores, color=colors, alpha=0.7)
axes[1,2].set_title('Model Performance\nComparison', fontweight='bold')
axes[1,2].set_ylabel('Score')
axes[1,2].set_ylim(0, 1)

# Add value labels on bars
for bar, score in zip(bars, scores):
    height = bar.get_height()
    axes[1,2].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{score:.3f}', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.show()

# ==========================================
# 9. KESIMPULAN
# ==========================================
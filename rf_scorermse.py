import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ===============================
# 1. Load Dataset
# ===============================
df = pd.read_csv("vgsales.csv")

# Drop baris dengan NaN di kolom penting
df = df.dropna(subset=['Global_Sales', 'NA_Sales', 'EU_Sales', 'JP_Sales', 'Other_Sales'])

# Pilih fitur numerik untuk clustering & regresi
features = ['NA_Sales', 'EU_Sales', 'JP_Sales', 'Other_Sales']
X = df[features].values
y = df['Global_Sales'].values

# ===============================
# 2. Preprocessing
# ===============================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ===============================
# 3. Clustering (KMeans) + PCA
# ===============================
kmeans = KMeans(n_clusters=3, random_state=42)
cluster_labels = kmeans.fit_predict(X_scaled)
sil_score = silhouette_score(X_scaled, cluster_labels)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# ===============================
# 4. Regressor (Global_Sales)
# ===============================
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

# ===============================
# 5. Visualisasi Gabungan
# ===============================
plt.figure(figsize=(10, 6))

scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=cluster_labels, cmap='viridis', alpha=0.8)
plt.colorbar(scatter, label='Cluster')

plt.title(f'KMeans Clustering Visualization\nSilhouette Score: {sil_score:.2f}')
plt.xlabel('PCA Component 1')
plt.ylabel('PCA Component 2')

# Add RMSE and R² in text box
summary_text = (
    "===== FINAL SUMMARY =====\n"
    f"Silhouette Score (Clustering): {sil_score:.2f}\n"
    f"Random Forest RMSE: {rmse:.2f}\n"
    f"Random Forest R² Score: {r2:.2f}"
)
plt.gcf().text(0.65, 0.35, summary_text, fontsize=10, fontfamily='monospace',
               bbox=dict(facecolor='black', alpha=0.7), color='white')

plt.tight_layout()
plt.show()
# ===============================
# 6. Cetak RMSE dan R² ke terminal
# ===============================
print("===== FINAL SUMMARY =====")
print(f"✅ Silhouette Score     : {sil_score:.2f}")
print(f"✅ Random Forest RMSE   : {rmse:.2f}")
print(f"✅ Random Forest R²     : {r2:.2f}")

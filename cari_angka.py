import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# 1. Load & Filter Data
print("Loading data...")
df = pd.read_csv('Crimes_-_2001_to_Present.csv')
df = df[df['Year'].isin([2023, 2024])]
df = df.dropna(subset=['Latitude', 'Longitude'])

# Siapkan data
X = df[['Latitude', 'Longitude']]
print(f"Total Data: {len(X)}")

# 2. Jalankan K-Means
print("Menghitung K-Means...")
kmeans = KMeans(n_clusters=3, init='k-means++', random_state=42, n_init=10)
labels = kmeans.fit_predict(X)

# 3. Print SSE (Inertia)
print("-" * 30)
print(f"Nilai SSE (Inertia): {kmeans.inertia_:.2f}")
print("-" * 30)

# 4. Hitung Silhouette Score
# PENTING: Silhouette Score sangat berat untuk ratusan ribu data.
# Kita gunakan SAMPLING (contoh: 10.000 data) agar laptop tidak hang.
print("Sedang menghitung Silhouette Score (menggunakan sampling 10.000 data)...")
X_sample = X.sample(n=10000, random_state=42)
labels_sample = kmeans.predict(X_sample)

score = silhouette_score(X_sample, labels_sample)
print(f"Silhouette Score: {score:.4f}")
print("-" * 30)
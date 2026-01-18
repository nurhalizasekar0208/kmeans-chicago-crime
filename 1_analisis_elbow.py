import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# 1. Load Data
print("Sedang membaca dataset... (Mungkin agak lama)")
df = pd.read_csv('Crimes_-_2001_to_Present.csv')

# 2. Preprocessing (Filter Tahun 2023-2024 & Hapus Data Kosong)
print("Sedang memfilter data tahun 2023-2024...")
df_filtered = df[df['Year'].isin([2023, 2024])].copy()
df_clean = df_filtered.dropna(subset=['Latitude', 'Longitude'])

# Ambil hanya koordinat
X = df_clean[['Latitude', 'Longitude']]
print(f"Total data bersih yang diproses: {len(X)} baris")

# 3. Hitung Elbow Method (K=1 sampai K=10)
sse = []
K_range = range(1, 11)

print("Sedang menghitung Elbow (Iterasi 1-10)...")
for k in K_range:
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    kmeans.fit(X)
    sse.append(kmeans.inertia_)
    print(f"K={k} selesai. SSE: {kmeans.inertia_}")

# 4. Gambar Grafik
plt.figure(figsize=(10, 6))
plt.plot(K_range, sse, marker='o', linestyle='--')
plt.title('Metode Elbow: Penentuan Jumlah Klaster Optimal')
plt.xlabel('Jumlah Klaster (K)')
plt.ylabel('Sum of Squared Errors (SSE)')
plt.grid(True)
plt.axvline(x=3, color='r', linestyle='--', label='K Optimal (K=3)')
plt.legend()
plt.show()
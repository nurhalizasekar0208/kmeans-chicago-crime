import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans

# 1. Load & Filter Data
print("Loading data...")
df = pd.read_csv('Crimes_-_2001_to_Present.csv')
df = df[df['Year'].isin([2023, 2024])]
df = df.dropna(subset=['Latitude', 'Longitude'])
X = df[['Latitude', 'Longitude']]

# 2. K-Means
print("Menjalankan K-Means...")
kmeans = KMeans(n_clusters=3, init='k-means++', random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X)

# 3. Analisis Karakteristik (Top 5 Kejahatan per Klaster)
print("Membuat Grafik...")
plt.figure(figsize=(18, 6))

# --- INI BAGIAN YANG DIUBAH (Daftar Warna) ---
# Klaster 0: Merah, Klaster 1: Oranye/Kuning, Klaster 2: Hijau
# Kode Hex ini disesuaikan supaya mirip warna slide presentasi kamu
warna_manual = ['#D32F2F', '#FBC02D', '#388E3C'] 

for i in range(3):
    # Ambil data klaster i
    data_cluster = df[df['Cluster'] == i]
    
    # Hitung jenis kejahatan terbanyak
    top_crimes = data_cluster['Primary Type'].value_counts().head(5)
    
    # Gambar Subplot
    plt.subplot(1, 3, i+1)
    
    # --- PERUBAHAN DI SINI ---
    # Menggunakan parameter 'color' untuk mewarnai satu grafik penuh dengan satu warna
    sns.barplot(x=top_crimes.values, y=top_crimes.index, color=warna_manual[i])
    
    plt.title(f'Klaster {i} (Total Data: {len(data_cluster)})')
    plt.xlabel('Jumlah Kejadian')

plt.tight_layout()
print("Selesai! Grafik muncul.")
plt.show()
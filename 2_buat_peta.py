import pandas as pd
import folium
from sklearn.cluster import KMeans

# 1. Load & Filter Data
print("Loading data...")
df = pd.read_csv('Crimes_-_2001_to_Present.csv')
df = df[df['Year'].isin([2023, 2024])]
df = df.dropna(subset=['Latitude', 'Longitude'])

# Siapkan koordinat
X = df[['Latitude', 'Longitude']]

# 2. Eksekusi K-Means (K=3)
print("Menjalankan K-Means...")
kmeans = KMeans(n_clusters=3, init='k-means++', random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X)

# 3. Buat Peta Dasar (Pusat di Chicago)
print("Sedang menggambar peta...")
map_chicago = folium.Map(location=[41.8781, -87.6298], zoom_start=11)

# MENGUBAH URUTAN WARNA (Agar sesuai PPT: Selatan=Oranye, Utara=Merah)
# Urutan klaster saat ini: 0=Selatan, 1=Utara, 2=Pusat
colors = ['orange', 'red', 'green']

# SAMPLING: Kita ambil 5000 titik saja supaya browser tidak crash/berat saat dibuka
# (K-Means tetap menghitung dari SEMUA data, tapi yang digambar cuma sampel)
df_sample = df.sample(n=5000, random_state=42)

# Gambar Titik Kejahatan
for _, row in df_sample.iterrows():
    folium.CircleMarker(
        location=[row['Latitude'], row['Longitude']],
        radius=2,
        color=colors[row['Cluster']],
        fill=True,
        fill_opacity=0.6,
        popup=f"Kejahatan: {row['Primary Type']}"
    ).add_to(map_chicago)

# 4. Gambar Centroid (Bintang Hitam)
centroids = kmeans.cluster_centers_
for i, coord in enumerate(centroids):
    folium.Marker(
        location=[coord[0], coord[1]],
        popup=f"Pusat Klaster {i}",
        icon=folium.Icon(color='black', icon='star')
    ).add_to(map_chicago)

# 5. Simpan File
nama_file = "Peta_Kriminalitas_Chicago_2024.html"
map_chicago.save(nama_file)
print(f"Berhasil! Peta tersimpan sebagai: {nama_file}")
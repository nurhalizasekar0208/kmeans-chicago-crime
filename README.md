# 🛡️ Chicago Crime Spatial Analysis using K-Means

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-KMeans-green)
![Status](https://img.shields.io/badge/Status-Completed-success)

## 📌 Project Overview
This project applies **K-Means Clustering** (Unsupervised Learning) to analyze crime patterns in Chicago using dataset from **2023-2024**. The goal is to categorize the city into optimized security zones based on geospatial data (Latitude & Longitude) to assist in strategic police resource allocation.

**Key Findings:**
- The optimal number of clusters is **3 (K=3)** based on the Elbow Method.
- Chicago is divided into three zones: **North (Theft), Central (Theft), and South (Battery/Violence)**.

## 📂 Project Structure
- `1_analisis_elbow.py` : Script to determine the optimal K using Elbow Method.
- `2_buat_peta.py` : Main script to generate the interactive Folium map.
- `analisis_bab4.py` : Script to visualize crime characteristics (Bar Charts).
- `cari_angka.py` : Script to calculate SSE and Silhouette Score for validation.
- `index.html` : Web dashboard interface to view the results.
- `Crimes_-_2001_to_Present.csv` : Dataset (Source: Chicago Data Portal).

## 🛠️ Tech Stack
- **Language:** Python
- **Libraries:**
  - `Pandas` (Data Manipulation)
  - `Scikit-Learn` (K-Means Algorithm)
  - `Folium` (Interactive Map Visualization)
  - `Matplotlib & Seaborn` (Statistical Charts)

## 🚀 How to Run
1. **Clone the repository**
   ```bash
   git clone [https://github.com/username-kamu/chicago-crime-clustering.git](https://github.com/username-kamu/chicago-crime-clustering.git)
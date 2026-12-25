# -*- coding: utf-8 -*-
"""
Created on Thu Oct 15 20:41:20 2026

@author: utkut
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

import time
import warnings
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')

# Toplam süre ve CPU ölçümü için en başta başlat
toplam_sure_baslangic = time.perf_counter()
t_genel_cpu_start = time.process_time()

# Adım sürelerini saklayacağımız yapı
sure_raporu = {}

veriler = pd.read_csv('sarap_verisi.csv')

# Gerçek şarap sınıfları (SADECE değerlendirme için, modele verilmiyor)
from sklearn.datasets import load_wine
from sklearn.metrics import adjusted_rand_score
gercek_siniflar = load_wine().target

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_model = scaler.fit_transform(veriler)
veriler_scaled = pd.DataFrame(X_model, columns=veriler.columns)


#HİPER PARAMETRE OPTİMİZASYONU 

# =============================================================================
# 1. FACTOR ANALYSIS (FA) İLE BOYUT İNDİRGEME VE OPTİMİZASYON
# =============================================================================
t_fa = time.perf_counter()
from sklearn.decomposition import FactorAnalysis

# FA için log-likelihood değerine göre en iyi bileşen sayısını bulma
n_components_range = range(2, 11)
fa_scores = []

from sklearn.model_selection import cross_val_score
for n in n_components_range:
    fa = FactorAnalysis(n_components=n, random_state=42)
    # 5 katlı cross-validation: model görmediği veride ne kadar iyi?
    fa_scores.append(cross_val_score(fa, X_model, cv=5).mean())

n_fa = list(n_components_range)[int(np.argmax(fa_scores))]
print(f"\nCross-validation ile seçilen FA bileşen sayısı: {n_fa}")

plt.figure(figsize=(8, 4))
plt.plot(n_components_range, fa_scores, 'mo-', linewidth=2)
plt.axvline(n_fa, color='gray', linestyle='--', label=f'Seçilen n={n_fa}')
plt.title('Faktör Analizi (FA): Optimum Bileşen Sayısı (CV Log-Likelihood)')
plt.xlabel('Bileşen Sayısı (n_components)')
plt.ylabel('Ortalama CV Log-Likelihood Skoru')
plt.legend()
plt.grid(True)
plt.show()

# 2 Boyutlu Görselleştirme
fa_opt = FactorAnalysis(n_components=n_fa, random_state=42)
X_fa = fa_opt.fit_transform(X_model)

# --- Faktörlerin Anlamı Tablosu ---
# Yük (loading): bir kimyasalın o faktörle ne kadar ilişkili olduğu (-1 ile +1 arası)
fa_yukler = pd.DataFrame(fa_opt.components_.T, index=veriler.columns,
                         columns=[f'F{i+1}' for i in range(n_fa)])

# Tabloda okunaklı görünsün diye kısa değişken adları
kisa_ad = {
    'alcohol': 'Alcohol', 'malic_acid': 'Malic acid', 'ash': 'Ash',
    'alcalinity_of_ash': 'Alcalinity', 'magnesium': 'Magnesium',
    'total_phenols': 'Total phenols', 'flavanoids': 'Flavanoids',
    'nonflavanoid_phenols': 'Nonflav. phenols', 'proanthocyanins': 'Proanthocyanins',
    'color_intensity': 'Color intensity', 'hue': 'Hue',
    'od280/od315_of_diluted_wines': 'OD280', 'proline': 'Proline'
}

# Yorumlar, yük tablosuna bakılarak yazıldı (n_fa değişirse güncellenmeli)
faktor_yorumlari = {
    'F1': 'Fenolik yapı faktörü: şarabın polifenol zenginliği',
    'F2': 'Mineral / kül faktörü',
    'F3': 'Gövde faktörü: alkol, renk ve proline birlikte',
    'F4': 'Zayıf faktör; Lasso da bunu eliyor',
}

guclu_esik = 0.40   # |yük| >= 0.40 olan değişkenler "güçlü" sayılır
tablo_satirlari = []
for f in fa_yukler.columns:
    sirali = fa_yukler[f].reindex(fa_yukler[f].abs().sort_values(ascending=False).index)
    guclu = sirali[sirali.abs() >= guclu_esik].head(4)
    if guclu.empty:   # hiç güçlü yük yoksa en büyük 2 yükü göster
        guclu = sirali.head(2)
    tablo_satirlari.append({
        'Faktör': f,
        'Güçlü yükü olan değişkenler': ', '.join(f"{kisa_ad[d]} ({y:.2f})" for d, y in guclu.items()),
        'Yorum': faktor_yorumlari.get(f, '-')
    })

fa_anlam_tablosu = pd.DataFrame(tablo_satirlari)
g1 = max(len(s) for s in fa_anlam_tablosu['Güçlü yükü olan değişkenler'])
print(f"\n--- Faktörlerin Anlamı (n={n_fa}) ---")
print(f"{'Faktör':<8}{'Güçlü yükü olan değişkenler':<{g1+3}}Yorum")
print("-" * (8 + g1 + 3 + max(len(s) for s in fa_anlam_tablosu['Yorum'])))
for _, satir in fa_anlam_tablosu.iterrows():
    print(f"{satir['Faktör']:<8}{satir['Güçlü yükü olan değişkenler']:<{g1+3}}{satir['Yorum']}")

veriler['FA1'] = X_fa[:, 0]
veriler['FA2'] = X_fa[:, 1]

# Henüz kümeleme yapılmadı -> tek renk, colorbar yok
plt.figure(figsize=(10, 6))
plt.scatter(veriler['FA1'], veriler['FA2'], color='steelblue',
            edgecolors='k', s=80, alpha=0.8)
plt.title(f'Faktör Analizi Sonrası Veri (n={n_fa}, ilk 2 faktör) - Kümeleme Öncesi')
plt.xlabel('FA Bileşen 1')
plt.ylabel('FA Bileşen 2')
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()
X_model = X_fa

sure_raporu['Factor Analysis İşlemleri'] = time.perf_counter() - t_fa

from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

# =============================================================================
# 2. STANDART K-MEANS HİPERPARAMETRE VE METRİK TARAMASI (k=2..10)
# =============================================================================
wcss, sil, db, ch = [], [], [], []
k_range = range(2, 11)

t0 = time.perf_counter()

for k in k_range:
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    etiket = kmeans.fit_predict(X_model)
    wcss.append(kmeans.inertia_)
    sil.append(silhouette_score(X_model, etiket))
    db.append(davies_bouldin_score(X_model, etiket))
    ch.append(calinski_harabasz_score(X_model, etiket))

sure_raporu['1. K-Means Grid (k=2..10)'] = time.perf_counter() - t0

sonuc = pd.DataFrame({
    'k': list(k_range),
    'WCSS': wcss,
    'Silhouette': sil,
    'Davies-Bouldin': db,
    'Calinski-Harabasz': ch
})
print("\n--- K-Means Hiperparametre & Performans Tablosu ---")
print(sonuc.round(3).to_string(index=False))

# Optimum k: Silhouette'i en yüksek olan k (elle yazmak yerine tablodan seç)
optimum_k = int(sonuc.loc[sonuc['Silhouette'].idxmax(), 'k'])
print(f"\nSilhouette'e göre seçilen optimum k: {optimum_k}")

# WCSS (Elbow) ve Silhouette Grafiği
fig, ax1 = plt.subplots(figsize=(8, 4))
ax1.plot(k_range, wcss, 'bo-', label='WCSS')
ax1.set_xlabel('Küme Sayısı (k)')
ax1.set_ylabel('WCSS', color='b')
ax1.tick_params(axis='y', labelcolor='b')

ax2 = ax1.twinx()
ax2.plot(k_range, sil, 'ro--', label='Silhouette')
ax2.set_ylabel('Silhouette Skoru', color='r')
ax2.tick_params(axis='y', labelcolor='r')

plt.title('Optimum Küme Sayısı Tespiti (Elbow & Silhouette)')
plt.grid(True)
plt.show()

# =============================================================================
# 3. FARKLI UZAKLIK METRİKLERİ İLE WCSS VE KÜMELEME ANALİZİ
# =============================================================================
def custom_kmeans_metrics(X_data, k, metric='euclidean', max_iters=100, p_minkowski=3, random_state=42):
    """
    Farklı uzaklık türleriyle K-Means / K-Medians kümelemesi ve WCSS hesabı yapar.
    - euclidean: Standart L2 (Merkez = Ortalama)
    - cityblock: Manhattan L1 (Merkez = Medyan -> K-Medians)
    - cosine: Kosinüs Mesafesi
    - minkowski: Lp normu (p parametresi ile)
    """
    np.random.seed(random_state)
    idx = np.random.choice(len(X_data), k, replace=False)
    centroids = X_data[idx].copy()
    
    for _ in range(max_iters):
        if metric == 'minkowski':
            distances = cdist(X_data, centroids, metric='minkowski', p=p_minkowski)
        else:
            distances = cdist(X_data, centroids, metric=metric)
            
        labels = np.argmin(distances, axis=1)
        new_centroids = np.zeros_like(centroids)
        
        for c_idx in range(k):
            points = X_data[labels == c_idx]
            if len(points) > 0:
                if metric == 'cityblock':
                    new_centroids[c_idx] = np.median(points, axis=0)
                else:
                    new_centroids[c_idx] = np.mean(points, axis=0)
            else:
                new_centroids[c_idx] = centroids[c_idx]
                
        if np.allclose(centroids, new_centroids, atol=1e-4):
            break
        centroids = new_centroids

    wcss_val = 0.0
    for c_idx in range(k):
        points = X_data[labels == c_idx]
        if len(points) > 0:
            c = centroids[c_idx].reshape(1, -1)
            if metric == 'minkowski':
                dists = cdist(points, c, metric='minkowski', p=p_minkowski)
            else:
                dists = cdist(points, c, metric=metric)
            wcss_val += np.sum(dists ** 2)
            
    return labels, centroids, wcss_val

metrikler = {
    'Öklid (L2)': 'euclidean',
    'Manhattan (L1)': 'cityblock',
    'Kosinüs': 'cosine',
    'Minkowski (p=3)': 'minkowski'
}

k_test_range = range(2, 11)
wcss_sonuclari = {m_ad: [] for m_ad in metrikler.keys()}
sil_sonuclari = {m_ad: [] for m_ad in metrikler.keys()}
ari_sonuclari = {m_ad: [] for m_ad in metrikler.keys()}

t0 = time.perf_counter()

print("\n--- FARKLI UZAKLIK METRİKLERİ İLE HESAPLAMALAR YAPILIYOR ---")
for m_ad, m_kod in metrikler.items():
    for k_val in k_test_range:
        etiketler, _, wcss_hesaplanan = custom_kmeans_metrics(X_model, k=k_val, metric=m_kod)
        wcss_sonuclari[m_ad].append(wcss_hesaplanan)
        # Adil karşılaştırma: hepsi AYNI ölçütle (Öklid silhouette) ölçülüyor
        sil_sonuclari[m_ad].append(silhouette_score(X_model, etiketler, metric='euclidean'))
        ari_sonuclari[m_ad].append(adjusted_rand_score(gercek_siniflar, etiketler))

sure_raporu['2. Custom Uzaklık Metrikleri Döngüsü'] = time.perf_counter() - t0

# Metrik Karşılaştırma Grafikleri
# (WCSS grafiği kaldırıldı: farklı metriklerin WCSS'leri farklı ölçekte, karşılaştırılamaz)
fig, axes = plt.subplots(1, 2, figsize=(16, 5))

for m_ad in metrikler.keys():
    axes[0].plot(k_test_range, sil_sonuclari[m_ad], marker='s', linestyle='--', label=m_ad)
axes[0].set_title('Farklı Uzaklık Türlerine Göre Silhouette (hepsi Öklid ile ölçüldü)')
axes[0].set_xlabel('Küme Sayısı (k)')
axes[0].set_ylabel('Silhouette Skoru')
axes[0].legend()
axes[0].grid(True)

for m_ad in metrikler.keys():
    axes[1].plot(k_test_range, ari_sonuclari[m_ad], marker='o', label=m_ad)
axes[1].set_title('Farklı Uzaklık Türlerine Göre ARI (Gerçek Sınıflarla Uyum)')
axes[1].set_xlabel('Küme Sayısı (k)')
axes[1].set_ylabel('ARI')
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.show()

# Optimum k için Metrik Karşılaştırma Tablosu
k_opt_idx = list(k_test_range).index(optimum_k)
k_opt_karsilastirma = pd.DataFrame({
    'Uzaklık Türü': list(metrikler.keys()),
    f'Silhouette (k={optimum_k})': [sil_sonuclari[m][k_opt_idx] for m in metrikler.keys()],
    f'ARI (k={optimum_k})': [ari_sonuclari[m][k_opt_idx] for m in metrikler.keys()]
})
print(f"\nk={optimum_k} İçin Metrik Karşılaştırma Tablosu:")
print(k_opt_karsilastirma.round(3).to_string(index=False))

# =============================================================================
# 4. NİHAİ MODELİN UYGULANMASI VE ETİKET ATAMASI
# =============================================================================
# optimum_k, 1. bölümdeki tablodan otomatik seçildi
kmeans_final = KMeans(n_clusters=optimum_k, init='k-means++', random_state=42, n_init=10)
veriler['Cluster'] = kmeans_final.fit_predict(X_model)

print(f"\n--- Nihai Model Başarı Metrikleri (k={optimum_k}) ---")
print(f"Silhouette Skoru: {silhouette_score(X_model, veriler['Cluster']):.4f}")
print(f"Davies-Bouldin Endeksi: {davies_bouldin_score(X_model, veriler['Cluster']):.4f}")
print(f"Calinski-Harabasz Skoru: {calinski_harabasz_score(X_model, veriler['Cluster']):.2f}")
print(f"ARI (Gerçek Sınıflarla Uyum): {adjusted_rand_score(gercek_siniflar, veriler['Cluster']):.4f}")

# =============================================================================
# 5. PCA İLE BOYUT İNDİRGEME VE GÖRSELLEŞTİRME
# =============================================================================
# 13 boyutlu veriyi görselleştirmek için 2 boyuta düşürüyoruz
t_pca = time.perf_counter()
from sklearn.decomposition import PCA
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_model)

# İndirgenmiş bileşenleri veri setine ekleyelim
veriler['PCA1'] = X_pca[:, 0]
veriler['PCA2'] = X_pca[:, 1]

# Varyans korunma oranını yazdıralım
varyans = pca.explained_variance_ratio_
print(f"\nPCA Bileşen 1 Varyans: %{varyans[0]*100:.1f}")
print(f"PCA Bileşen 2 Varyans: %{varyans[1]*100:.1f}")

# Grafik
plt.figure(figsize=(10, 6))
scatter = plt.scatter(veriler['PCA1'], veriler['PCA2'], 
                      c=veriler['Cluster'], cmap='viridis', 
                      edgecolors='k', s=80, alpha=0.8)

plt.title(f'PCA İle Kümelerin (k={optimum_k}) 2 Boyutlu Uzayda Görünümü')
plt.xlabel(f'PCA 1 (%{varyans[0]*100:.1f})')
plt.ylabel(f'PCA 2 (%{varyans[1]*100:.1f})')
plt.colorbar(scatter, label='Küme Numarası')
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()
sure_raporu['PCA İşlemleri (2D ve 3D)'] = time.perf_counter() - t_pca


# =============================================================================
# 6. PCA İLE 3 BOYUTLU (3D) İNDİRGEME VE GÖRSELLEŞTİRME
# =============================================================================
# Veriyi bu kez 3 boyuta düşürüyoruz
t_pca = time.perf_counter()
pca_3d = PCA(n_components=3, random_state=42)
X_pca_3d = pca_3d.fit_transform(X_model)

veriler['PCA1_3D'] = X_pca_3d[:, 0]
veriler['PCA2_3D'] = X_pca_3d[:, 1]
veriler['PCA3_3D'] = X_pca_3d[:, 2]

varyans_3d = pca_3d.explained_variance_ratio_
print(f"\n--- 3 Boyutlu PCA Varyans Oranları ---")
print(f"PCA Bileşen 1: %{varyans_3d[0]*100:.1f}")
print(f"PCA Bileşen 2: %{varyans_3d[1]*100:.1f}")
print(f"PCA Bileşen 3: %{varyans_3d[2]*100:.1f}")
print(f"Toplam Korunan Varyans (Bilgi): %{sum(varyans_3d)*100:.1f}")

# 3D Grafik
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

scatter_3d = ax.scatter(veriler['PCA1_3D'], veriler['PCA2_3D'], veriler['PCA3_3D'],
                        c=veriler['Cluster'], cmap='viridis', 
                        edgecolors='k', s=60, alpha=0.8)

ax.set_title(f'PCA İle Kümelerin (k={optimum_k}) 3 Boyutlu Uzayda Görünümü')
ax.set_xlabel(f'PCA 1 (%{varyans_3d[0]*100:.1f})')
ax.set_ylabel(f'PCA 2 (%{varyans_3d[1]*100:.1f})')
ax.set_zlabel(f'PCA 3 (%{varyans_3d[2]*100:.1f})')

plt.colorbar(scatter_3d, label='Küme Numarası', pad=0.1)
plt.show()
sure_raporu['PCA İşlemleri (2D ve 3D)'] += time.perf_counter() - t_pca

# =============================================================================
# 7. LDA İLE BOYUT İNDİRGEME VE KÜME AYRIŞTIRMA (PCA'e Alternatif)
# =============================================================================
# Kümeleri hedef (y) değişkeni olarak verip 2 boyuta indirgiyoruz
t_lda = time.perf_counter()
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
lda = LinearDiscriminantAnalysis(n_components=2)

# Dikkat: PCA'den farklı olarak burada modele 'veriler['Cluster']' bilgisini de veriyoruz!
X_lda = lda.fit_transform(X_model, veriler['Cluster'])

veriler['LDA1'] = X_lda[:, 0]
veriler['LDA2'] = X_lda[:, 1]

lda_varyans = lda.explained_variance_ratio_
print(f"\n--- LDA Kümeler Arası Ayrıştırma Gücü ---")
print(f"LDA Bileşen 1: %{lda_varyans[0]*100:.1f}")
print(f"LDA Bileşen 2: %{lda_varyans[1]*100:.1f}")
print(f"Not: {optimum_k} küme için LDA en fazla {optimum_k-1} bileşen üretir; bu bileşenlerin "
      f"toplamı her zaman %100'dür. Bu bir başarı ölçüsü değil, sadece görselleştirmedir.")
# LDA K-Means'in kendi etiketleriyle eğitildi; gerçek doğruluk için ARI'ye bak.

# LDA Grafiği
plt.figure(figsize=(10, 6))
scatter_lda = plt.scatter(veriler['LDA1'], veriler['LDA2'], 
                          c=veriler['Cluster'], cmap='viridis', 
                          edgecolors='k', s=80, alpha=0.8)

plt.title(f'LDA İle Kümelerin (k={optimum_k}) Sınıfsal Ayrışımı')
plt.xlabel(f'LDA 1 (%{lda_varyans[0]*100:.1f})')
plt.ylabel(f'LDA 2 (%{lda_varyans[1]*100:.1f})')
plt.colorbar(scatter_lda, label='Küme Numarası')
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()
sure_raporu['LDA İşlemleri'] = time.perf_counter() - t_lda

# =============================================================================
# 8. LASSO (L1) VE RIDGE (L2) CEZALI SINIFLANDIRMA İLE ÖZELLİK SEÇİMİ
# =============================================================================
# K-Means ile atanan kümeleri hedef (y) değişkeni olarak alıyoruz
t_lasso = time.perf_counter()
from sklearn.linear_model import LogisticRegression
y = veriler['Cluster']
# Orijinal 13 kimyasal özelliğin isimlerini alıyoruz (Sonradan eklenen PCA/LDA sütunlarını almamak için)
ozellik_isimleri = [f"FA Bileşeni {i+1}" for i in range(X_model.shape[1])]

# LASSO (L1) Modeli: Önemsiz özelliklerin katsayılarını tam 0 yapar (Feature Selection)
# C=0.1 (Düzenlileştirme gücü), L1'in bazı özellikleri sıfırlaması için bilinçli seçildi
lasso_model = LogisticRegression(penalty='l1', solver='liblinear', C=0.1, random_state=42)
lasso_model.fit(X_model, y)

# RIDGE (L2) Modeli: Katsayıları küçültür ama sıfırlamaz
ridge_model = LogisticRegression(penalty='l2', solver='lbfgs', C=0.1, random_state=42, max_iter=1000)
ridge_model.fit(X_model, y)

# optimum_k farklı küme olduğu için her özelliğin optimum_k farklı katsayısı oluşur.
# O özelliğin genel önemini bulmak için katsayıların mutlak ortalamasını alıyoruz:
lasso_katsayilar = np.mean(np.abs(lasso_model.coef_), axis=0)
ridge_katsayilar = np.mean(np.abs(ridge_model.coef_), axis=0)

# Görselleştirme: Lasso ve Ridge Katsayılarının Karşılaştırılması
fig, ax = plt.subplots(figsize=(12, 6))
x_index = np.arange(len(ozellik_isimleri))
bar_width = 0.35

# Çubukları yan yana çizdiriyoruz
ax.bar(x_index - bar_width/2, lasso_katsayilar, bar_width, label='Lasso (L1)', color='crimson')
ax.bar(x_index + bar_width/2, ridge_katsayilar, bar_width, label='Ridge (L2)', color='royalblue')

ax.set_xlabel('FA Faktörleri')
ax.set_ylabel('Önem Derecesi (Katsayı Büyüklüğü)')
ax.set_title('Lasso vs Ridge: Kümeleri Ayırmada En Etkili Özellikler')
ax.set_xticks(x_index)
ax.set_xticklabels(ozellik_isimleri, rotation=45, ha='right')
ax.legend()

plt.grid(axis='y', linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()
sure_raporu['Lasso ve Ridge İşlemleri'] = time.perf_counter() - t_lasso



# =============================================================================
# 9. DBSCAN ALGORİTMASI: HİPERPARAMETRE OPTİMİZASYONU VE METRİKLER
# =============================================================================
t_dbscan = time.perf_counter()
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors

# 9.1 K-Mesafe (Dirsek) Grafiği ile Epsilon (eps) Seçimi
min_pts_k = 4
# +1: kneighbors noktanın kendisini de (mesafe 0) ilk komşu olarak sayar
neigh = NearestNeighbors(n_neighbors=min_pts_k + 1)
nbrs = neigh.fit(X_model)
distances, indices = nbrs.kneighbors(X_model)

# Mesafeleri sıralayıp grafiğe dökme
distances = np.sort(distances[:, min_pts_k])

plt.figure(figsize=(8, 4))
plt.plot(distances, color='darkorange')
plt.title(f'DBSCAN İçin K-Mesafe Grafiği (MinPts={min_pts_k})')
plt.xlabel('Veri Noktaları (Mesafeye Göre Sıralı)')
plt.ylabel(f'{min_pts_k}. En Yakın Komşuya Olan Mesafe')
plt.grid(True)
plt.show()

# 9.2 Grid Search ile DBSCAN Optimizasyonu
# FA skorları küçük ölçekli (~1) olduğu için eps aralığını daralttık ve sıklaştırdık
eps_degerleri = np.arange(0.2, 3.0, 0.1)
min_samples_degerleri = range(3, 8)

dbscan_sonuclar = []
en_iyi_sil_skor = -1
en_iyi_dbscan_param = {}
en_iyi_dbscan_etiketler = None

for eps_val in eps_degerleri:
    for ms_val in min_samples_degerleri:
        db_model = DBSCAN(eps=eps_val, min_samples=ms_val)
        etiketler = db_model.fit_predict(X_model)
        
        # Gürültü olmayan en az 2 küme varsa metrikleri hesapla
        maske = etiketler != -1
        gurultu_orani = list(etiketler).count(-1) / len(etiketler)
        if len(set(etiketler[maske])) > 1:
            # sil/db/ch yerine farklı isimler: 1. bölümdeki listelerin üstüne yazmasın
            sil_d = silhouette_score(X_model[maske], etiketler[maske])
            db_d = davies_bouldin_score(X_model[maske], etiketler[maske])
            ch_d = calinski_harabasz_score(X_model[maske], etiketler[maske])

            dbscan_sonuclar.append({
                'eps': eps_val, 'min_samples': ms_val,
                'Küme Sayısı': len(set(etiketler[maske])),
                'Gürültü Oranı': f"%{gurultu_orani*100:.1f}",
                'Silhouette': sil_d, 'Davies-Bouldin': db_d, 'Calinski-Harabasz': ch_d,
                'ARI': adjusted_rand_score(gercek_siniflar, etiketler)
            })

            if sil_d > en_iyi_sil_skor:
                en_iyi_sil_skor = sil_d
                en_iyi_dbscan_param = {'eps': eps_val, 'min_samples': ms_val}
                en_iyi_dbscan_etiketler = etiketler

df_dbscan = pd.DataFrame(dbscan_sonuclar)

print("\n--- DBSCAN Hiperparametre Optimizasyonu Sonuçları (En İyi 5) ---")
if not df_dbscan.empty:
    print(df_dbscan.sort_values('Silhouette', ascending=False).head(5).round(3).to_string(index=False))
    print(f"\nSeçilen En İyi DBSCAN Parametreleri: eps={en_iyi_dbscan_param['eps']:.2f}, min_samples={en_iyi_dbscan_param['min_samples']}")
    print(f"DBSCAN ARI: {adjusted_rand_score(gercek_siniflar, en_iyi_dbscan_etiketler):.4f}  "
          f"(K-Means ARI: {adjusted_rand_score(gercek_siniflar, veriler['Cluster']):.4f})")

    veriler['DBSCAN_Cluster'] = en_iyi_dbscan_etiketler
    
    plt.figure(figsize=(10, 6))
    scatter_db = plt.scatter(veriler['PCA1'], veriler['PCA2'], 
                             c=veriler['DBSCAN_Cluster'], cmap='Set1', 
                             edgecolors='k', s=80, alpha=0.8)
    plt.title(f"DBSCAN Kümeleri (PCA 2D Uzayında) | Gürültü = -1")
    plt.colorbar(scatter_db, label='Küme Numarası (-1 = Gürültü)')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.show()

sure_raporu['DBSCAN İşlemleri'] = time.perf_counter() - t_dbscan


# =============================================================================
# 10. İŞLEM SÜRELERİ RAPORU
# =============================================================================
toplam_sure = time.perf_counter() - toplam_sure_baslangic

print("\n" + "="*50)
print("             İŞLEM SÜRELERİ RAPORU")
print("="*50)
for islem_adi, sure in sure_raporu.items():
    print(f"{islem_adi:<35}: {sure:.4f} saniye")
print("-"*50)
print(f"{'TOPLAM ÇALIŞMA SÜRESİ':<35}: {toplam_sure:.4f} saniye")
print("="*50)
    

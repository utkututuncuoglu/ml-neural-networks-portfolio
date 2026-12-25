# -*- coding: utf-8 -*-
"""
Created on Mon Oct  5 21:15:23 2026

@author: utkut
"""
import os
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

import time

# Toplam süre ve CPU ölçümü için en başta başlat
t_genel_start = time.perf_counter()
t_genel_cpu_start = time.process_time()

# Adım sürelerini saklayacağımız yapı
sure_raporu = {}

veriler = pd.read_csv('Mall_Customers (1).csv')
X = veriler[['Annual Income (k$)', 'Spending Score (1-100)']]

from sklearn.preprocessing import StandardScaler

OLCEKLE = True

if OLCEKLE:
    scaler = StandardScaler()
    X_model = scaler.fit_transform(X)
else:
    X_model = X.values
    
#HİPERPARAMETRE OPTİMİZASYONU

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

wcss, sil, db, ch = [], [], [], []
k_range = range(2, 11)

t0 = time.perf_counter()

for k in k_range:
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    
for k in k_range:
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    etiket = kmeans.fit_predict(X_model)
    wcss.append(kmeans.inertia_)
    sil.append(silhouette_score(X_model, etiket))
    db.append(davies_bouldin_score(X_model, etiket))
    ch.append(calinski_harabasz_score(X_model, etiket))

sonuc = pd.DataFrame({'k': k_range, 'WCSS': wcss, 'Silhouette': sil,
                      'Davies-Bouldin': db, 'Calinski-Harabasz': ch})
print(sonuc.round(3))

sure_raporu['1. K-Means Grid (k=2..10)'] = time.perf_counter() - t0

fig, ax1 = plt.subplots(figsize=(8, 4))

ax1.plot(k_range, wcss, 'bo-')
ax1.set_xlabel('Küme Sayısı (k)')
ax1.set_ylabel('WCSS', color='b')

ax2 = ax1.twinx()
ax2.plot(k_range, sil, 'ro--')
ax2.set_ylabel('Silhouette Skoru', color='r')

plt.title('Optimum Küme Sayısı Tespiti')
plt.show()


# =============================================================================
# FARKLI UZAKLIK METRİKLERİ İLE WCSS VE KÜMELEME ANALİZİ
# =============================================================================


from scipy.spatial.distance import cdist



def custom_kmeans_metrics(X_data, k, metric='euclidean', max_iters=100, p_minkowski=3, random_state=42):
    
    
    """
    Farklı uzaklık türleriyle K-Means / K-Medians kümelemesi ve WCSS hesabı yapar.
    - euclidean: Standart L2 (Merkez = Ortalama)
    - cityblock: Manhattan L1 (Merkez = Medyan -> K-Medians)
    - cosine: Kosinüs Mesafesi
    - minkowski: Lp normu (p parametresi ile)
    """
    np.random.seed(random_state)
    # Başlangıç merkezlerini rastgele seç
    idx = np.random.choice(len(X_data), k, replace=False)
    centroids = X_data[idx].copy()
    
    for _ in range(max_iters):
        # 1. Noktaların merkezlere olan mesafesini seçilen metriğe göre hesapla
        if metric == 'minkowski':
            distances = cdist(X_data, centroids, metric='minkowski', p=p_minkowski)
        else:
            distances = cdist(X_data, centroids, metric=metric)
            
        # 2. En yakın merkeze ata
        labels = np.argmin(distances, axis=1)
        
        # 3. Merkezleri güncelle
        new_centroids = np.zeros_like(centroids)
        for c_idx in range(k):
            points = X_data[labels == c_idx]
            if len(points) > 0:
                if metric == 'cityblock':
                    # L1 normu optimizasyonunda matematiksel merkez medyandır
                    new_centroids[c_idx] = np.median(points, axis=0)
                else:
                    new_centroids[c_idx] = np.mean(points, axis=0)
            else:
                new_centroids[c_idx] = centroids[c_idx]
                
        if np.allclose(centroids, new_centroids, atol=1e-4):
            break
        centroids = new_centroids

    # 4. Küme İçi Kareler Toplamı (WCSS) Hesabı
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

# Test edilecek metrikler
metrikler = {
    'Öklid (L2)': 'euclidean',
    'Manhattan (L1)': 'cityblock',
    'Kosinüs': 'cosine',
    'Minkowski (p=3)': 'minkowski'
}

k_test_range = range(2, 11)
wcss_sonuclari = {m_ad: [] for m_ad in metrikler.keys()}
sil_sonuclari = {m_ad: [] for m_ad in metrikler.keys()}

t0 = time.perf_counter()

        
print("\n--- FARKLI UZAKLIK METRİKLERİ İLE WCSS VE MODEL ARAMASI ---")
for m_ad, m_kod in metrikler.items():
    for k_val in k_test_range:
        etiketler, _, wcss_hesaplanan = custom_kmeans_metrics(X_model, k=k_val, metric=m_kod)
        wcss_sonuclari[m_ad].append(wcss_hesaplanan)
        # Silhouette skoru da aynı uzaklık metriğiyle hesaplanabilir
        sil_metric = 'cityblock' if m_kod == 'cityblock' else ('cosine' if m_kod == 'cosine' else 'euclidean')
        sil_sonuclari[m_ad].append(silhouette_score(X_model, etiketler, metric=sil_metric))

sure_raporu['2. Custom Uzaklık Metrikleri Döngüsü'] = time.perf_counter() - t0

# Karşılaştırmalı Grafikler: WCSS (Elbow) ve Silhouette
fig, axes = plt.subplots(1, 2, figsize=(16, 5))

# 1. WCSS Karşılaştırması
for m_ad in metrikler.keys():
    axes[0].plot(k_test_range, wcss_sonuclari[m_ad], marker='o', label=m_ad)
axes[0].set_title('Farklı Uzaklık Türlerine Göre WCSS (Elbow Eğrileri)')
axes[0].set_xlabel('Küme Sayısı (k)')
axes[0].set_ylabel('WCSS (Küme İçi Mesafe Kareleri Toplamı)')
axes[0].legend()
axes[0].grid(True)

# 2. Silhouette Skoru Karşılaştırması
for m_ad in metrikler.keys():
    axes[1].plot(k_test_range, sil_sonuclari[m_ad], marker='s', linestyle='--', label=m_ad)
axes[1].set_title('Farklı Uzaklık Türlerine Göre Silhouette Skorları')
axes[1].set_xlabel('Küme Sayısı (k)')
axes[1].set_ylabel('Silhouette Skoru')
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.show()

# Seçilen k=5 için farklı metriklerin WCSS tablosu
k5_karsilastirma = pd.DataFrame({
    'Uzaklık Türü': list(metrikler.keys()),
    'WCSS (k=5)': [wcss_sonuclari[m][3] for m in metrikler.keys()], # index 3 -> k=5
    'Silhouette (k=5)': [sil_sonuclari[m][3] for m in metrikler.keys()]
})
print("\nk=5 İçin Metrik Karşılaştırma Tablosu:")
print(k5_karsilastirma.round(3))
# =============================================================================

kmeans = KMeans(n_clusters=5, init='k-means++', random_state=42, n_init=10)
veriler['Cluster'] = kmeans.fit_predict(X_model)

print(f"Silhouette: {silhouette_score(X_model, veriler['Cluster']):.4f}")
print(f"Davies-Bouldin: {davies_bouldin_score(X_model, veriler['Cluster']):.4f}")
print(f"Calinski-Harabasz: {calinski_harabasz_score(X_model, veriler['Cluster']):.1f}")

import seaborn as sns

merkezler = kmeans.cluster_centers_
if OLCEKLE:
    merkezler = scaler.inverse_transform(merkezler)

plt.figure(figsize=(8, 6))
sns.scatterplot(data=veriler, x='Annual Income (k$)', y='Spending Score (1-100)',
                hue='Cluster', palette='tab10', s=70)
plt.scatter(merkezler[:, 0], merkezler[:, 1], c='black', marker='X', s=200, label='Merkez')
plt.title('Müşteri Segmentleri (K-Means, k=5)')
plt.legend()
plt.show()

profil = veriler.groupby('Cluster')[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']].mean().round(1)
profil['Kişi Sayısı'] = veriler['Cluster'].value_counts().sort_index()
print(profil)

# Cinsiyet dağılımı kümelemeye girmedi, sadece profil bilgisi olarak bakıyoruz
print(pd.crosstab(veriler['Cluster'], veriler['Genre'], normalize='index').round(2))

isimler = {
    0: 'Ortalama Müşteri',
    1: 'Yüksek Gelir - Yüksek Harcama',
    2: 'Düşük Gelir - Yüksek Harcama',
    3: 'Yüksek Gelir - Düşük Harcama',
    4: 'Düşük Gelir - Düşük Harcama',
}
veriler['Segment'] = veriler['Cluster'].map(isimler)
print(veriler['Segment'].value_counts())

# =============================================================================
# AGGLOMERATIVE (HİYERARŞİK) KÜMELEME - 2D
# =============================================================================
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.metrics import adjusted_rand_score

# 1. Dendrogram: kaç küme seçileceğine görsel olarak karar vermek için
plt.figure(figsize=(12, 5))
Z = linkage(X_model, method='ward')
dendrogram(Z, truncate_mode='lastp', p=30)
plt.title('Dendrogram (Ward)')
plt.xlabel('Örnekler')
plt.ylabel('Uzaklık')
plt.show()

# 2. Farklı linkage türleri ve k değerleri için skorlar


baglantilar = ['ward', 'complete', 'average', 'single']

t0 = time.perf_counter()

for link in baglantilar:
    for k in k_range:
        agg = AgglomerativeClustering(n_clusters=k, linkage=link)
        
agg_sonuc = []
for link in baglantilar:
    for k in k_range:
        agg = AgglomerativeClustering(n_clusters=k, linkage=link)  # ward sadece öklid ile çalışır
        etiket = agg.fit_predict(X_model)
        agg_sonuc.append({'Linkage': link, 'k': k,
                          'Silhouette': silhouette_score(X_model, etiket),
                          'Davies-Bouldin': davies_bouldin_score(X_model, etiket),
                          'Calinski-Harabasz': calinski_harabasz_score(X_model, etiket)})
        
sure_raporu['3. Hiyerarşik Kümeleme (4 Linkage x 9 k)'] = time.perf_counter() - t0

agg_sonuc = pd.DataFrame(agg_sonuc)
print(agg_sonuc.round(3))

plt.figure(figsize=(8, 4))
for link in baglantilar:
    alt = agg_sonuc[agg_sonuc['Linkage'] == link]
    plt.plot(alt['k'], alt['Silhouette'], marker='o', label=link)
plt.xlabel('Küme Sayısı (k)')
plt.ylabel('Silhouette Skoru')
plt.title('Agglomerative: Linkage Türüne Göre Silhouette')
plt.legend()
plt.grid(True)
plt.show()

# 3. Final model
agg = AgglomerativeClustering(n_clusters=5, linkage='ward')
veriler['Cluster_Agg'] = agg.fit_predict(X_model)

print(f"Silhouette: {silhouette_score(X_model, veriler['Cluster_Agg']):.4f}")
print(f"Davies-Bouldin: {davies_bouldin_score(X_model, veriler['Cluster_Agg']):.4f}")
print(f"Calinski-Harabasz: {calinski_harabasz_score(X_model, veriler['Cluster_Agg']):.1f}")

# 4. Grafik (Agglomerative'de cluster_centers_ yok, merkezleri ortalamayla buluyoruz)
merkezler_agg = veriler.groupby('Cluster_Agg')[['Annual Income (k$)', 'Spending Score (1-100)']].mean().values

plt.figure(figsize=(8, 6))
sns.scatterplot(data=veriler, x='Annual Income (k$)', y='Spending Score (1-100)',
                hue='Cluster_Agg', palette='tab10', s=70)
plt.scatter(merkezler_agg[:, 0], merkezler_agg[:, 1], c='black', marker='X', s=200, label='Merkez')
plt.title('Müşteri Segmentleri (Agglomerative, k=5)')
plt.legend()
plt.show()

# 5. K-Means ile karşılaştırma
print(f"Adjusted Rand Index (K-Means vs Agg): {adjusted_rand_score(veriler['Cluster'], veriler['Cluster_Agg']):.4f}")
print(pd.crosstab(veriler['Segment'], veriler['Cluster_Agg']))

# =============================================================================
# PCA (BOYUT İNDİRGEME) + KÜMELEME
# =============================================================================
from sklearn.decomposition import PCA

# 1. Daha fazla özellik al (2 özelliğe PCA uygulamak anlamsız: 2 -> 2 sadece döndürme olur)
ozellikler = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
X3 = veriler[ozellikler]
scaler3 = StandardScaler()
X3_olcekli = scaler3.fit_transform(X3)   # PCA ölçeğe duyarlıdır, ölçekleme şart

# 2. Açıklanan varyans: kaç bileşen tutulmalı?
pca_tam = PCA().fit(X3_olcekli)
aciklanan = pca_tam.explained_variance_ratio_
kumulatif = np.cumsum(aciklanan)
bilesen_adlari = [f'PC{i+1}' for i in range(len(aciklanan))]

print(pd.DataFrame({'Bileşen': bilesen_adlari,
                    'Açıklanan Varyans': aciklanan,
                    'Kümülatif': kumulatif}).round(3))

plt.figure(figsize=(7, 4))
plt.bar(bilesen_adlari, aciklanan, alpha=0.6, label='Bileşen başına')
plt.plot(bilesen_adlari, kumulatif, 'ro-', label='Kümülatif')
plt.axhline(0.80, color='gray', linestyle='--', label='%80 eşiği')
plt.ylabel('Açıklanan Varyans Oranı')
plt.title('PCA - Açıklanan Varyans (Scree Plot)')
plt.legend()
plt.grid(True)
plt.show()

# 3. Yükler (loadings): her bileşen hangi özellikten besleniyor?
yukler = pd.DataFrame(pca_tam.components_.T, index=ozellikler, columns=bilesen_adlari)
print("\nPCA Yükleri:")
print(yukler.round(3))

# 4. HİPERPARAMETRE OPTİMİZASYONU: n_components x k (grid arama)
#    n_components=3 -> indirgeme yok (temel çizgi / baseline)
pca_sonuc = []

t0 = time.perf_counter()

for n_comp in [1, 2, 3]:
    pca = PCA(n_components=n_comp)
    X_pca = pca.fit_transform(X3_olcekli)
    yeniden = pca.inverse_transform(X_pca)
    rec_hata = np.mean((X3_olcekli - yeniden) ** 2)   # yeniden yapılandırma hatası
    for k in k_range:
        km = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
        etiket = km.fit_predict(X_pca)
        pca_sonuc.append({
            'n_components': n_comp, 'k': k,
            'Açıklanan Varyans': pca.explained_variance_ratio_.sum(),
            'Rekonstrüksiyon Hatası': rec_hata,
            'WCSS': km.inertia_,
            'Silhouette (PCA uzayı)': silhouette_score(X_pca, etiket),
            # Farklı boyutları adil karşılaştırmak için orijinal 3B uzayda da ölç
            'Silhouette (orijinal uzay)': silhouette_score(X3_olcekli, etiket),
            'Davies-Bouldin': davies_bouldin_score(X_pca, etiket),
            'Calinski-Harabasz': calinski_harabasz_score(X_pca, etiket)})
pca_sonuc = pd.DataFrame(pca_sonuc)
print("\n--- PCA + K-MEANS GRID ARAMA SONUÇLARI ---")
print(pca_sonuc.round(3))

sure_raporu['4. PCA + K-Means Grid (3 Comp x 9 k)'] = time.perf_counter() - t0

# Isı haritası: hangi (n_components, k) kombinasyonu en iyi?
pivot = pca_sonuc.pivot(index='n_components', columns='k', values='Silhouette (orijinal uzay)')
plt.figure(figsize=(10, 3))
sns.heatmap(pivot, annot=True, fmt='.3f', cmap='viridis')
plt.title('Silhouette (orijinal uzay) - n_components x k')
plt.show()

# Bileşen sayısına göre elbow ve silhouette eğrileri
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
for n_comp in [1, 2, 3]:
    alt = pca_sonuc[pca_sonuc['n_components'] == n_comp]
    axes[0].plot(alt['k'], alt['WCSS'], marker='o', label=f'{n_comp} bileşen')
    axes[1].plot(alt['k'], alt['Silhouette (orijinal uzay)'], marker='s', linestyle='--', label=f'{n_comp} bileşen')
axes[0].set_title('PCA Sonrası WCSS (Elbow)')
axes[1].set_title('PCA Sonrası Silhouette (orijinal uzay)')
for ax in axes:
    ax.set_xlabel('Küme Sayısı (k)')
    ax.legend()
    ax.grid(True)
plt.tight_layout()
plt.show()

en_iyi = pca_sonuc.loc[pca_sonuc['Silhouette (orijinal uzay)'].idxmax()]
print(f"\nEn iyi kombinasyon: n_components={int(en_iyi['n_components'])}, k={int(en_iyi['k'])}")

# 5. Alternatif: Pipeline + GridSearchCV ile çapraz doğrulamalı arama
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, KFold

def silhouette_scorer(estimator, X, y=None):
    X_donusmus = estimator[:-1].transform(X)   # scaler + pca adımları
    etiket = estimator.predict(X)
    if len(np.unique(etiket)) < 2:
        return -1
    return silhouette_score(X_donusmus, etiket)

pipe = Pipeline([('scaler', StandardScaler()),
                 ('pca', PCA()),
                 ('kmeans', KMeans(init='k-means++', random_state=42, n_init=10))])
param_grid = {'pca__n_components': [1, 2, 3],
              'kmeans__n_clusters': list(k_range)}
grid = GridSearchCV(pipe, param_grid, scoring=silhouette_scorer,
                    cv=KFold(n_splits=5, shuffle=True, random_state=42))

t0 = time.perf_counter()
grid.fit(X3)
print(f"GridSearchCV en iyi parametreler: {grid.best_params_}")
print(f"GridSearchCV en iyi CV silhouette: {grid.best_score_:.4f}")
sure_raporu['5. Pipeline GridSearchCV (5-Fold CV)'] = time.perf_counter() - t0

# 6. Final model (grid aramasından gelen en iyi parametrelerle)
n_best, k_best = int(en_iyi['n_components']), int(en_iyi['k'])
pca_final = PCA(n_components=n_best)
X_pca_final = pca_final.fit_transform(X3_olcekli)
km_pca = KMeans(n_clusters=k_best, init='k-means++', random_state=42, n_init=10)
veriler['Cluster_PCA'] = km_pca.fit_predict(X_pca_final)

print(f"\nPCA Model (n_components={n_best}, k={k_best})")
print(f"Silhouette: {silhouette_score(X_pca_final, veriler['Cluster_PCA']):.4f}")
print(f"Davies-Bouldin: {davies_bouldin_score(X_pca_final, veriler['Cluster_PCA']):.4f}")
print(f"Calinski-Harabasz: {calinski_harabasz_score(X_pca_final, veriler['Cluster_PCA']):.1f}")

# 7. Görselleştirme: her zaman PC1-PC2 düzleminde çiz
X_gorsel = PCA(n_components=2).fit_transform(X3_olcekli)
plt.figure(figsize=(8, 6))
sns.scatterplot(x=X_gorsel[:, 0], y=X_gorsel[:, 1], hue=veriler['Cluster_PCA'],
                palette='tab10', s=70)
plt.xlabel(f'PC1 (%{aciklanan[0]*100:.1f})')
plt.ylabel(f'PC2 (%{aciklanan[1]*100:.1f})')
plt.title(f'PCA Uzayında Müşteri Segmentleri (k={k_best})')
plt.show()

# 8. Profil ve 2B K-Means ile karşılaştırma
profil_pca = veriler.groupby('Cluster_PCA')[ozellikler].mean().round(1)
profil_pca['Kişi Sayısı'] = veriler['Cluster_PCA'].value_counts().sort_index()
print(profil_pca)

print(f"Adjusted Rand Index (2B K-Means vs PCA K-Means): "
      f"{adjusted_rand_score(veriler['Cluster'], veriler['Cluster_PCA']):.4f}")
print(pd.crosstab(veriler['Segment'], veriler['Cluster_PCA']))

# =============================================================================
# HESAPLAMA SÜRELERİ RAPORU
# =============================================================================
toplam_duvar_suresi = time.perf_counter() - t_genel_start
toplam_cpu_suresi = time.process_time() - t_genel_cpu_start

df_sure = pd.DataFrame(list(sure_raporu.items()), columns=['İşlem / Aşama', 'Süre (sn)'])
df_sure['Pay (%)'] = (df_sure['Süre (sn)'] / toplam_duvar_suresi) * 100

print("\n" + "="*60)
print("             HESAPLAMA SÜRELERİ PERFORMANS TABLOSU")
print("="*60)
print(df_sure.round(3).to_string(index=False))
print("-" * 60)
print(f"Grafik ve I/O Dahil Toplam Duvar Saati (Wall-Clock) : {toplam_duvar_suresi:.3f} sn")
print(f"Toplam Saf İşlemci (CPU) Süresi                     : {toplam_cpu_suresi:.3f} sn")
print("="*60)

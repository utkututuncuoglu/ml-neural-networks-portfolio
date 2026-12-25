# -*- coding: utf-8 -*-
"""
Created on Fri Sep 25 20:40:24 2026

@author: utkut
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

veriler = pd.read_csv("CAR DETAILS FROM CAR DEKHO.csv")
veriler = veriler.drop_duplicates().reset_index(drop=True)


#VERİ ÖN İŞLEME
# 'name' sütunundan ilk kelimeyi (markayı) çekiyoruz
veriler["brand_model"] = veriler["name"].apply(lambda x: " ".join(str(x).split()[:2]))
veriler.drop("name", axis=1, inplace=True)

model_sayilari = veriler["brand_model"].value_counts()
nadir_modeller = model_sayilari[model_sayilari < 10].index
veriler["brand_model"] = veriler["brand_model"].apply(lambda x: "Other" if x in nadir_modeller else x)

# 'year' sütununu araç yaşına dönüştürüp orijinal yılı çıkarıyoruz
veriler["vehicle_age"] = 2024 - veriler["year"]
veriler.drop("year", axis=1, inplace=True)

# Ordinal mapping: Araç el değiştirdikçe yıpranma payını aktarmak için
owner_mapping = {
    "Test Drive Car": 0,
    "First Owner": 1,
    "Second Owner": 2,
    "Third Owner": 3,
    "Fourth & Above Owner": 4,
}
veriler["owner"] = veriler["owner"].map(owner_mapping)
veriler["owner"] = veriler["owner"].fillna(1).astype(int)

nominal_cols = ["fuel", "seller_type", "transmission", "brand_model"]
veriler = pd.get_dummies(veriler, columns=nominal_cols, drop_first=True)


# Bağımsız (X) ve Bağımlı (y) Değişkenleri Ayırma
X = veriler.drop("selling_price", axis=1)
y = veriler["selling_price"]

#VERİYİ %80 E %20 TEST VE TRAİN İÇİN AYIRMA
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split( X, y, test_size=0.20, random_state=42)


#Ölçeklendirme (Feature Scaling)
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
num_cols = ["km_driven", "vehicle_age"]

X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test[num_cols] = scaler.transform(X_test[num_cols])

# BASİT LİNEER REGRESYON 
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

X_train_simple = X_train[["vehicle_age"]]
X_test_simple = X_test[["vehicle_age"]]

basit_lr = LinearRegression()
basit_lr.fit(X_train_simple, y_train)

y_pred_simple = basit_lr.predict(X_test_simple)
r2 = r2_score(y_test, y_pred_simple)
mae = mean_absolute_error(y_test, y_pred_simple)
rmse = np.sqrt(mean_squared_error(y_test, y_pred_simple))

print("--- Basit Doğrusal Regresyon Sonuçları ---")
print(f"R² Skoru : {r2:.4f}")
print(f"MAE      : {mae:,.2f}")
print(f"RMSE     : {rmse:,.2f}")
print(f"Eğim (Slope / Beta 1) : {basit_lr.coef_[0]:,.2f}")
print(f"Kesişim (Intercept)   : {basit_lr.intercept_:,.2f}")

# 1. Ölçeklendirilmiş sütunları orijinal değerlerine geri çevirme (Inverse Transform)
# scaler fit edilirken ['km_driven', 'vehicle_age'] sırasıyla eğitilmişti
num_cols = ["km_driven", "vehicle_age"]
orijinal_sayisal_degerler = scaler.inverse_transform(X_test[num_cols])

# DataFrame formatında geri alalım
orijinal_df = pd.DataFrame(
    orijinal_sayisal_degerler, columns=num_cols, index=X_test.index
)
gercek_arac_yasi = orijinal_df["vehicle_age"]

# 2. Görselleştirme
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Grafik 1: Orijinal Değerlerle Regresyon Doğrusu
axes[0].scatter(
    gercek_arac_yasi,
    y_test,
    color="royalblue",
    alpha=0.4,
    label="Gerçek Değerler",
)
# Çizginin düzgün görünmesi için x değerlerini sıralı bir şekilde çizdiriyoruz
sirali_indeksler = np.argsort(gercek_arac_yasi)
axes[0].plot(
    gercek_arac_yasi.iloc[sirali_indeksler],
    y_pred_simple[sirali_indeksler],
    color="crimson",
    linewidth=2.5,
    label="Regresyon Doğrusu",
)

axes[0].set_title("Orijinal Araç Yaşı vs Satış Fiyatı (Test Seti)")
axes[0].set_xlabel("Araç Yaşı (Yıl)")
axes[0].set_ylabel("Satış Fiyatı")
axes[0].legend()
axes[0].grid(True, linestyle="--", alpha=0.5)

# Grafik 2: Gerçek vs Tahmin Edilen Fiyat
axes[1].scatter(y_test, y_pred_simple, color="forestgreen", alpha=0.4)
axes[1].plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    "r--",
    lw=2,
    label="Mükemmel Uyum (y = x)",
)
axes[1].set_title("Gerçek Fiyat vs Tahmin Edilen Fiyat")
axes[1].set_xlabel("Gerçek Fiyat")
axes[1].set_ylabel("Tahmin Edilen Fiyat")
axes[1].legend()
axes[1].grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()

# ÇOKLU REGRESYON 

coklu_lr = LinearRegression()
coklu_lr.fit(X_train, y_train)
y_pred_multi = coklu_lr.predict(X_test)
r2_multi = r2_score(y_test, y_pred_multi)
mae_multi = mean_absolute_error(y_test, y_pred_multi)
rmse_multi = np.sqrt(mean_squared_error(y_test, y_pred_multi))

print("--- Çoklu Doğrusal Regresyon Sonuçları ---")
print(f"R² Skoru : {r2_multi:.4f}")
print(f"MAE      : {mae_multi:,.2f}")
print(f"RMSE     : {rmse_multi:,.2f}")

print("\n--- Model Kıyaslaması ---")
print(f"Basit Regresyon R² : {r2:.4f}  -->  Çoklu Regresyon R² : {r2_multi:.4f}")
print(f"Basit Regresyon MAE: {mae:,.0f}  -->  Çoklu Regresyon MAE: {mae_multi:,.0f}")

residuals = y_test - y_pred_multi

fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Grafik 1: Gerçek vs Tahmin Edilen Değerler
axes[0].scatter(y_test, y_pred_multi, color="darkorange", alpha=0.5, edgecolor="k")
axes[0].plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    "r--",
    lw=2.5,
    label="İdeal Uyum (y = x)",
)
axes[0].set_title("Gerçek Fiyat vs Tahmin Edilen Fiyat")
axes[0].set_xlabel("Gerçek Satış Fiyatı")
axes[0].set_ylabel("Tahmin Edilen Satış Fiyatı")
axes[0].legend()
axes[0].grid(True, linestyle="--", alpha=0.5)

# Grafik 2: Hata (Residual) Dağılım Grafiği
axes[1].scatter(y_pred_multi, residuals, color="purple", alpha=0.5, edgecolor="k")
axes[1].axhline(0, color="red", linestyle="--", lw=2)
axes[1].set_title("Tahmin Değeri vs Hata (Residuals)")
axes[1].set_xlabel("Tahmin Edilen Fiyat")
axes[1].set_ylabel("Hata (Gerçek - Tahmin)")
axes[1].grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()


#POLY REG
from sklearn.preprocessing import PolynomialFeatures
num_cols = ["km_driven", "vehicle_age"]
poly = PolynomialFeatures(degree=2, include_bias=False)
poly_train_num = poly.fit_transform(X_train[num_cols])
poly_test_num = poly.transform(X_test[num_cols])
poly_feature_names = poly.get_feature_names_out(num_cols)
X_train_poly_num = pd.DataFrame(poly_train_num, columns=poly_feature_names, index=X_train.index)
X_test_poly_num = pd.DataFrame(poly_test_num, columns=poly_feature_names, index=X_test.index)
kalan_sutunlar = [col for col in X_train.columns if col not in num_cols]
X_train_final = pd.concat([X_train_poly_num, X_train[kalan_sutunlar]], axis=1)
X_test_final = pd.concat([X_test_poly_num, X_test[kalan_sutunlar]], axis=1)
poly_reg_model = LinearRegression()
poly_reg_model.fit(X_train_final, y_train)
y_pred_poly = poly_reg_model.predict(X_test_final)

r2_poly = r2_score(y_test, y_pred_poly)
mae_poly = mean_absolute_error(y_test, y_pred_poly)
rmse_poly = np.sqrt(mean_squared_error(y_test, y_pred_poly))

print("--- Çok Değişkenli Polinomsal Regresyon Sonuçları ---")
print(f"Toplam Özellik Sayısı : {X_train_final.shape[1]}")
print(f"R² Skoru              : {r2_poly:.4f}")
print(f"MAE                   : {mae_poly:,.2f}")
print(f"RMSE                  : {rmse_poly:,.2f}")

artiklar = y_test - y_pred_poly

fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Grafik 1: Gerçek vs Tahmin
axes[0].scatter(y_test, y_pred_poly, color="mediumpurple", alpha=0.5, edgecolor="k")
axes[0].plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    "r--",
    lw=2.5,
    label="İdeal Çizgi (y = x)",
)
axes[0].set_title("Polinomsal Model: Gerçek vs Tahmin")
axes[0].set_xlabel("Gerçek Fiyat")
axes[0].set_ylabel("Tahmin Edilen Fiyat")
axes[0].legend()
axes[0].grid(True, linestyle="--", alpha=0.5)

# Grafik 2: Hata (Residual) Dağılımı
axes[1].scatter(y_pred_poly, artiklar, color="crimson", alpha=0.5, edgecolor="k")
axes[1].axhline(0, color="black", linestyle="--", lw=2)
axes[1].set_title("Tahmin Değerleri vs Hatalar (Residuals)")
axes[1].set_xlabel("Tahmin Edilen Fiyat")
axes[1].set_ylabel("Hata (Gerçek - Tahmin)")
axes[1].grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()

#POLY REG HİPERPARAMETRE OPTİMİZASYONU
from sklearn.linear_model import Lasso, Ridge
from sklearn.model_selection import GridSearchCV

# Denenecek ceza katsayıları (alpha)
param_grid = {"alpha": [0.001, 0.01, 0.1, 1.0, 10.0, 50.0, 100.0, 500.0, 1000.0]}

# 1. RIDGE MODELİ
ridge_grid = GridSearchCV(
    Ridge(), param_grid, cv=5, scoring="r2", n_jobs=-1
)
ridge_grid.fit(X_train_final, y_train)
en_iyi_ridge = ridge_grid.best_estimator_

y_pred_ridge = en_iyi_ridge.predict(X_test_final)
r2_ridge = r2_score(y_test, y_pred_ridge)
mae_ridge = mean_absolute_error(y_test, y_pred_ridge)
rmse_ridge = np.sqrt(mean_squared_error(y_test, y_pred_ridge))

# 2. LASSO MODELİ (max_iter değerini yakınsama için artırıyoruz)
lasso_grid = GridSearchCV(
    Lasso(max_iter=10000, random_state=42), param_grid, cv=5, scoring="r2", n_jobs=-1
)
lasso_grid.fit(X_train_final, y_train)
en_iyi_lasso = lasso_grid.best_estimator_

y_pred_lasso = en_iyi_lasso.predict(X_test_final)
r2_lasso = r2_score(y_test, y_pred_lasso)
mae_lasso = mean_absolute_error(y_test, y_pred_lasso)
rmse_lasso = np.sqrt(mean_squared_error(y_test, y_pred_lasso))

# Sonuçları Yazdırma
print("--- RIDGE REGRESYON ---")
print(f"En İyi Alpha : {ridge_grid.best_params_['alpha']}")
print(f"Test R²      : {r2_ridge:.4f}")
print(f"Test MAE     : {mae_ridge:,.2f}")

print("\n--- LASSO REGRESYON ---")
print(f"En İyi Alpha : {lasso_grid.best_params_['alpha']}")
print(f"Test R²      : {r2_lasso:.4f}")
print(f"Test MAE     : {mae_lasso:,.2f}")

# Lasso'nun sıfırladığı değişken sayısı
sifirlananlar = np.sum(en_iyi_lasso.coef_ == 0)
print(f"Lasso'nun elediği (katsayısı 0 olan) özellik sayısı: {sifirlananlar} / {X_train_final.shape[1]}")

fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Ridge Grafiği
axes[0].scatter(y_test, y_pred_ridge, color="teal", alpha=0.5, edgecolor="k")
axes[0].plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    "r--",
    lw=2,
    label="İdeal (y = x)",
)
axes[0].set_title(f"Ridge Regresyon (R²: {r2_ridge:.4f})")
axes[0].set_xlabel("Gerçek Fiyat")
axes[0].set_ylabel("Tahmin Edilen Fiyat")
axes[0].legend()
axes[0].grid(True, linestyle="--", alpha=0.5)

# Lasso Grafiği
axes[1].scatter(y_test, y_pred_lasso, color="coral", alpha=0.5, edgecolor="k")
axes[1].plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    "r--",
    lw=2,
    label="İdeal (y = x)",
)
axes[1].set_title(f"Lasso Regresyon (R²: {r2_lasso:.4f})")
axes[1].set_xlabel("Gerçek Fiyat")
axes[1].set_ylabel("Tahmin Edilen Fiyat")
axes[1].legend()
axes[1].grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()

"""
#BACKWARD ELİMİNATİON  (HATA YAPTI GEREKLİ ÇOK FAZLA DEĞİŞKEN SİLDİ)

import statsmodels.api as sm

X_train_opt = sm.add_constant(X_train_final.astype(float))
X_test_opt = sm.add_constant(X_test_final.astype(float))

# 2. Otomatik Geriye Doğru Eleme Fonksiyonu
SL = 0.05  # Anlamlılık düzeyi (Significance Level)


def backward_elimination(X, y, sl):
    cols = list(X.columns)
    while len(cols) > 0:
        # Mevcut sütunlarla OLS modelini eğit
        model = sm.OLS(y, X[cols]).fit()
        # En yüksek p-değerini ve değişkenini bul
        max_p_value = model.pvalues.max()
        if max_p_value > sl:
            feature_with_max_p = model.pvalues.idxmax()
            cols.remove(feature_with_max_p)
            print(
                f"Elenen Değişken: {feature_with_max_p:<25} | p-değeri: {max_p_value:.4f}"
            )
        else:
            break
    return cols, model


print("--- Backward Elimination Başlatılıyor ---\n")
kalan_sutunlar, son_ols_model = backward_elimination(
    X_train_opt, y_train.astype(float), SL
)

print(
    f"\nBaşlangıçtaki Değişken Sayısı : {X_train_opt.shape[1] - 1} (+ sabit terim)"
)
print(
    f"Modelde Kalan Değişken Sayısı : {len(kalan_sutunlar) - 1} (+ sabit terim)"
)

# 1. Test seti üzerinde kalan sütunlarla tahmin
y_pred_be = son_ols_model.predict(X_test_opt[kalan_sutunlar])

# 2. Performans Metrikleri
r2_be = r2_score(y_test, y_pred_be)
mae_be = mean_absolute_error(y_test, y_pred_be)
rmse_be = np.sqrt(mean_squared_error(y_test, y_pred_be))

print("\n--- Backward Elimination Sonrası Performans ---")
print(f"Test R²  : {r2_be:.4f}")
print(f"Test MAE : {mae_be:,.2f}")
print(f"Test RMSE: {rmse_be:,.2f}")

# Detaylı istatistik tablosunu görmek istersen (R-squared, Adj. R-squared, F-statistic, p-values):
print("\n--- Modelin İstatistiksel Özeti (OLS Summary) ---")
print(son_ols_model.summary())
"""

# KNN
from sklearn.neighbors import KNeighborsRegressor
from matplotlib.ticker import FuncFormatter
# 1. Hiperparametre Izgarası
param_grid_knn = {
    'n_neighbors': [3, 5, 7, 9, 11, 15],
    'weights': ['uniform', 'distance'],
    'metric': ['euclidean', 'manhattan']
}

# 2. 5-Katlı Çapraz Doğrulama ile Grid Search
knn = KNeighborsRegressor()
knn_grid = GridSearchCV(estimator=knn, param_grid=param_grid_knn, cv=5, scoring='r2', n_jobs=-1)

# Not: X_train ve X_test verimiz zaten standartlaştırılmış sayısal sütunlara sahip
knn_grid.fit(X_train, y_train)
en_iyi_knn = knn_grid.best_estimator_

# 3. Test Seti Tahmini ve Metrikler
y_pred_knn = en_iyi_knn.predict(X_test)

r2_knn = r2_score(y_test, y_pred_knn)
mae_knn = mean_absolute_error(y_test, y_pred_knn)
rmse_knn = np.sqrt(mean_squared_error(y_test, y_pred_knn))

print("--- KNN REGRESSOR SONUÇLARI ---")
print(f"En İyi Parametreler : {knn_grid.best_params_}")
print(f"Test R² Skoru        : {r2_knn:.4f}")
print(f"Test MAE             : {mae_knn:,.2f}")
print(f"Test RMSE            : {rmse_knn:,.2f}")

plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred_knn, color='teal', alpha=0.5, edgecolor='k')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2.5, label='İdeal Uyum (y = x)')
plt.title(f"KNN: Gerçek Fiyat vs Tahmin Edilen Fiyat (R²: {r2_knn:.4f})")
plt.xlabel("Gerçek Fiyat")
plt.ylabel("Tahmin Edilen Fiyat")

# Milyon formatı
plt.gca().xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x*1e-6:.1f}M'))
plt.gca().yaxis.set_major_formatter(FuncFormatter(lambda y, _: f'{y*1e-6:.1f}M'))

plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()




# SUPPORT VECTOR REGRESSOR
from sklearn.svm import SVR
# 1. Hedef değişkeni (y) 2 boyutlu hale getirip ölçeklendirme
# SVR için y'nin de standartlaştırılması zorunludur!
scaler_y = StandardScaler()

y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).ravel()
y_test_scaled = scaler_y.transform(y_test.values.reshape(-1, 1)).ravel()

# X_train ve X_test'teki tüm sütunları da tek bir ölçekleyiciden geçirelim (mesafe tabanlı olduğu için)
scaler_X_all = StandardScaler()
X_train_svr = scaler_X_all.fit_transform(X_train)
X_test_svr = scaler_X_all.transform(X_test)

# 2. SVR Modelini Tanımlama ve Eğitme (RBF Çekirdeği ile)
# C: Hata cezası, epsilon: Hata tüpünün genişliği
svr_model = SVR(kernel='rbf', C=10.0, epsilon=0.1)
svr_model.fit(X_train_svr, y_train_scaled)

# 3. Test Seti Tahmini
y_pred_scaled = svr_model.predict(X_test_svr)

# 4. DESTANDARDIZASYON: Tahminleri gerçek fiyat birimine geri çeviriyoruz
y_pred_svr = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()

# 5. Metrikler
r2_svr = r2_score(y_test, y_pred_svr)
mae_svr = mean_absolute_error(y_test, y_pred_svr)
rmse_svr = np.sqrt(mean_squared_error(y_test, y_pred_svr))

print("--- Support Vector Regressor (SVR - RBF) Sonuçları ---")
print(f"Test R²  : {r2_svr:.4f}")
print(f"Test MAE : {mae_svr:,.2f}")
print(f"Test RMSE: {rmse_svr:,.2f}")

#SVR İÇİN HİPERPARAMETRE OPTİMİZASYONU

from sklearn.model_selection import GridSearchCV

#SVR İÇİN HİPERPARAMETRE OPTİMİZASYONU
from sklearn.model_selection import GridSearchCV

# Çekirdeklere göre ayrılmış hiperparametre ızgarası
# Not: linear'da büyük C ve poly'de derece 3 + gamma=0.1 aşırı yavaş olduğu için çıkarıldı
param_grid_svr = [
    # 1. RBF Çekirdeği
    {
        "kernel": ["rbf"],
        "C": [1, 10, 50, 100],
        "gamma": ["scale", "auto", 0.01, 0.1],
        "epsilon": [0.05, 0.1, 0.2],
    },
    # 2. Linear (Doğrusal) Çekirdek: küçük C değerleri
    {"kernel": ["linear"], "C": [0.01, 0.1, 1], "epsilon": [0.05, 0.1, 0.2]},
    # 3. Polinomsal Çekirdek
    {
        "kernel": ["poly"],
        "degree": [2, 3],
        "C": [0.1, 1, 10],
        "gamma": ["scale"],
        "coef0": [1.0],
        "epsilon": [0.05, 0.1],
    },
]

grid_svr = GridSearchCV(
    estimator=SVR(max_iter=1_000_000),  # güvenlik sınırı: hiçbir ayar sonsuza kadar sürmesin
    param_grid=param_grid_svr,
    cv=5,
    scoring="r2",
    n_jobs=-1,
    verbose=1,
)
grid_svr.fit(X_train_svr, y_train_scaled)

print("--- EN İYİ SVR YAPILANDIRMASI ---")
print(f"Seçilen En İyi Kernel ve Parametreler: {grid_svr.best_params_}")
print(f"En İyi CV R² Skoru                   : {grid_svr.best_score_:.4f}")

en_iyi_svr = grid_svr.best_estimator_
y_pred_best_scaled = en_iyi_svr.predict(X_test_svr)
y_pred_best_svr = scaler_y.inverse_transform(y_pred_best_scaled.reshape(-1, 1)).ravel()

print(f"Optimize Edilmiş SVR Test R²: {r2_score(y_test, y_pred_best_svr):.4f}")
print(f"Optimize Edilmiş SVR Test MAE: {mean_absolute_error(y_test, y_pred_best_svr):,.2f}")

plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred_best_svr, color='teal', alpha=0.5, edgecolor='k')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2.5, label='İdeal Uyum (y = x)')
plt.title(f"SVR: Gerçek Fiyat vs Tahmin Edilen Fiyat (R²: {r2_score(y_test, y_pred_best_svr):.4f})")
plt.xlabel("Gerçek Fiyat")
plt.ylabel("Tahmin Edilen Fiyat")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)
plt.show()

#DECİSİON TREEEEEEEEEE

from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.model_selection import GridSearchCV

# 1. Hiperparametre Izgarası
# max_depth: Ağacın maksimum derinliği (aşırı öğrenmeyi engeller)
# min_samples_split: Bir düğümün bölünmesi için gereken minimum örnek sayısı
# min_samples_leaf: Bir yaprakta bulunması gereken minimum örnek sayısı
param_grid_dt = {
    "max_depth": [3, 5, 7, 10, 15, None],
    "min_samples_split": [2, 5, 10, 20],
    "min_samples_leaf": [1, 2, 4, 8],
}

# 2. 5-Katlı Çapraz Doğrulama ile Grid Search
dt_grid = GridSearchCV(
    estimator=DecisionTreeRegressor(random_state=42),
    param_grid=param_grid_dt,
    cv=5,
    scoring="r2",
    n_jobs=-1,
)

dt_grid.fit(X_train, y_train)

en_iyi_dt = dt_grid.best_estimator_

# 3. Test Seti Tahmini ve Metrikler
y_pred_dt = en_iyi_dt.predict(X_test)

r2_dt = r2_score(y_test, y_pred_dt)
mae_dt = mean_absolute_error(y_test, y_pred_dt)
rmse_dt = np.sqrt(mean_squared_error(y_test, y_pred_dt))

print("--- KARAR AĞACI (DECISION TREE) SONUÇLARI ---")
print(f"En İyi Parametreler : {dt_grid.best_params_}")
print(f"Test R² Skoru        : {r2_dt:.4f}")
print(f"Test MAE             : {mae_dt:,.2f}")
print(f"Test RMSE            : {rmse_dt:,.2f}")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Grafik 1: Gerçek vs Tahmin
axes[0].scatter(y_test, y_pred_dt, color="darkcyan", alpha=0.5, edgecolor="k")
axes[0].plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    "r--",
    lw=2.5,
    label="İdeal Uyum (y = x)",
)
axes[0].set_title(f"Karar Ağacı: Gerçek vs Tahmin (R²: {r2_dt:.4f})")
axes[0].set_xlabel("Gerçek Fiyat")
axes[0].set_ylabel("Tahmin Edilen Fiyat")
axes[0].legend()
axes[0].grid(True, linestyle="--", alpha=0.5)

# Grafik 2: En Önemli 10 Özellik (Feature Importance)
# Ağaç tabanlı modeller bize hangi değişkenin ne kadar karar aldırdığını doğrudan söyler
onem_dereceleri = pd.Series(
    en_iyi_dt.feature_importances_, index=X_train.columns
)
en_onemli_10 = onem_dereceleri.nlargest(10).sort_values(ascending=True)

en_onemli_10.plot(kind="barh", ax=axes[1], color="mediumseagreen", edgecolor="k")
axes[1].set_title("Fiyata En Çok Etki Eden 10 Özellik")
axes[1].set_xlabel("Önem Derecesi (Feature Importance)")

plt.tight_layout()
plt.show()
plt.figure(figsize=(18, 8))
plot_tree(
    en_iyi_dt,
    max_depth=2,
    feature_names=X_train.columns,
    filled=True,
    rounded=True,
    fontsize=10,
)
plt.title("Karar Ağacının İlk 2 Seviyesi")
plt.show()

# RANDOM FOREST #

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV

# 1. Aranacak Hiperparametre Aralığı
param_dist_rf = {
    "n_estimators": [100, 200, 300],
    "max_depth": [10, 15, 20, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", 1.0],
}

# 2. RandomizedSearchCV ile 5-Katlı Çapraz Doğrulama
rf = RandomForestRegressor(random_state=42, n_jobs=-1)

rf_search = RandomizedSearchCV(
    estimator=rf,
    param_distributions=param_dist_rf,
    n_iter=15,  # 15 rastgele kombinasyon dener (hız ve verim dengesi)
    cv=5,
    scoring="r2",
    random_state=42,
    n_jobs=-1,
)

rf_search.fit(X_train, y_train)
en_iyi_rf = rf_search.best_estimator_

# 3. Test Seti Tahmini ve Metrikler
y_pred_rf = en_iyi_rf.predict(X_test)

r2_rf = r2_score(y_test, y_pred_rf)
mae_rf = mean_absolute_error(y_test, y_pred_rf)
rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))

print("--- RASTGELE ORMAN (RANDOM FOREST) SONUÇLARI ---")
print(f"En İyi Parametreler : {rf_search.best_params_}")
print(f"Test R² Skoru        : {r2_rf:.4f}")
print(f"Test MAE (Hint Rupisi): {mae_rf:,.2f}")
print(f"Test RMSE            : {rmse_rf:,.2f}")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Grafik 1: Gerçek vs Tahmin (Milyon formatı ile)
from matplotlib.ticker import FuncFormatter

axes[0].scatter(y_test, y_pred_rf, color="royalblue", alpha=0.5, edgecolor="k")
axes[0].plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    "r--",
    lw=2.5,
    label="İdeal Uyum (y = x)",
)
axes[0].set_title(f"Random Forest: Gerçek vs Tahmin (R²: {r2_rf:.4f})")
axes[0].set_xlabel("Gerçek Fiyat")
axes[0].set_ylabel("Tahmin Edilen Fiyat")
# Sayıları sadeleştirmek için 'M' formatlayıcı
axes[0].xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x*1e-6:.1f}M"))
axes[0].yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y*1e-6:.1f}M"))
axes[0].legend()
axes[0].grid(True, linestyle="--", alpha=0.5)

# Grafik 2: En Önemli 10 Özellik (Feature Importance)
rf_onem = pd.Series(en_iyi_rf.feature_importances_, index=X_train.columns)
rf_en_onemli_10 = rf_onem.nlargest(10).sort_values(ascending=True)

rf_en_onemli_10.plot(kind="barh", ax=axes[1], color="darkorange", edgecolor="k")
axes[1].set_title("Random Forest: Fiyata En Çok Etki Eden 10 Özellik")
axes[1].set_xlabel("Önem Derecesi")

plt.tight_layout()
plt.show()

# XGBOOST

from matplotlib.ticker import FuncFormatter
import xgboost as xgb

# 1. XGBoost Regressor Model Tanımı
# n_estimators: Ağaç sayısı
# learning_rate (eta): Her ağacın hata düzeltme adımı büyüklüğü
# max_depth: Ağaç derinliği
# subsample & colsample_bytree: Aşırı öğrenmeyi engelleyen rastgele örnek/özellik seçimi
xgb_model = xgb.XGBRegressor(random_state=42, n_jobs=-1, objective='reg:squarederror')

param_grid_xgb = {
    'n_estimators': [100, 200, 300],
    'learning_rate': [0.03, 0.05, 0.1],
    'max_depth': [4, 6, 8],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0]
}

# 2. 5-Katlı Çapraz Doğrulama ile Grid Search
xgb_grid = GridSearchCV(
    estimator=xgb_model,
    param_grid=param_grid_xgb,
    cv=5,
    scoring='r2',
    n_jobs=-1
)

xgb_grid.fit(X_train, y_train)
en_iyi_xgb = xgb_grid.best_estimator_

# 3. Test Seti Tahmini ve Metrikler
y_pred_xgb = en_iyi_xgb.predict(X_test)

r2_xgb = r2_score(y_test, y_pred_xgb)
mae_xgb = mean_absolute_error(y_test, y_pred_xgb)
rmse_xgb = np.sqrt(mean_squared_error(y_test, y_pred_xgb))

print("--- XGBOOST REGRESSOR SONUÇLARI ---")
print(f"En İyi Parametreler : {xgb_grid.best_params_}")
print(f"Test R² Skoru        : {r2_xgb:.4f}")
print(f"Test MAE             : {mae_xgb:,.2f}")
print(f"Test RMSE            : {rmse_xgb:,.2f}")

print("\n--- Önceki Modellerle Kıyaslama ---")
print(f"Çoklu Doğrusal Regresyon R² : {r2_multi:.4f}")
print(f"Karar Ağacı R²             : {r2_dt:.4f}")
print(f"Random Forest R²           : {r2_rf:.4f}")
print(f"XGBoost R²                 : {r2_xgb:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Grafik 1: Gerçek vs Tahmin
axes[0].scatter(y_test, y_pred_xgb, color='crimson', alpha=0.5, edgecolor='k')
axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2.5, label='İdeal Uyum (y = x)')
axes[0].set_title(f"XGBoost: Gerçek vs Tahmin (R²: {r2_xgb:.4f})")
axes[0].set_xlabel("Gerçek Fiyat")
axes[0].set_ylabel("Tahmin Edilen Fiyat")
axes[0].xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x*1e-6:.1f}M"))
axes[0].yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y*1e-6:.1f}M"))
axes[0].legend()
axes[0].grid(True, linestyle="--", alpha=0.5)

# Grafik 2: En Önemli 10 Özellik
xgb_onem = pd.Series(en_iyi_xgb.feature_importances_, index=X_train.columns)
xgb_en_onemli_10 = xgb_onem.nlargest(10).sort_values(ascending=True)

xgb_en_onemli_10.plot(kind='barh', ax=axes[1], color='darkslateblue', edgecolor='k')
axes[1].set_title("XGBoost: Fiyata En Çok Etki Eden 10 Özellik")
axes[1].set_xlabel("Önem Derecesi (Importance)")

plt.tight_layout()
plt.show()


#MODELLERİN KIYASLAMASI 

# 1. Tüm Modellerin Tahminlerini Bir Sözlükte Toplama
# (Hafızandaki değişken isimleriyle eşleşmektedir)
modeller_tahminler = {
    "Basit Doğrusal Reg.": y_pred_simple,
    "Çoklu Doğrusal Reg.": y_pred_multi,
    "Polinomsal Reg.": y_pred_poly,
    "Ridge Regresyon": y_pred_ridge,
    "Lasso Regresyon": y_pred_lasso,
    "SVR (Destandardize)": y_pred_best_svr,
    "Karar Ağacı (Decision Tree)": y_pred_dt,
    "KNN Regressor": y_pred_knn,
    "Random Forest": y_pred_rf,
    "XGBoost Regressor": y_pred_xgb,
}

# 2. Performans Metrikleri Tablosunu Çıkarma
sonuc_listesi = []
for model_adi, tahmin in modeller_tahminler.items():
    # Boyut uyumsuzluğu riskine karşı tek boyutlu diziye indirgeme
    tahmin_arr = np.array(tahmin).ravel()

    r2 = r2_score(y_test, tahmin_arr)
    mae = mean_absolute_error(y_test, tahmin_arr)
    rmse = np.sqrt(mean_squared_error(y_test, tahmin_arr))

    sonuc_listesi.append({
        "Model": model_adi,
        "R² Skoru": r2,
        "MAE (Fiyat)": mae,
        "RMSE (Fiyat)": rmse,
    })

kiyaslama_tablosu = (
    pd.DataFrame(sonuc_listesi)
    .sort_values(by="R² Skoru", ascending=False)
    .reset_index(drop=True)
)

print("=" * 65)
print("             TÜM MODELLERİN PERFORMANS KARŞILAŞTIRMASI")
print("=" * 65)
print(
    kiyaslama_tablosu.to_string(
        formatters={
            "R² Skoru": "{:.4f}".format,
            "MAE (Fiyat)": "{:,.2f}".format,
            "RMSE (Fiyat)": "{:,.2f}".format,
        }
    )
)
print("=" * 65)

# -------------------------------------------------------------
# 3. GÖRSEL 1: R² Skoru ve MAE Hata Kıyaslama Grafikleri
# -------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(18, 6))

# R² Bar Grafiği
renkler_r2 = plt.cm.viridis(np.linspace(0.2, 0.9, len(kiyaslama_tablosu)))
bars_r2 = axes[0].barh(
    kiyaslama_tablosu["Model"],
    kiyaslama_tablosu["R² Skoru"],
    color=renkler_r2,
    edgecolor="black",
)
axes[0].set_title(
    "Modellerin $R^2$ Başarısı (1.0'a ne kadar yakınsa o kadar iyi)",
    fontsize=13,
)
axes[0].set_xlabel("$R^2$ Skoru", fontsize=11)
axes[0].grid(axis="x", linestyle="--", alpha=0.6)
axes[0].invert_yaxis()  # En iyi model en üstte görünsün

# Barların üzerine R² değerlerini yazdırma
for bar in bars_r2:
    genislik = bar.get_width()
    axes[0].text(
        genislik + 0.01,
        bar.get_y() + bar.get_height() / 2,
        f"{genislik:.3f}",
        va="center",
        fontsize=10,
        fontweight="bold",
    )

# MAE Bar Grafiği
renkler_mae = plt.cm.magma(np.linspace(0.3, 0.8, len(kiyaslama_tablosu)))
bars_mae = axes[1].barh(
    kiyaslama_tablosu["Model"],
    kiyaslama_tablosu["MAE (Fiyat)"],
    color=renkler_mae,
    edgecolor="black",
)
axes[1].set_title(
    "Ortalama Mutlak Hata - MAE (Ne kadar düşükse o kadar iyi)", fontsize=13
)
axes[1].set_xlabel("Hata Tutarı", fontsize=11)
axes[1].xaxis.set_major_formatter(
    FuncFormatter(lambda x, _: f"{x*1e-3:.0f}K")
)  # Binlik 'K' gösterimi
axes[1].grid(axis="x", linestyle="--", alpha=0.6)
axes[1].invert_yaxis()

plt.tight_layout()
plt.show()

# -------------------------------------------------------------
# 4. GÖRSEL 2: Tüm Modellerin Gerçek vs. Tahmin Panel Matrisi
# -------------------------------------------------------------
toplam_model = len(modeller_tahminler)
satir = 2
sutun = int(np.ceil(toplam_model / satir))

fig, axes = plt.subplots(satir, sutun, figsize=(20, 9))
axes = axes.ravel()

formatter = FuncFormatter(lambda x, _: f"{x*1e-6:.1f}M")

for i, (model_adi, tahmin) in enumerate(modeller_tahminler.items()):
    ax = axes[i]
    tahmin_arr = np.array(tahmin).ravel()
    r2_deger = r2_score(y_test, tahmin_arr)

    # Scatter Plot
    ax.scatter(y_test, tahmin_arr, alpha=0.4, color="royalblue", edgecolor="k")

    # İdeal Tahmin Doğrusu (y = x)
    ax.plot(
        [y_test.min(), y_test.max()],
        [y_test.min(), y_test.max()],
        "r--",
        lw=2,
        label="İdeal (y = x)",
    )

    ax.set_title(f"{model_adi}\n($R^2$: {r2_deger:.3f})", fontsize=11)
    ax.set_xlabel("Gerçek", fontsize=9)
    ax.set_ylabel("Tahmin", fontsize=9)
    ax.xaxis.set_major_formatter(formatter)
    ax.yaxis.set_major_formatter(formatter)
    ax.grid(True, linestyle="--", alpha=0.5)

# Varsa boş kalan alt eksenleri kapatma
for j in range(i + 1, len(axes)):
    fig.delaxes(axes[j])

plt.suptitle(
    "Tüm Modeller: Gerçek Satış Fiyatı vs. Model Tahminleri",
    fontsize=16,
    y=1.02,
)
plt.tight_layout()
plt.show()

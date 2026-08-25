# Faz 4 Raporu — Model Karşılaştırması

## 1. Kurulum

6 model (Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost, MLP),
AYNI veri (`train.csv`), AYNI ön işleme (RobustScaler, Faz 3) ve AYNI öznitelik
kümesi (39, Faz 2) ile eğitildi. HP araması: her modele **eşit bütçe** (5
elle-seçilmiş konfigürasyon), her aday train'de eğitilip validation'da F1@0.5
ile değerlendirildi. En iyi konfigürasyon için validation'da AYRICA model-özel
F1-optimal eşik arandı (test setine hiç dokunulmadı).

**Neden 5 konfigürasyon/model (büyük otomatik arama değil):** Hesaplama maliyeti
— 942K satırlık train setinde MLP'nin tek bir konfigürasyonu bile 70-457 saniye
sürdü. 5 konfigürasyon, tüm modeller için EŞİT ve dengeli bir bütçe sağladı.

## 2. Ana Karşılaştırma Tablosu (validation)

| Model | Eşik | F1 | Precision | Recall | ROC-AUC | PR-AUC | FPR | Eğitim(sn) | Boyut(MB) | Gecikme(ms/1000) |
|---|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.390 | 0.5696 | 0.6613 | 0.5002 | 0.8110 | 0.6350 | 0.0718 | 107.11 | 0.002 | 0.596 |
| Random Forest | 0.465 | 0.9173 | 0.9601 | 0.8783 | 0.9747 | 0.9559 | 0.0102 | 91.61 | **1289.77** | **38.577** |
| XGBoost | 0.451 | 0.9197 | 0.9575 | 0.8848 | 0.9783 | 0.9625 | 0.0110 | **7.48** | 1.584 | 3.059 |
| **LightGBM** | 0.463 | **0.9218** | 0.9594 | 0.8870 | **0.9797** | **0.9644** | 0.0105 | 9.43 | 5.318 | 3.888 |
| CatBoost | 0.379 | 0.9159 | 0.9509 | 0.8835 | 0.9756 | 0.9591 | 0.0128 | 13.63 | **0.812** | **1.787** |
| MLP | 0.460 | 0.9080 | 0.9449 | 0.8738 | 0.9730 | 0.9536 | 0.0143 | 230.92 | 0.129 | 1.277 |

## 3. 5-Katlı Stratified CV (train.csv, mean±std)

| Model | F1 (mean±std) |
|---|---|
| **LightGBM** | **0.9201 ± 0.0006** |
| XGBoost | 0.9182 ± 0.0009 |
| RandomForest | 0.9156 ± 0.0010 |
| CatBoost | 0.9144 ± 0.0007 |
| MLP | 0.9054 ± 0.0018 |
| LogisticRegression | 0.5701 ± 0.0022 |

**CV, tek-bölünme sıralamasını tamamen doğruladı** — sonuç tek bir bölünmenin
tesadüfü değil (ağır istatistik testi kullanılmadan, sadece 5 bağımsız fold'un
tutarlılığıyla). LightGBM ayrıca en düşük std'ye (0.0006) sahip — en kararlı model.

## 4. Bulgular ve Yorum

- **LightGBM en iyi model**: en yüksek F1/ROC-AUC/PR-AUC (hem tek-bölünme hem CV),
  XGBoost'a çok yakın bir farkla ve neredeyse aynı eğitim süresiyle.
- **Logistic Regression** beklenildiği gibi en düşük performansı verdi
  (F1=0.5696/0.5701) — doğrusal sınır, ARP/Benign arasındaki doğrusal-olmayan
  etkileşimi yakalayamıyor. Bu, görevin "kolay" olmadığını ve ağaç-tabanlı/
  doğrusal-olmayan yöntemlerin gerçekten gerekli olduğunu doğruluyor.
- **Random Forest'ın kaynak maliyeti çarpıcı**: rekabetçi F1 (0.9173/0.9156)
  elde etmesine rağmen model boyutu **1.29 GB**, çıkarım gecikmesi **38.6ms/1000
  satır** — LightGBM'den ~243× büyük, ~10× daha yavaş, F1'de ise GERİSİNDE. Bu,
  Random Forest'ı edge-cihaz dağıtımı için pratik olarak eler.
- **MLP tüm ağaç-tabanlı modellerin gerisinde kaldı** (F1=0.9080/0.9054) ve en
  uzun eğitim süresine sahip (231s, LightGBM'den ~24× yavaş) — "tablo veride
  derin öğrenme ağaçları geçer mi?" sorusuna bu veri setinde **HAYIR** yanıtı.

## 5. Karar

**LightGBM final model olarak seçildi** — Faz 5 (SHAP/LIME), Faz 6 (iyileştirme)
ve Faz 7 (final test) bu model üzerinde yürütülecek. XGBoost gerçek bir
alternatif olarak makalede raporlanmaya devam edecek.

---
**Karar defteri güncellendi:** `docs/decisions.md` (3 yeni satır).

## Sıradaki faz
Faz 5 — SHAP + LIME Açıklanabilirlik Analizi (LightGBM üzerinde, validation
verisiyle).

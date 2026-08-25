# Faz 3 Raporu — Ön İşleme Kararları (Kıyaslamalı)

Tüm deneyler `train.csv` üzerinde fit edilip `validation.csv` üzerinde
değerlendirildi (test setine dokunulmadı). Kod: `src/05_preprocessing_comparison.py`.

## 1. Ölçekleme: None vs StandardScaler vs RobustScaler

**Neden test edildi (Logistic Regression ile):** Ağaç-tabanlı modeller (LightGBM)
ölçekten teorik olarak bağımsızdır; ölçekleme kararının GERÇEKTEN etkili olduğu
mesafe/gradyan-duyarlı bir model (Logistic Regression) üzerinde test edilmesi
gerekiyordu — Faz 4'te SVM ve MLP de bu gruba girecek.

| Ölçekleme | F1 | Precision | Recall | Süre |
|---|---|---|---|---|
| Yok | 0.4048 | 0.8345 | 0.2672 | 116.4s (lbfgs YAKINSAMADI) |
| StandardScaler | 0.5466 | 0.8245 | 0.4088 | 3.1s |
| RobustScaler | 0.5464 | 0.8317 | 0.4069 | 111.9s* |

*RobustScaler'ın yakınsama süresinin StandardScaler'dan çok daha uzun olması
ilginç bir yan bulgu — muhtemelen IQR-tabanlı ölçeklemenin bazı aşırı-çarpık
sütunlarda (`Rate`, `Variance`) StandardScaler kadar "sıkı" bir aralığa
sıkıştırmaması, optimizasyon yüzeyini biraz daha zorlaştırması. F1 farkı
ihmal edilebilir (0.0002) olduğundan bu süre farkı KARARI değiştirmedi.

**LightGBM ölçek-bağımsızlık kontrolü:** F1 (ölçeksiz)=0.9203 vs F1
(RobustScaler)=0.9200 — fark sadece 0.0003, teorinin ampirik doğrulaması.

**Karar: RobustScaler.** Gerekçe: (a) Faz 1 EDA'sı `Rate` (0.0002–3.145.728),
`IAT`, `Variance` (maks 135.848.458) gibi ağır çarpık/aykırı-değerli sütunları
belgelemişti — RobustScaler (medyan/IQR tabanlı) bu tür dağılımlar için StandardScaler'dan
(ortalama/std tabanlı, aykırı değerlere duyarlı) teorik olarak daha uygundur.
(b) Ampirik olarak StandardScaler ile pratikte eşit (F1 farkı 0.0002),
ikisi de "ölçeksiz"e göre büyük fark yaratıyor (F1 +0.14). (c) LightGBM'de
neredeyse hiç fark yaratmıyor (0.0003) — yani RobustScaler'ı TÜM modeller için
ortak pipeline'da kullanmak, ağaç modellerine zarar vermeden doğrusal/mesafe
modellerine fayda sağlar (Faz 4'ün "aynı ön işleme" adillik kuralına uygun).

## 2. Dengesizlik: Yok vs class_weight vs SMOTE

**Neden LightGBM ile test edildi:** Faz 4'ün önde gelen model adayı; ortak
pipeline kararı burada verilecek.

| Strateji | F1 | Precision | Recall | FPR | Süre |
|---|---|---|---|---|---|
| Yok | **0.9203** | 0.9632 | 0.8811 | **0.0094** | 8.2s |
| class_weight='balanced' | 0.9111 | 0.9101 | 0.9122 | 0.0252 | 9.8s |
| SMOTE | 0.9187 | 0.9552 | 0.8850 | 0.0116 | 45.4s (+29.9s resample) |

**Karar: Hiçbir strateji uygulanmayacak ("yok").** Gerekçe: "Yok" F1'de en
iyi sonucu verdi. `class_weight` Recall'i artırdı (+0.031) ama FPR'yi
neredeyse 3 KATINA çıkardı (%0.94→%2.52) — F1 net olarak DÜŞTÜ. SMOTE de
"yok"un gerisinde kaldı. **Bu, önceki çalışmadaki "SMOTE ağaç-tabanlı
modellerde her zaman kazandırmaz" bulgusunun, tamamen bağımsız bir veri
setinde BAĞIMSIZ bir tekrarıdır** — rastgele bir tesadüf olmadığını
güçlendiriyor. Bu karar sadece LightGBM ile test edildi; Faz 4'te SVM/MLP gibi
dengesizliğe daha duyarlı algoritmalarda ayrıca izlenecek, ancak ortak
pipeline'ın varsayılanı (adil kıyas gereği) "yok" olacaktır.

## 3. Eşik Seçimi (F1-optimal, validation)

"Yok" stratejisiyle elde edilen olasılıklar üzerinde `precision_recall_curve`
ile F1-optimal eşik arandı:

| Eşik | F1 | Precision | Recall |
|---|---|---|---|
| 0.5 (varsayılan) | 0.9203 | 0.9632 | 0.8811 |
| **0.4417 (F1-optimal)** | **0.9208** | — | — |

Kazanç marjinal (+0.0005) ama altın kural gereği eşik SADECE validation'da
seçildi. **Karar: 0.4417 kullanılacak** (marjinal de olsa optimal olduğu için).

## 4. Metrik Gerekçesi

Naif "hep Benign" tahmini validation'da:
- **Accuracy = %78.12**
- **F1 (ARP sınıfı) = 0.0000**

Yani hiçbir saldırıyı tespit etmeyen bir model bile "iyi" görünen bir Accuracy
skoru elde ediyor. **Karar: birincil metrik F1 (ve ikincil olarak PR-AUC)
olacak; Accuracy sadece referans/bağlam için raporlanacak, hiçbir model
seçimi Accuracy'ye dayanmayacak.**

## 5. Final Ortak Pipeline (Faz 4'e taşınacak)

1. Öznitelik kümesi: orijinal 39 öznitelik (Faz 2 kararı)
2. Ölçekleme: RobustScaler (train'e fit, val/test'e sadece transform)
3. Dengesizlik: yok (doğal dağılım)
4. Karar eşiği: 0.4417 (validation F1-optimal; ağaç-dışı olasılıksal modellerde de bu eşik kullanılacak, gerekirse Faz 4'te model-özel yeniden doğrulanacak)
5. Birincil metrik: F1, ikincil: PR-AUC, ROC-AUC, FPR; Accuracy sadece bağlam

---
**Karar defteri güncellendi:** `docs/decisions.md` (4 yeni satır).

## Sıradaki faz
Faz 4 — Model Karşılaştırması (Logistic Regression, Random Forest, XGBoost,
LightGBM, CatBoost, MLP), yukarıdaki ortak pipeline ile, 5-katlı CV.

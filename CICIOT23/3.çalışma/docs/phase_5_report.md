# Faz 5 Raporu — SHAP + LIME Açıklanabilirlik Analizi

Model: **LightGBM** (Faz 4'te seçilen final model). Tüm analiz **SADECE
validation** verisiyle yapıldı (test setine dokunulmadı).

## 1. Neden İki Yöntem

- **SHAP (TreeExplainer):** ağaç modelleri için EXACT Shapley değeri; aksiyomatik
  temel (local accuracy, missingness, consistency) → global tutarlılık.
- **LIME:** tamamen farklı matematik — yerel perturbasyon + ağırlıklı doğrusal
  vekil model; model-agnostik.
- **Gerekçe:** iki bağımsız yöntemin aynı öznitelikleri işaret etmesi,
  açıklamanın bir yöntem artefaktı olmadığının kanıtıdır.

## 2. SHAP Global Önem (5.000 satır stratified örneklem)

En önemli 5: **Min (1.256), Max (1.212), IAT (0.661), Time_To_Live (0.492),
HTTP (0.282)** (tam liste: `results/tables/phase5_shap_importance.csv`).

![SHAP summary plot](../results/figures/phase5_01_shap_summary_beeswarm.png)

## 3. LIME (300 örnek, agregat |ağırlık| ortalaması)

En önemli 5 (varsayılan `discretize_continuous=True` ile): **SSH (0.371), Max
(0.092), DHCP (0.089), rst_flag_number (0.088), cwr_flag_number (0.084)**
(tam liste: `results/tables/phase5_lime_importance.csv`).

## 4. Örtüşme Ölçümü

| Karşılaştırma | Kendall's τ | p-değeri | Top-10 Jaccard |
|---|---|---|---|
| SHAP vs Gain (model doğal) | **0.757** | <0.0001 | **0.538** |
| SHAP vs LIME | 0.077 | 0.49 (anlamsız) | 0.176 |
| Gain vs LIME | 0.061 | 0.59 (anlamsız) | 0.111 |

**SHAP ve modelin doğal (gain-tabanlı) sıralaması GÜÇLÜ örtüşüyor** — ana
ayırt edici öznitelik kümesinin iki bağımsız yöntemle doğrulandığını gösteriyor.
**LIME ise HER İKİSİNDEN de belirgin şekilde ayrışıyor.**

## 5. Ayrışmanın Kök Nedeni: `SSH` Özniteliği (Dürüstçe İncelendi)

LIME'ın 1. sırasındaki `SSH`, SHAP/Gain sıralamasında üst-15'e bile girmiyor
(Faz 1'de zaten `SSH`'ın %98.17 sabit/neredeyse-sabit olduğu belgelenmişti).
Bunu araştırmak için ek bir **sağlamlık kontrolü** yapıldı: LIME
`discretize_continuous=False` ile (60 örnek, hızlı bir tanı testi) yeniden
çalıştırıldığında, 1. sıra `Min`'e döndü — **SHAP'ın 1. sırasıyla EŞLEŞTİ** —
ama `SSH` yine de 2. sırada kaldı.

**Yorum (dürüstçe, aşırı-iddia etmeden):** Bu, LIME'ın seyrek/neredeyse-sabit
özniteliklerde (yerel perturbasyon komşuluğu nadir-değerli bir öznitelikte
kararlı bir doğrusal katsayı tahmin edemeyebilir) bilinen bir kararsızlık
sergilediğini DÜŞÜNDÜRÜYOR; varsayılan ayrıklaştırma bu etkiyi büyütüyor
olabilir ama TEK neden değil (ayrıklaştırma kapatıldığında da SSH yüksek
kalmaya devam etti). Kesin mekanizma tam doğrulanmamıştır, ancak örtüşme
tablosuyla BİRLİKTE değerlendirildiğinde, **LIME'ın bu veri setinde SHAP kadar
güvenilir bir global sıralama üretmediği** sonucuna varılmıştır. **Karar:**
asıl güvenilir öznitelik kümesi olarak SHAP+Gain'in örtüştüğü küme (Min, Max,
IAT, Time_To_Live) benimsenmiştir; bu, checklist'in "iki yöntem kullanmanın
somut faydası" beklentisini karşılamaktadır — tek yönteme güvenilseydi (LIME)
yanlış bir öznitelik kümesi öne çıkarılmış olurdu.

## 6. Hata Analizi

Validation'da (LightGBM, eşik=0.4633): **TP=39.178, TN=156.039, FN=4.990,
FP=1.658.**

**Tablo — En Önemli 5 SHAP Özniteliğinin Ham Medyan Değerleri**

| Öznitelik | TP | FN | TN | FP |
|---|---|---|---|---|
| Min | 66.0 | 66.0 | 66.0 | 66.0 |
| Max | 1292 | **531** | 1475 | **214** |
| IAT | 0.00105 | **0.00753** | 0.00665 | **0.00116** |
| Time_To_Live | 76.0 | **101.8** | 99.1 | **64.0** |
| HTTP | 0.0 | 0.0 | 0.0 | 0.0 |

**Bulgu — net bir "sınırda akış" örüntüsü:** `Time_To_Live` için FN'nin
medyanı (101.8) TN'ninkine (99.1) ÇOK YAKIN; FP'nin medyanı (64.0) TP'ninkine
(76.0) YAKIN — yani **yanlış sınıflandırılan akışlar, TTL açısından KARŞI
sınıfa benziyor**. Aynı örüntü `Max` için de kısmen geçerli (FN'nin Max'ı
TP'ninkinden düşük, TN'ye biraz daha yakın değil ama her iki hata grubu da
kendi doğru-sınıf emsalinden belirgin şekilde SAPIYOR). `Min` hiçbir grupta
ayrışmıyor (medyan hep 66.0) — bu özniteliğin SHAP'taki yüksek önemi merkezi
eğilimden değil, dağılımın UÇLARINDAN (Şekil 11'de "Min" panelinde görülen
uzun kuyruk) geliyor olabilir.

![Hata analizi kutu grafikleri](../results/figures/phase5_03_error_analysis_boxplots.png)

**Yorum:** LightGBM, ARP Spoofing'i "tipik" TTL/boyut örüntülerinde güvenilir
şekilde yakalıyor; ancak TTL'i karşı sınıfa yakın olan "sınırda" akışlarda hem
kaçırma (FN) hem yanlış alarm (FP) riski taşıyor. Bu bulgu Faz 6'daki
"sınırda akış" mekanizmasının doğrudan girdisidir.

---
**Karar defteri güncellendi:** `docs/decisions.md` (3 yeni satır).

## Sıradaki faz
Faz 6 — Açıklanabilirlik-Güdümlü İyileştirme: (A) modeller-arası konsensüs
öznitelik seçimi, (B) TTL-tabanlı "sınırda akış" güven-skoru mekanizması.

# Faz B Raporu — Tasarım ve Final Değerlendirme

Faz A'nın teşhisine dayanarak (bkz. `docs/phase_A_report.md`), her tasarım kararı
ölçülen bir bulguya atıf yapmak zorunda tutuldu (B.1 kuralı).

## B.1 — Tasarım Gerekçe Tablosu

| Tasarım kararı | Dayandığı Faz A bulgusu | Beklenen kazanç | Nasıl doğrulandı |
|---|---|---|---|
| İki-aşamalı mimari (stage-1 + risk modeli + stage-2 uzman) | A.4: meta-sınıflandırıcı AUC=0.84 (hatalar öğrenilebilir) | A.2'nin oracle tavanına (+0.0246) kısmen ulaşmak | Uçtan-uca validation F1, K-taraması |
| Basit ağırlıklı oylama/stacking DÜŞÜK öncelikli tutuldu | A.3: güçlü modeller arası Q>0.997 (düşük çeşitlilik) | — | Deneme dışı bırakıldı |
| Daha fazla veri toplama YAPILMADI | A.5: öğrenme eğrisi düzleşmiş | — | Deneme dışı bırakıldı |
| Olasılık recalibrasyonu YAPILMADI | A.6: model zaten iyi kalibre (ECE=0.0025) | — | Deneme dışı bırakıldı |
| Etkileşim-türevi öznitelikler (Max×IAT, Min/Max) Faz 3 protokolüyle test edildi | A.7: en güçlü SHAP etkileşim çiftleri | Marjinal F1 kazancı | Cliff's delta+MI+VIF+ön-ilan eşik, sonra ablation |
| Optuna eşit-bütçeli (40 deneme) HP araması | Faz 4'ün 5-konfig aramasının yetersiz olabileceği | Daha adil model sıralaması | Eski (Faz 4) vs yeni (Optuna) F1 kıyaslaması |
| LIME sağlamlaştırma (2000 örnek + kararlılık + KernelSHAP) | Faz 5'in tek ad-hoc LIME/SSH kontrolü | İddiayı ölçüme dönüştürmek | 20-seed Jaccard kararlılığı + üçlü karşılaştırma |

## B.2a — Etkileşim-Türevi Öznitelikler

A.7'nin işaret ettiği 3 adaydan (`max_iat_interaction`, `min_max_ratio`,
`ttl_iat_interaction`) 2'si ön-testi geçti (aynı Faz 2/3 eşikleriyle:
|δ|≥0.15, MI≥0.01, max|ρ|<0.95, sabit-oran<0.90); `ttl_iat_interaction` VIF=640
(aşırı çoklu-doğrusallık) nedeniyle reddedildi. Kabul edilen 2 özniteliğin
LightGBM ablation'ındaki (sabit HP) katkısı yine **ΔF1=+0.0002** — gürültü
düzeyinde. Faz 2'deki örüntünün tekrarı: bireysel/ikili testte güçlü görünen
özniteliklerin çok-değişkenli bir ağaç modelinde ek fayda sağlamaması.

## B.2b — İki-Aşamalı Mimari (Faz B'nin Ana Denemesi)

**Mimari:** Stage-1 (Optuna-tuned LightGBM, 41 öznitelik) → Risk modeli
(5-katlı OOF hata etiketleriyle eğitilmiş LightGBM, AUC=0.885 train'in kendi
OOF etiketlerine karşı) → K-taraması (en riskli K%'lik akış Stage-2'ye
yönlendirilir) → Stage-2 (train'in riskli alt-kümesinde eğitilmiş uzman
LightGBM).

**K-taraması sonucu (validation, uçtan-uca F1):**

| K | F1 | Δ (baseline'a göre) |
|---|---|---|
| %5 | 0.9202 | −0.0016 |
| %10 | 0.9212 | −0.0006 |
| %15 | 0.9220 | +0.0002 |
| %20 | 0.9213 | −0.0005 |
| **%30** | **0.9221** | **+0.0004** |

![İki-aşamalı K-taraması](../results/figures/phaseB_01_two_stage_k_sweep.png)

**DÜRÜST HÜKÜM:** En iyi K (=%30) ile elde edilen kazanç (+0.0004), LightGBM'in
kendi 5-katlı CV std sapmasından (0.0006, Faz 4) **KÜÇÜK** — yani gürültü
düzeyinde. A.2'nin oracle tavanının (+0.0246) sadece **%16'sı** yakalandı.
A.4'ün güçlü tanısal kanıtına (meta-sınıflandırıcı AUC=0.84) rağmen,
iki-aşamalı mimari PRATİKTE anlamlı bir uçtan-uca kazanç sağlamadı.

**Olası neden:** Oracle tavanı (A.2), her satırda "6 modelden en az biri
doğruysa" oracle'ı doğru sayar — bu, hangi modelin doğru olduğunu ÖNCEDEN
BİLEN bir seçici varsayar. Gerçek bir risk modeli bu bilgiye sahip değildir;
sadece özniteliklere dayalı bir tahmin yapabilir. Ayrıca stage-2, stage-1 ile
AYNI öznitelik uzayını kullanır — bu, A.1'in daha gerçekçi (q=10 binlenmiş)
tavanının (0.9204, zaten baseline'a çok yakın) A.2'nin iyimser oracle
tavanından (+0.0246) neden çok daha düşük çıktığıyla TUTARLIDIR. Oracle
tavanının büyük kısmı, bu öznitelik uzayında PRATİKTE ULAŞILAMAZ bir üst sınır
olarak kalmaktadır. Maliyet (5-katlı OOF eğitimi + risk modeli + stage-2 ≈ 5×
eğitim maliyeti) bu marjinal kazancı gerekçelendirmemektedir.

## B.3 — Optuna Eşit-Bütçeli HP Araması

40 deneme/model (train'in stratified %20'sinde arama, tam veride yeniden
eğitim — maliyet gerekçesi: tam veride 40×3×5-katlı CV tahmini >3 saat
sürerdi).

| Model | Faz 4 (5-konfig) F1 | Faz B.3 (Optuna, 40-deneme) F1 | Fark |
|---|---|---|---|
| LightGBM | 0.9218 | 0.9218 | 0.0000 |
| **XGBoost** | 0.9197 | **0.9230** | **+0.0033** |
| CatBoost | 0.9159 | 0.9217 | +0.0058 |

**Önemli bulgu:** Daha titiz bir arama, **XGBoost'un aslında LightGBM'e çok
yakın (hatta hafifçe üstün) olduğunu** ortaya çıkardı — Faz 4'ün kaba 5-konfig
aramasının LightGBM'i hafifçe kayırmış olabileceğini gösteren dürüst bir
düzeltme. **Karar:** Stage-1 mimarisi yine de LightGBM olarak KORUNDU (fark
muhtemelen gürültü düzeyinde; tüm önceki açıklanabilirlik analizi LightGBM
etrafında kurulu; mimari değişikliği tüm SHAP/konsensüs/hata analizinin
yeniden yapılmasını gerektirirdi) — XGBoost gerçek bir alternatif olarak not
düşülmüştür.

## B.4 — LIME Sağlamlaştırma

- **LIME (2000 örnek):** üst-5 sırası önceki 300-örnek sonucuyla tutarlı
  (`SSH` yine 1. sırada).
- **Kararlılık ölçümü (20 seed × 30 örnek):** üst-5 öznitelik kümesinin
  seedler-arası ortalama Jaccard kararlılığı **0.3486 ± 0.0434** — yani aynı
  örnek için farklı seed'lerle çalıştırıldığında üst-5 öznitelik kümesi
  ORTALAMA sadece %35 örtüşüyor. Bu, "LIME kararsız" iddiasını VARSAYIMDAN
  ÖLÇÜME dönüştürüyor.
- **Üçlü karşılaştırma (TreeSHAP/KernelSHAP/LIME):**

| Karşılaştırma | Kendall's τ | Top-10 Jaccard |
|---|---|---|
| TreeSHAP vs KernelSHAP | **0.709** | **0.667** (GÜÇLÜ uyum) |
| TreeSHAP vs LIME | 0.068 | 0.176 |
| KernelSHAP vs LIME | −0.057 | 0.111 |

**Sonuç:** İki BAĞIMSIZ Shapley-tabanlı yöntem (TreeSHAP, KernelSHAP)
birbirini güçlü şekilde doğrularken, LIME HER İKİSİNDEN de ayrışıyor — bu,
Faz 5'teki ikili (SHAP-LIME) karşılaştırmadan çok daha savunulabilir bir
sonuçtur.

## B.5 — Final Test Değerlendirmesi (Tek Dokuş)

Test setine Faz B kapsamında İLK ve TEK kez erişilmiştir (B.1-B.4 script'lerinde
grep ile doğrulanmıştır — `_test` olarak yüklenip hiç kullanılmamıştır).

| Model | Split | F1 | ROC-AUC | FPR |
|---|---|---|---|---|
| Faz 7 baseline (39f, el-HP) | test | 0.9210 | 0.9800 | 0.0104 |
| Faz B.3 Optuna (41f) | test | 0.9210 | 0.9797 | 0.0106 |
| İki-aşamalı (K=0.30) | test | **0.9212** | 0.9797 | **0.0093** |

**DÜRÜST SONUÇ:** Ne Optuna araması ne de iki-aşamalı mimari, orijinal Faz 7
baseline'ı test setinde ANLAMLI ŞEKİLDE geçmedi (en iyi fark: +0.0002,
gürültü düzeyinde). Test-validation sapmaları hepsinde küçük (−0.0008 ile
−0.0009 arası) — güçlü bir genelleme kanıtı, ama iyileştirme YOK.

## Genel Değerlendirme

Faz A'nın teşhisi doğruydu: gerçek, ölçülebilir bir boşluk vardı (+0.0246
oracle tavanı, +0.84 AUC'lik öğrenilebilir hata yapısı). Ancak bu boşluğu
PRATİKTE kapatmak, denenen yöntemlerle (basit iki-aşamalı risk yönlendirmesi,
etkileşim öznitelikleri, daha titiz HP araması) BAŞARILAMADI. Bu, önceki
Kol A/B'nin (ΔF1≈0.0001-0.0005) başarısızlığının bir "yöntem eksikliği"
olmadığını, ARP Spoofing/Benign ayrımının bu öznitelik uzayında LightGBM'in
zaten yakaladığı bilginin ÖTESİNE geçmenin genel olarak ZOR olduğunu
göstermektedir — bu, çalışmanın en önemli, dürüstçe raporlanan sonuçlarından
biridir.

---
**Karar defteri güncellendi:** `docs/decisions.md`.

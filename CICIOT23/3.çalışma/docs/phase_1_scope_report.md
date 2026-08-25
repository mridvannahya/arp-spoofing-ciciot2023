# Faz 1 Raporu — Kapsam Daraltma ve Envanter

*(Not: Bu, önceki genişletilmiş çalışmanın Faz 1'inden farklı, `paper/prompt.md`'de
tanımlanan YENİ, daraltılmış kapsamın Faz 1'idir.)*

## 1. Kapsam Tablosu

### 1.1 KALIYOR (yeni kapsamda, `src/` içinde)

| Dosya | İçerik | Kapsam maddesi | Durum |
|---|---|---|---|
| `01_prepare_data.py` | Veri kaynağı, ikili alt-küme, temizlik | 1.1/1 | Tamam, yeniden hesaplama gerekmiyor |
| `02_eda.py` | Sızıntı+kalite kontrolleri, EDA | 1.1/3,4 | Tamam |
| `03_feature_engineering.py`, `04_feature_ablation.py` | Öznitelik mühendisliği (1. tur, 6 aday) | 1.1/5 | Tamam |
| `05_preprocessing_comparison.py` | Ölçekleme/dengeleme/eşik kıyaslaması | 1.1/6 | Tamam |
| `06_model_comparison.py` | 6 model, 5-konfig ön-tarama | 1.1/7 | Tamam AMA "eşit bütçeli HP araması" tam karşılanmıyor — bkz. Eksik Liste 2.2 |
| `07_cross_validation.py`, `29_cv_figure.py` | 5-katlı CV | 1.1/8 | Tamam |
| `08_model_comparison_figures.py` | Model karşılaştırma şekilleri | 1.1/7 | İçerik tamam, IEEE format speklerine göre YENİDEN üretilecek (Faz 6) |
| `09_explainability.py` | SHAP+LIME (kazanan model) | 1.1/9 | SHAP=5000, LIME=300 örneklem — FARKLI büyüklükler, düzeltme gerekiyor (2.4) |
| `10_error_analysis.py` | TP/TN/FN/FP hata analizi | 1.1/9 | Sadece medyan var, Cliff's delta+Wasserstein YOK (2.3) |
| `pipeline.py`, `plot_style.py` | Ortak altyapı | — | Tamam |

### 1.2 TARTIŞMALI — kararınızı bekliyorum

| Dosya | İçerik | Sorun |
|---|---|---|
| `14_final_evaluation.py` | Final test değerlendirmesi (baseline + k=15 konsensüs karşılaştırması) | Baseline kısmı kapsam İÇİ (madde 8), k=15 kısmı kapsam DIŞI (öznitelik konsensüsüne dayanıyor). **Öneri:** arşivle, Faz 3'te SADECE baseline'ı bootstrap GA ile yeniden değerlendiren temiz bir script yaz. |
| `26_gapB_lime_robust.py`, `27_gapB_kernelshap.py` | LIME 2000-örneklem + 20-seed kararlılık ölçümü + KernelSHAP üçlü karşılaştırma | LIME kararlılık ölçümü kapsam maddesi 2.4'ün AYNEN istediği şey (`docs/`'ta zaten mevcut: `phaseB4_stability_summary.csv` → Jaccard=0,3486±0,0434). KernelSHAP kısmı ise yeni promptta İSTENMEMİŞ (sadece "SHAP ve LIME aynı örneklemde" deniyor, üçüncü bir yöntem istenmiyor). **Sorularım:** (a) Bu iki dosyayı `gapB` adından arındırıp kapsam-içi olarak yeniden adlandırıp KORUYALIM mı (kararlılık sonucu zaten doğru, madde 6 gereği yeniden hesaplanmamalı)? (b) KernelSHAP karşılaştırmasını makaleye hiç almadan sadece "ek sağlamlık kontrolü" olarak mı bırakalım, yoksa tamamen mi çıkaralım? |

### 1.3 ARŞİVLENDİ (`archive/` altına TAŞINDI, silinmedi)

| Kategori | Dosyalar | Gerekçe (prompt.md madde) |
|---|---|---|
| Öznitelik konsensüsü / k-taraması | `11_consensus_feature_selection.py`, `13_k_sweep.py` + `phase6_consensus_ranking.csv`, `phase6_per_model_ranks.csv`, `phase6_k_sweep_results.csv`, ilgili modeller (`lightgbm_k*.joblib`) | "Öznitelik konsensüsü (Borda), k-taraması" |
| İki-aşamalı mimari / belirsizlik triyajı | `12_borderline_flow_mechanism.py`, `28_gapB_two_stage_model.py` + `phase6_borderline_yield_curve.csv`, `phaseB2b_*`, modeller (`risk_model.joblib`, `stage2_expert_model.joblib`) | "İki aşamalı mimari, belirsizlik triyajı, Kol A/Kol B" |
| Boşluk/tavan analizi | `15_gapA_irreducible_error.py` + `phaseA1_*` | "Boşluk/tavan analizi (irreducible error, oracle üst sınırı, teorik tavan, binleme)" |
| Ensemble çeşitlilik | `16_gapA_oracle_diversity.py` + `phaseA2_*`, `phaseA3_*` | "Ensemble çeşitlilik analizi (Q-statistic, hata örtüşme matrisi)" |
| Hata öğrenilebilirliği | `17_gapA_error_profiling.py` + `phaseA4_*` | "Hata öğrenilebilirliği / meta-sınıflandırıcı" |
| Öğrenme eğrisi | `18_gapA_learning_curve.py` + `phaseA5_*` | "Öğrenme eğrisi" |
| Kalibrasyon | `19_gapA_calibration.py` + `phaseA6_*` | "Faz A/Faz B kavramlarının tamamı" (açıkça adı geçmiyor ama Faz A'nın bir alt-analizi) |
| SHAP etkileşim matrisi | `20_gapA_shap_interactions.py` + `phaseA7_*` | "SHAP etkileşim matrisi" |
| `Min` vaka analizi | `21_gapA_min_paradox.py` + `phaseA8_*` | Faz A'nın bir parçası (bkz. not aşağıda) |
| Genelleme testi | `22_gapA_generalization.py` + `phaseA9_*` | "Diğer saldırı sınıflarına genelleme testi" |
| 2. tur öznitelik (SHAP-etkileşim türevi) | `23_gapB_interaction_features.py`, `24_gapB_interaction_ablation.py` + `phaseB2a_*` | Kaynağı (SHAP etkileşim matrisi) kapsam dışı olduğu için bağımlı analiz de dışarıda |
| Optuna arama (41-öznitelik, tek-bölünme) | `25_gapB_optuna_search.py` + `phaseB3_*` + modeller | Yanlış öznitelik kümesi (41, kapsam dışı 2 öznitelik içeriyor) VE yanlış metodoloji (tek bölünme, 3-katlı CV değil) — Faz 2.2'de DOĞRU şekilde yeniden yapılacak |
| Eski akış şeması | `30_methodology_flowchart.py` + `phase0_00_methodology_flowchart.png` | İçinde harfiyen "Phase A"/"Phase B" metni var (yeni kural bunu YASAKLIYOR) — Faz 6'da yeniden çizilecek |
| B.5 final değerlendirme | `31_gapB_final_evaluation.py` + `phaseB5_*` | k=15 ve iki-aşamalı model karşılaştırması içeriyor, ikisi de kapsam dışı |
| Faz raporları | `phase_A_report.md`, `phase_B_report.md`, `phase_6_report.md` | Yukarıdakilerin belge karşılığı (kopyalandı, orijinalleri `docs/`'ta da duruyor — silinmedi) |
| Makale (önceki tam sürüm) | `paper.md` → `archive/paper/paper_v2_full_with_gap_analysis.md` | Kapsam dışı bölümler (III.G, III.H, IV.F, IV.G ve Tartışma'nın büyük kısmı) içeriyor; kopyalandı, hiçbir emek kaybolmadı |

**Not — `Min` vaka analizi hakkında:** `21_gapA_min_paradox.py` teknik olarak "Faz A" altında üretildi
ama İÇERİĞİ (SHAP dependence plot ile bir özniteliğin near-constant görünümünün
aslında kategorik-benzeri gerçek bir sinyal taşıdığını göstermek) kapsam-içi
madde 9'un ("kazanan modelin açıklanması") doğal bir parçası olabilir. Şimdilik
ARŞİVLEDİM (katı kural: "Faz A/B kavramlarının TAMAMI") ama eğer isterseniz bu
BULGUYU (Faz A çerçevesini anmadan, sade bir SHAP dependence-plot yorumu olarak)
Faz 2.4'ün SHAP/LIME bölümüne geri getirebilirim.

**`archive/` içine taşıma yöntemi:** `src/`, `results/tables/`, `results/figures/`,
`results/models/` içindekiler **taşındı** (mv, orijinal konumda kopya YOK).
`docs/*.md` ve `paper.md` ise **kopyalandı** (orijinalleri de yerinde duruyor) —
bunlar çalışma geçmişinin bir parçası olduğu için erişimi tamamen kesmek
istemedim; isterseniz bunları da taşıyıp orijinal konumdan kaldırabilirim.

## 2. Eksik Liste (Faz 2'de üretilecek)

| # | Eksik | Neden gerekli | Nereden üretilecek |
|---|---|---|---|
| 2.1 | Test setinde 1000-örneklemli bootstrap GA (her model F1 için [alt,üst]) + kazanan-ikinci farkı için eşleştirilmiş bootstrap GA | Kural 4 (ZORUNLU): CV std eğitim varyansını ölçer, test farkının belirsizliğini ölçmez | Yeni script, test.csv üzerinde (Faz 3) |
| 2.2 | İlk 3-4 modelin (LightGBM, XGBoost, CatBoost, [RandomForest?]) EŞİT bütçeli (≥40 deneme) VE **3-katlı CV** ile yeniden aranması — mevcut Optuna denemesi (`archive/`'a taşındı) tek-bölünme kullanmıştı ve 41 (kapsam dışı) öznitelik kümesindeydi | Kural adalet gereği; mevcut arama yanlış öznitelik kümesinde ve yetersiz doğrulamayla yapılmıştı | Yeni script, 39 öznitelik, train üzerinde 3-katlı CV |
| 2.3 | Hata analizi tablosuna Cliff's delta + Wasserstein-1 mesafesi eklenmesi (TP/FN/TN/FP grupları için, medyanın yanına) | Medyan near-constant/ayrık özniteliklerde (ör. `Min`) bilgi taşımıyor | `10_error_analysis.py` güncellemesi |
| 2.4 | SHAP ve LIME'ın AYNI örneklem büyüklüğünde karşılaştırılması + LIME kararlılık ölçümü | Mevcut karşılaştırma SHAP=5000 vs LIME=300 (farklı N) | `09_explainability.py` güncellemesi; kararlılık için `phaseB4_stability_summary.csv` yeniden kullanılabilir (bkz. 1.2) |
| 2.5 | Sayısal tutarsızlık düzeltmesi | Aşağıdaki Bölüm 3'e bakınız | — |

## 3. Tutarsızlık Kontrolü

Mevcut `paper.md`'deki (arşivlenen v2 sürümü) sayılar kaynak CSV'lerle çapraz
kontrol edildi:

| Büyüklük | Makalede geçen değer(ler) | Kaynak | Durum |
|---|---|---|---|
| Split boyutları | train=942.034, val=201.865, test=201.865, %78,12/%21,88 | `phase1_split_summary.csv` | ✅ Tutarlı |
| Model F1 (6 model, 5-konfig) | LR=0,5696, RF=0,9173, XGB=0,9197, LightGBM=0,9218, CatBoost=0,9159, MLP=0,9080 | `phase4_model_comparison.csv` | ✅ Tutarlı |
| 5-katlı CV | LightGBM=0,9201±0,0006 (en iyi) | `phase4_cv_results.csv` | ✅ Tutarlı |
| Öznitelik mühendisliği (1. tur) | 6 aday, 3 kabul, final küme 39 öznitelik | `phase2_acceptance_summary.csv`, `phase2_ablation_results.csv` | ✅ Tutarlı |
| Split-örtüşme oranı | Bölüm IV-A'da %0,69 ("benzersiz hash" bazlı), Bölüm IV-H'de %2,36 ("gerçek satır-düzeyi") | `phase1_leakage_row_overlap.csv` (0,0069) ve `phase7_dedup_sensitivity.csv` (4764/201865=0,0236) | ⚠️ İKİ FARKLI ölçüm yöntemi, önceki makalede AÇIKLANMIŞTI ama tek bir tutarlı sayıya İNDİRİLMEMİŞTİ — Faz 2.5'te TEK bir birincil sayı (satır-düzeyi, %2,36) seçilip diğeri sadece metodolojik bir ayrıntı olarak anılacak |
| **Optuna vs elle-seçilmiş LightGBM F1'in 4 haneye kadar AYNI çıkması** (0,9218=0,9218) | Elle-seçilmiş: `num_leaves=127, lr=0.05, n_est=400` (39 öznitelik); Optuna: `num_leaves=109, lr=0.034, n_est=531, +5 ek regularizasyon parametresi` (41 öznitelik, FARKLI ölçekleyici) | `phase4_model_comparison.csv`, (arşivlenen) `phaseB3_optuna_results.csv` | 🔍 **İNCELENDİ:** Bu bir HATA/kopyalama değil — parametreler ve öznitelik kümesi TAMAMEN farklı, sadece validation F1'i tesadüfen aynı 4 haneye yuvarlanıyor. Bu, modelin bu görev için geniş bir konfigürasyon aralığında ~0,922 civarında bir performans platosuna sahip olduğunu düşündürüyor. **Ancak bu eski arama zaten kapsam dışı (41 öznitelik, tek-bölünme) olduğu için yeni Faz 2.2 araması (39 öznitelik, 3-katlı CV) bu karşılaştırmayı baştan, doğru koşullarda üretecek.** |
| Final öznitelik sayısı | Metinde tutarlı şekilde "39" (her iki tur da reddedildi) | `phase2_ablation_results.csv`, (arşivlenen) `phaseB2a_ablation_results.csv` | ✅ Tutarlı (39) — YENİ kapsamda zaten sadece 1. tur var, tutarlılık daha da netleşti |
| Karar eşiği | Bölüm IV-C'de 0,4417 (ön-değerlendirme LightGBM), Bölüm IV-D'de 0,463 (final LightGBM) | `phase3_threshold_selection.csv`, `phase4_model_comparison.csv` | ⚠️ Önceki makalede AÇIKLANMIŞTI ("hangi eşik hangi model") ama bu netlik Faz 7'nin yeni yazımında YİNE aynı açıklıkla korunacak |

## 4. Sonuç

Kapsam daraltma tamamlandı; 17 script + ~70 sonuç dosyası + 3 rapor + eski
makale sürümü arşive taşındı/kopyalandı. 5 eksik analiz belirlendi (Faz 2).
2 tartışmalı dosya grubu için kararınızı bekliyorum (Bölüm 1.2). 1 sayısal
tutarsızlık (split-örtüşme oranı) tespit edildi ve Faz 2.5'te tekilleştirilecek;
"aynı 4 hanede eşleşen F1" durumu incelendi ve hata OLMADIĞI, zaten kapsam dışı
bir aramadan kaynaklandığı doğrulandı.

**DUR VE SOR:** Faz 2'ye geçmeden önce (a) Bölüm 1.2'deki 2 soruyu yanıtlar mısınız,
(b) bu kapsam/arşivleme kararlarını onaylıyor musunuz?

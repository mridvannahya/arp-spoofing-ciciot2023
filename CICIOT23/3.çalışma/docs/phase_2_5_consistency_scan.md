# Faz 2.5 — Geniş Tutarsızlık Taraması (kontrol raporu)

*(Faz 1'in ilk tutarsızlık kontrolünden [phase_1_scope_report.md Bölüm 3]
DAHA GENİŞ bir tarama: bu kez `results/tables/` altındaki TÜM CSV'ler
birbirleriyle ve `docs/decisions.md`'deki iddialarla çapraz kontrol edildi.
Hesaplama GEREKTİRMEDİ — sadece mevcut dosyaların okunup karşılaştırılması.)*

## 1. Yöntem

Her model/metrik için AYNI sayının farklı aşamalarda (tek-bölünme validation
→ 5-katlı CV → bootstrap test → Faz 2.2 yeniden-arama) NASIL DEĞİŞTİĞİ
izlendi; beklenen küçük/doğal sapmalar dışında bir ÇELİŞKİ arandı.

## 2. Bulgular — TUTARLI (yeni bir sorun YOK)

| Kontrol | Kaynak dosyalar | Sonuç |
|---|---|---|
| LightGBM F1 zinciri: 0,9218 (tek-bölünme val) → 0,9201±0,0006 (5-katlı CV) → 0,9210 (bootstrap test) → 0,9214 (Faz 2.2, 3-katlı CV+Optuna) | `phase4_model_comparison.csv`, `phase4_cv_results.csv`, `phase2_1_bootstrap_ci_per_model.csv`, `phase2_2_LightGBM_all_trials.csv` | ✅ Hepsi aynı büyüklük mertebesinde (±0,002 içinde), yön ve sıralama TUTARLI |
| XGBoost/CatBoost için aynı zincir | aynı dosyalar | ✅ Tutarlı |
| LightGBM test confusion matrix (TP=39.098 TN=156.059 FP=1.638 FN=5.070) | `phase7_final_results.csv` (ESKİ, tam-kapsam çalışması) vs `phase2_1b_confusion_counts.csv` (YENİ, Faz 2.1) | ✅ BİREBİR AYNI — aynı model+eşik+test seti iki farklı oturumda AYNI sonucu veriyor, Altın Kural #6 (mevcut doğru sonuçları yeniden hesaplama) ihlali YOK |
| İkili alt-küme satır sayısı: 1.345.764 | `phase1_kaynak_kunyesi.csv` (Faz 0/1 kaydı) vs bu oturumdaki `train+val+test` birleşimi (`13_duplicate_rate_breakdown.py`) | ✅ BİREBİR AYNI |
| Ham dosya satır sayısı: 45.019.243 (kayıt) − 679 (bozuk, atılan) = 45.018.564 | `phase1_kaynak_kunyesi.csv` vs bu oturumdaki `14_raw_dataset_duplicate_by_category.py` çıktısı ("Toplam işlenen satır: 45.018.564") | ✅ BİREBİR AYNI (679 farkı TAM OLARAK `bozuk_satir` sütunuyla açıklanıyor) |
| Sınıf dengesizliği kararı (decisions.md #31): yok F1=0,9203 / class_weight F1=0,9111 (FPR ~3× arttı) / SMOTE F1=0,9187 | `phase3_imbalance_comparison_lgbm.csv` | ✅ Tam eşleşme |
| Öznitelik kabul özeti: 6 aday, 3 kabul (size_cv, ttl_deviation, size_range_ratio) | `phase2_acceptance_summary.csv` vs decisions.md #28 | ✅ Tam eşleşme |
| Eşik farkı (0,4417 Faz 3 ön-değerlendirme vs 0,4633 Faz 4 final LightGBM) | `phase3_threshold_selection.csv` vs `phase4_model_comparison.csv` | ✅ ÇELİŞKİ DEĞİL — iki FARKLI modelin (Faz 3'ün ön-LightGBM'i vs Faz 4'ün hiperparametre-ayarlı final LightGBM'i) kendi F1-optimal eşiği; Faz 7'de İKİSİ DE hangi modele ait olduğu AÇIKÇA belirtilerek yazılacak |

## 3. Bulgular — DAHA ÖNCE ÇÖZÜLMÜŞ (bu taramada TEKRAR DOĞRULANDI)

- Split-örtüşme %0,69 vs %2,36 → Faz 2.5'te %2,36 birincil olarak benimsendi (bkz. decisions.md).
- Optuna vs elle-seçilmiş LightGBM'in 4 haneye kadar aynı F1'i → gerçek plato, hata değil (Faz 1 raporunda incelendi; Faz 2.2 şimdi DOĞRU koşullarda [39 öznitelik, 3-katlı CV] bu karşılaştırmayı baştan üretti: yeni en iyi CV F1=0,9214, eskisinden [0,9201, 5-katlı] farklı ama aynı mertebede).

## 4. Ev İdaresi (housekeeping) — bu taramada yapılan TEK aksiyon

Aşağıdaki dosyalar artık KAPSAM DIŞI/SÜPERSEDE edilmiş durumda olduğu için
`results/tables/` içinden `archive/results/tables/` içine TAŞINDI (mv,
silinmedi):

- `phaseB4_kernelshap_importance.csv`, `phaseB4_kernelshap.log`,
  `phaseB4_triple_comparison.csv`, `phaseB4_triple_overlap.csv` —
  KernelSHAP kullanıcı kararıyla (Faz 1 onayı, madde 3) **tamamen kapsam
  dışı bırakıldı**; bu dosyalar sonuçlarını içeriyordu.
- `phaseB4_lime_importance_2000.csv`, `phaseB4_lime_stability.csv`,
  `phaseB4_lime_robust.log`, `phaseB4_stability_summary.csv` — LIME
  kararlılık ölçümü kullanıcı kararıyla (Faz 1 onayı, madde 2) **YENİDEN
  ÜRETİLDİ** (bkz. `phase2_4_lime_stability_summary.csv`, N=1000 birleşik
  örneklem); eski N=2000 sonuçları artık SÜPERSEDE edilmiş durumda.

**Bilinçli olarak ARŞİVLENMEYEN (hâlâ referans değeri taşıyan) dosyalar:**
`phase5_shap_importance.csv`, `phase5_lime_importance.csv`,
`phase5_rank_overlap.csv`, `phase5_error_analysis.csv`,
`phase4_model_comparison.csv`, `phase4_cv_results.csv`,
`phase7_final_results.csv` — bunlar Faz 2.2/2.3/2.4'ün "eski vs yeni"
karşılaştırma anlatısında AKTİF olarak kullanılıyor (kod içinde de
okunuyor); Faz 7'de SADECE ilgili YENİ (phase2_*) sayılar makale gövdesine
girecek, eskiler sadece "önceki tek-bölünme/tek-N yaklaşımıyla kıyaslandığında"
notunda anılacak.

**Not:** `phase7_final_results.csv` içindeki `LightGBM_k15` satırları
(öznitelik konsensüsü k=15) KAPSAM DIŞIDIR — Faz 7'de bu dosyadan SADECE
`LightGBM_baseline_39f` satırları alınacak, `k15` satırları asla
alıntılanmayacak (dosya arşivlenmedi çünkü baseline satırı hâlâ geçerli/
gerekli, ama karışıklığı önlemek için bu not buraya düşüldü).

## 5. Sonuç

Bu geniş taramada **yeni bir sayısal tutarsızlık BULUNMADI**. Mevcut boru
hattı (Faz 0-4 + Faz 2.1-2.5) numaraları birbiriyle ve `decisions.md`
kayıtlarıyla tutarlı. Tek aksiyon, artık kapsam dışı/süpersede olan 8
dosyanın arşivlenmesiydi.

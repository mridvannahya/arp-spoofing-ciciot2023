# Ek A (Appendix A) — Derlenmiş Karar Kaydı (taslak, Faz 7'de İngilizceye çevrilecek)

*(Bu belge `docs/decisions.md`'nin YENİ, daraltılmış kapsama göre FİLTRELENMİŞ
ve PİPELİNE SIRASINA göre YENİDEN DÜZENLENMİŞ halidir. "Faz N" etiketleri
proje-yönetimi artefaktıdır, makalede KULLANILMAYACAK — burada sadece
kaynak izlenebilirliği için parantez içinde tutuluyor. İçerik `decisions.md`
ile TUTARLI olmalıdır; herhangi bir çelişkide `decisions.md` BİRİNCİL
kaynaktır.)*

*(GÜNCELLEME: RandomForest araması tamamlandı — A.7 aşağıda TAM.)*

---

## A.1 — Veri Sağlama ve Kaynak (eski Faz 0)

| Karar | Alternatifler | Gerekçe | Kanıt |
|---|---|---|---|
| Önceki çalışmanın çıktıları silindi, çalışma sıfırdan kuruldu | Eski kodu korumak; ayrı repo | Kullanıcı talebi; literatür PDF'leri hesaplama çıktısı olmadığı için korundu | Kullanıcı onayı |
| Ham veri seti (`CIC2023_FULL_MERGED.csv`, 8,9 GB, SHA-256 doğrulanmış) `data/raw/`'a taşındı, hiç değiştirilmedi | Kopyalamak | Aynı diskte `mv` anlık; salt-referans erişim | `phase1_kaynak_kunyesi.csv` |
| Train/test/validation ayrımının biz tarafından yapılması gerektiği tespit edildi | Sağlayıcı ayrımını aramak | Dosya tek parça, önceden ayrılmış alt-dosya yok | Satır sayımı |

## A.2 — İkili Alt-Küme ve Veri Temizliği (eski Faz 1)

| Karar | Alternatifler | Gerekçe | Kanıt |
|---|---|---|---|
| İkili alt-küme (BENIGN + MITM-ArpSpoofing) %70/%15/%15 stratified ayrıldı (random_state=42) | 80/10/10, 60/20/20 | Test seti tek-kullanımlık; %15 (~202K) yeterli; train payı büyük olması CV gücünü artırır | `phase1_split_summary.csv` |
| Bozuk/eksik satır tanımı genişletildi: HERHANGİ bir sütunda eksik değer taşıyan 679 satır (ilk taramada sadece etiket boşluğu bakılmıştı) atıldı | Sadece etiket sütununu kontrol etmek | İlk taramanın kaçırdığı NaN'lar sessiz hataya yol açabilirdi | `phase1_prepare_data.log` |
| `Number` özniteliğinin Mutual Information sıralamasına GÜVENİLMEDİ (MI=0,141 ama Cliff's delta=0,000, tek-öznitelik AUC=0,500) | MI sıralamasını olduğu gibi kabul etmek | %99,95 sabit; 3 yöntemden 2'si sıfır sinyal gösteriyor; k-NN MI tahmincisi düşük-kardinalitede kararsız (Faz 4 Bölüm 11'de MI≤H(X) eşitsizliğiyle de gerekçelendirildi) | `phase1_class_separation_map.csv` |
| Eski çalışmadaki `IAT` bimodal artefaktı (166M gibi anlamsız değerler) TEKRARLANMADI | — | Yeni kaynak farklı/daha temiz | `phase1_iat_bimodal_check.csv` |

## A.3 — Öznitelik Mühendisliği (eski Faz 2)

| Karar | Alternatifler | Gerekçe | Kanıt |
|---|---|---|---|
| "Zaman-penceresi proxy" öznitelikleri HİÇ denenmedi | Aynı fikri uygulamak | Satır sırası zamansal anlam taşımıyor (dosya interleave/karıştırılmış) | Awk kontrolü |
| 6 aday öznitelik ön-test edildi (\|δ\|≥0,15, MI≥0,01, max\|ρ\|<0,95, sabit-oran<0,90); 3 kabul (`size_cv`, `ttl_deviation`, `size_range_ratio`), 3 elendi | Tüm 6'sını ablation'a sokmak | Elenenler eşiği geçemedi VEYA mevcut özniteliğin neredeyse kopyasıydı | `phase2_candidate_features.csv` |
| 3 kabul edilen öznitelik LightGBM ablation'ında ölçülebilir fayda SAĞLAMADI (ΔF1=+0,0001) — final kümeye EKLENMEDİ, 39 öznitelikte kalındı | Yine de eklemek | Occam's razor; LightGBM zaten korelasyonlu özniteliklerden aynı bilgiyi çıkarabiliyor | `phase2_ablation_results.csv` |

## A.4 — Ön İşleme Kararları (eski Faz 3)

| Karar | Alternatifler | Gerekçe | Kanıt |
|---|---|---|---|
| **Ölçekleme: RobustScaler** | StandardScaler, ölçeksiz | Ağır çarpık/aykırı-değerli sütunlar (Rate, Variance) için teorik üstünlük; ampirik fark ihmal edilebilir ama TÜM modellere zarar vermiyor | `phase3_scaling_comparison_lr.csv` |
| **Dengesizlik: HİÇBİR strateji uygulanmadı** (ne SMOTE ne class_weight) | SMOTE, class_weight='balanced' | 3-yönlü kıyaslamada "yok" en iyi F1'i verdi (0,9203); class_weight FPR'ı ~3× artırdı | `phase3_imbalance_comparison_lgbm.csv` |
| **Karar eşiği: 0,4417** (ön-değerlendirme LightGBM, F1-optimal) | Varsayılan 0,5 | `precision_recall_curve` ile SADECE validation'da arandı | `phase3_threshold_selection.csv` |
| **Birincil metrik: F1 + PR-AUC** (Accuracy YANILTICI) | Accuracy | Naif "hep Benign" Accuracy=%78,12 ama F1=0,0000 | `phase3_naive_baseline.csv` |

## A.5 — Model Karşılaştırması (eski Faz 4)

| Karar | Alternatifler | Gerekçe | Kanıt |
|---|---|---|---|
| 6 model (LR/RF/XGBoost/LightGBM/CatBoost/MLP), EŞİT bütçe (5 el-seçilmiş HP konfigürasyonu) ile karşılaştırıldı | Büyük otomatik arama | Hesaplama maliyeti (6 model × yüksek deneme, MLP 70-457s/config); adillik EŞİT SAYIDA deneme ile korundu | `phase4_model_comparison.log` |
| **LightGBM en iyi F1'i verdi (0,9218)**; RF rekabetçi ama 1,29 GB/38,6ms gecikme; LR en düşük (0,5696) | — | Doğrusal olmayan sınır; ağaç/boosting yöntemleri MLP'yi de geçiyor | `phase4_model_comparison.csv` |
| **5-katlı CV, tek-bölünme sıralamasını TAMAMEN doğruladı** (LightGBM 0,9201±0,0006 en düşük std) | — | Sıralama tek bölünmenin tesadüfü değil | `phase4_cv_results.csv` |
| **LightGBM final model seçildi** (XGBoost'a çok yakın ama F1/ROC-AUC/PR-AUC'de üstün, CV'de en kararlı) | XGBoost'u seçmek | Bkz. A.7 (bootstrap GA bu seçimi DOĞRULADI) | `phase4_model_comparison.csv`, `phase4_cv_results.csv` |

## A.6 — Test Seti Bootstrap Doğrulaması (YENİ, Faz 2.1)

| Karar | Alternatifler | Gerekçe | Kanıt |
|---|---|---|---|
| Test setinde 1000 eşleştirilmiş bootstrap yeniden örneklemesi: **LightGBM F1=0,9210 [%95 GA 0,9192-0,9229] vs XGBoost F1=0,9190 [0,9172-0,9208]; fark GA=[+0,0013,+0,0028] SIFIRI DIŞLIYOR** | CV std'sini yeterli belirsizlik ölçütü saymak | CV std EĞİTİM varyansını, bootstrap GA test-DEĞERLENDİRME belirsizliğini ölçer — farklı sorular | `phase2_1_bootstrap_ci_per_model.csv` |
| İstatistiksel anlamlılık ≠ pratik önem: net kazanç 174 satır/201.865 (%0,086); LightGBM 82 az saldırı kaçırıyor, 92 az yanlış alarm veriyor | Sadece F1 GA'sını raporlamak | Büyük n küçük farkları bile "anlamlı" gösterebilir; ikisi AYRI raporlanmalı | `phase2_1b_confusion_counts.csv` |

## A.7 — Hiperparametre Arama Adaleti (YENİ, Faz 2.2) — TAMAMLANDI

| Model | Aranan/sabit param. | CV F1 (arama) | Val F1 (tam veri) | Üst-10 aralık (maks−min) | Arama süresi |
|---|---|---|---|---|---|
| LightGBM | 9/2 | 0,9214 | 0,9240 | 0,0007 | 884s |
| XGBoost | 8/3 | 0,9202 | 0,9225 | 0,0002 | 957s |
| CatBoost | 8/2 | 0,9187 | 0,9211 | 0,0016 | 2405s |
| RandomForest | 8/3 | 0,9117 | 0,9139 | 0,0166 | **8478s** (~2,35 saat — RF'nin kaynak-maliyeti dezavantajı HP aramasında da doğrulandı) |

**Sıralama kıyası (eski tek-bölünme el-seçimi vs yeni 3-katlı+40-deneme
arama):** KAZANAN DEĞİŞMEDİ — LightGBM üç farklı değerlendirme protokolünde
de (tek-bölünme el-seçimi, 5-katlı CV el-seçimi, 3-katlı+Optuna arama)
1. sırada kaldı. CatBoost ve RandomForest yer değiştirdi (eski sıra 4/3 →
yeni sıra 3/4) ama bu ikisi zaten yarışın gerisinde, ana iddiayı etkilemiyor.

**PLATO ANALİZİ (iç varyasyon vs modeller-arası fark):**
- **XGBoost:** iç varyasyonu (0,0002) LightGBM farkının (0,0012) **%17'si**
  — yani fark, XGBoost'un kendi arama-içi gürültüsünün ~6 KATI büyük. Bu,
  LightGBM-XGBoost farkının arama gürültüsüyle AÇIKLANAMAYACAK kadar
  sistematik olduğunu gösterir — bootstrap GA'nın (Faz 2.1, sıfırı dışlayan
  fark) BAĞIMSIZ bir doğrulaması.
- **CatBoost:** iç varyasyonu (0,0016) farkın (0,0027) **%59'u** — fark
  hâlâ iç varyasyondan büyük ama daha az keskin ayrışmış.
- **RandomForest:** iç varyasyonu (0,0166) farktan (0,0097) **BÜYÜK**
  (oran=1,71) — RF'nin kendi hiperparametre-duyarlılığı, LightGBM'e olan
  farkından bile geniş. **Ama** RF'nin üst-10 aralığındaki EN İYİ değeri
  (0,9117) bile LightGBM'in üst-10 aralığındaki EN KÖTÜ değerinden
  (0,9207) düşük kalıyor — yani ARALIKLAR ÇAKIŞMIYOR. Doğru okuma: "RF
  hiperparametre seçimine LightGBM'den çok daha duyarlı, ama bu duyarlılık
  bile onu LightGBM'in menziline sokmuyor" — dürüst, nüanslı bir bulgu,
  basit "plato" anlatısına indirgenmemeli.

**İKİ AYAKLI SEÇİM (F1 + ikincil kriterler, TAM veri yeniden-eğitimi):**
LightGBM hem en yüksek F1'i (0,9240) VERİYOR hem de en HIZLI eğitiliyor
(7,06s — 4 model arasında en hızlısı) hem de rekabetçi boyutta (6,245MB,
XGBoost'a çok yakın). RandomForest her üç eksende de (F1, hız, boyut) en
kötüsü (0,9139 F1, 173,62s eğitim, 18,621MB). Bu, "LightGBM hem F1
bakımından ayırt edilebilir biçimde en yüksek değeri vermekte, hem de
eğitim süresi ve model boyutu bakımından avantajlıdır" cümlesinin artık
TAM veriyle kurulabildiği anlamına gelir.

Arama uzayı parite tablosu: `phase2_2_search_space_definition.csv`. Tam
sonuç: `phase2_2_final_hp_table.csv`, `phase2_2_plateau_analysis.csv`.

## A.8 — Hata Analizi (YENİ, Faz 2.3; eski Faz 5 satırı SÜPERSEDE edildi)

| Karar | Alternatifler | Gerekçe | Kanıt |
|---|---|---|---|
| *(Süpersede/öncül)* `Time_To_Live`'de "sınırda akış" örüntüsü göz kararı medyanla ilk tespit edildi (FN→TN'ye, FP→TP'ye yakın) | — | Bu bulgu A.8'in ikinci satırında RİGORÖZ olarak doğrulandı | `phase5_error_analysis.csv` |
| Hata analizi Cliff's delta + Wasserstein-1 ile genişletildi: `Min`'in 4 grup medyanı BİREBİR AYNI ama delta FP-vs-TN'de küçük-etki gösteriyor (medyan bunu gizlemiş); `IAT`'de FN-vs-TP delta=+0,616 BÜYÜK etki (en güçlü yeni bulgu); TTL "sınırda akış" hipotezi rigorözce doğrulandı (FN-TN delta=0,002 ihmal edilebilir, FP-TP delta=-0,103 ihmal edilebilir) | Sadece medyan tablosunu bırakmak | Medyan tek sıra istatistiği; delta+W1 TÜM dağılımı karşılaştırır | `phase2_3_error_analysis_delta_wasserstein.csv` |

## A.9 — Açıklanabilirlik (YENİ, Faz 2.4; eski Faz 5 satırı SÜPERSEDE edildi)

| Karar | Alternatifler | Gerekçe | Kanıt |
|---|---|---|---|
| *(Süpersede/öncül, FARKLI N)* SHAP(5000)-LIME(300) karşılaştırması: LIME SHAP/Gain'den belirgin ayrıştı (τ≈0,07); kök neden `SSH`'ın neredeyse-sabit oluşu | — | Bu bulgu farklı-N artefaktı OLMADIĞI A.9'un ikinci satırında doğrulandı | `phase5_rank_overlap.csv` |
| SHAP+LIME AYNI N=1000 örneklemde tekrarlandı: SONUÇ AYNEN tekrarlandı (τ=0,0688, Jaccard=0,1765 — eskiyle neredeyse özdeş) → örneklem-büyüklüğü artefaktı DEĞİL, gerçek yöntemsel fark. LIME kararlılığı (20 seed×30 örnek): Jaccard=0,3552±0,0461 (arşivlenmiş ölçümle TUTARLI) | Farklı N'lerde bırakmak | Adil karşılaştırma için AYNI satırlar şart | `phase2_4_rank_overlap_unified.csv`, `phase2_4_lime_stability_summary.csv` |

## A.10 — Sayısal Tutarlılık Düzeltmeleri (YENİ, Faz 2.5)

| Karar | Alternatifler | Gerekçe | Kanıt |
|---|---|---|---|
| Split-örtüşme için TEK birincil sayı: **%2,36** (satır-düzeyi, çoklukla); %0,69 (hatalı set-kesişimi) sadece dipnotta | İki sayıyı eşit ağırlıkla bırakmak | %0,69 tekrarlanan satırları TEKİL sayan yapısal bir küçümsemeydi | `phase1_leakage_row_overlap.csv`, `phase7_dedup_sensitivity.csv` |
| [Literatürdeki bir CICIoT2023 çalışmasının %53+ tekrar oranıyla bizim %2,36'mız arasındaki fark SALDIRI TÜRÜ BİLEŞİMİNDEN kaynaklandığı KANITLANDI: DDoS %65,18, DoS %48,71 (verinin %89'u) vs bizim sınıfımız ARP %8,98, Benign %0,47 | Soruyu yanıtsız bırakmak | Ham 45M satırlık dosyanın TAMAMI kategori bazında tarandı | `phase2_5_raw_dataset_duplicate_by_category.csv` |
| Sınıflar-arası çapraz-tekrar (aynı öznitelik, FARKLI etiket) %1,60 (21.573 satır) — potansiyel etiket belirsizliği AÇIKÇA raporlanıyor | Gizlemek/görmezden gelmek | Altın Kural #9 (olumsuz sonuç gizlenmez) | `phase2_5_duplicate_rate_breakdown.csv` |

## A.11 — Şeffaflık ve Test Seti Bütünlüğü (eski Faz 7, filtrelenmiş)

| Karar | Alternatifler | Gerekçe | Kanıt |
|---|---|---|---|
| Test setine kod tabanında (grep) hiçbir önceki fazın erişmediği doğrulandı; kullanılmayan bir ölçekli test değişkeni temizlendi | Sessizce bırakmak | "Test'e dokunulmadı" iddiasının kanıtlanabilir olması | Grep çıktısı |
| Final test sonuçları validation'la neredeyse özdeş (baseline F1 test=0,9210 vs val=0,9218, Δ=-0,0008) — aşırı uyum işareti YOK | — | Tüm kararların (ölçekleme, eşik, model seçimi) SADECE validation'a dayandırılması işe yaradı | `phase7_final_results.csv` (SADECE `LightGBM_baseline_39f` satırları — `k15` satırları kapsam dışı) |

---

## Gelecek Çalışma Notu (kapsam dışı bırakılan analizler için TEK paragraf)

Bu çalışmanın erken aşamalarında, boşluk/tavan analizi (irreducible error,
oracle üst sınırı), ensemble çeşitlilik analizi (Q-statistic), hata
öğrenilebilirliği (meta-sınıflandırıcı), öğrenme eğrisi, model kalibrasyonu,
SHAP etkileşim matrisi, öznitelik konsensüsü (Borda/k-taraması), iki-aşamalı
mimari (risk modeli + uzman sınıflandırıcı) ve diğer 32 saldırı sınıfına
genelleme testi gibi genişletilmiş analizler de yürütülmüştür. Bu
analizler, çalışmanın nihai tezinin (gerekçelendirilmiş model seçim
protokolü + iki bağımsız açıklanabilirlik yöntemiyle kazananın analizi)
kapsamı dışında kaldığı için makale gövdesine dahil edilmemiş, ancak kod ve
sonuçları (bkz. `archive/`) korunmuştur; gelecekteki çalışmalar için bir
temel oluşturmaktadırlar.

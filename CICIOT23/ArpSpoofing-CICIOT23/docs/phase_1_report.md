# Faz 1 Raporu — Veri Denetimi ve Keşifsel Analiz (EDA)

**Kapsam kararı:** Aşağıdaki tüm analizler (öznitelik künyesi, artefakt taraması,
ayrışma haritası, korelasyon, görseller) **SADECE `train.csv`** üzerinde
hesaplanmıştır (Altın Kural #3). `validation.csv` ve `test.csv` sadece (a) split
özet tablosunda sınıf dağılımını doğrulamak ve (b) sızıntı taramasında satır
örtüşmesini ölçmek için kullanılmıştır — içerikleri başka hiçbir analize girmedi.

## 1. Veri Hazırlama Özeti (bkz. `src/01_prepare_data.py`)

| Adım | Sonuç |
|---|---|
| Ham dosya | `CIC2023_FULL_MERGED.csv`, sha256=`0306261f...` (tam hash: `data/raw/CIC2023_FULL_MERGED.csv.sha256`) |
| Taranan satır | 45.019.243 |
| Bozuk/eksik satır (atıldı) | 679 (herhangi bir sütunda NaN — Faz 0'daki kaba tahmin olan 9'dan daha kapsamlı bir tarama sonucu, bkz. `docs/decisions.md`) |
| İkili alt-küme (Benign+ARP) | 1.345.764 satır (BENIGN=1.051.313, MITM-ARPSPOOFING=294.451) |
| Split | %70/%15/%15 train/val/test, stratified, `random_state=42` — train=942.034, val=201.865, test=201.865, üçünde de sınıf oranı %78.12/%21.88 (bkz. `results/tables/phase1_split_summary.csv`) |

## 2. Öznitelik Künyesi

39 sayısal öznitelik profillendi (`results/tables/phase1_feature_profile.csv`).
**Hiçbir sütunda eksik (NaN) veya sonsuz değer bulunmadı** (679 bozuk satır zaten
elenmişti — bu, filtrenin doğru çalıştığının bağımsız bir teyidi).

Dikkat çeken uç noktalar:
- `Rate`: 0.0002 – 3.145.728 arası, 331.278 tekil değer — çok geniş dinamik aralık.
- `Variance`: maks 135.848.458 — büyük ölçekli ama (eski çalışmadaki IAT'in aksine)
  bimodal bir artefakt yapısı GÖSTERMİYOR (bkz. §3).
- `Number`: 2–10 arası ama %99.95'i tam olarak 10.0 (bkz. §3, §5 — MI uyarısı).

## 3. Artefakt Taraması

**12 sabit/neredeyse-sabit öznitelik** bulundu (tekil değer<5 VEYA baskın değer
oranı>%95): `Protocol Type`, `rst_flag_number`, `ece_flag_number`,
`cwr_flag_number`, `rst_count`, `Telnet`, `SMTP`, `SSH`, `IRC`, `DHCP`, `IGMP`,
`Number` (tam tablo: `results/tables/phase1_artefact_scan.csv`).

`Telnet` ve `SMTP` **tamamen sabit (tek değer=0)** — hem Benign hem ARP'ta hiçbir
satırda gözlenmemiş. Bunlar hiçbir bilgi taşımaz; Faz 3'te ön işleme kararı
verilirken (drop/keep) bu bulgu referans alınacak.

**IAT bimodal artefakt kontrolü (eski çalışmayla karşılaştırma):** Önceki
çalışmada `IAT` sütunu, sınıftan bağımsız sabit bir oranda (~%50) fiziksel olarak
anlamsız derecede büyük (166 milyon civarı) bir bant içeriyordu — bir flow-çıkarım
artefaktı olarak yorumlanmıştı. **Bu yeni veri setinde aynı kontrol tekrarlandı ve
artefakt BULUNMADI**: `IAT` min=3.8e-7, medyan=0.005, maks=5328 — makul bir zaman
ölçeğinde, "büyük IAT" bandına düşen satır oranı Benign'de %0.00, ARP'ta sadece
%0.02 (bkz. `results/tables/phase1_iat_bimodal_check.csv`). **Sonuç: bu veri
kaynağı, önceki çalışmada kullanılan sürümden farklı/daha temiz bir IAT hesaplama
mantığına sahip görünüyor** — bu, makalede önceki çalışmayla doğrudan sayısal
kıyaslama yapılmayacağı kararını daha da güçlendiriyor.

## 4. Sızıntı Taraması

- **Tek-öznitelik AUC:** 39 özniteliğin HİÇBİRİ tek başına AUC>0.99 vermiyor (en
  yüksek: `IAT` 0.722, `Rate` 0.718 — bkz. `results/tables/phase1_single_feature_auc.csv`).
  Şüpheli/bedava bir ayırt edici sinyal (olası etiket sızıntısı işareti) YOK.
- **Split'ler arası tam-satır örtüşmesi** (sadece öznitelik sütunları hash'lenerek):
  train-test %0.69 (1.388 satır), train-val %0.67 (1.355 satır), val-test %0.36
  (723 satır) (bkz. `results/tables/phase1_leakage_row_overlap.csv`). Üç split
  arasında oranın simetrik ve küçük olması, bunun split algoritmasından değil
  ham veride zaten var olan gerçek yinelenen flow-istatistiklerinden
  kaynaklandığını düşündürüyor (aynı örüntü önceki çalışmada da gözlenmişti — orada
  %4.84 idi). Faz 4'te dedup-duyarlılık kontrolüyle bu oranın sonuçları şişirip
  şişirmediği test edilecek.

## 5. Sınıf-Bazlı Ayrışma Haritası (Cliff's Delta + Mutual Information)

Tam tablo: `results/tables/phase1_class_separation_map.csv`. En ayırt edici 5
öznitelik (|Cliff's delta| sıralı): **IAT (0.444), Rate (−0.436), Time_To_Live
(0.221), Protocol Type (−0.166), Std/Variance (0.151)**.

**⚠️ MI güvenilirlik uyarısı — `Number`:** `Number` özniteliği MI sıralamasında
**5.** (MI=0.141) çıkıyor — bu, `IPv`/`LLC` gibi gerçekten bilgi taşıyan
özniteliklerle aynı düzeyde. Ancak aynı özniteliğin Cliff's delta'sı **0.000** ve
tek-öznitelik AUC'si **0.500** — yani sıfır ayırt edici güç. Çapraz kontrol
(crosstab) yapıldığında `Number`'ın nadiren 10'dan saptığı görülüyor (%99.95'i
=10.0) ve bu nadir sapmaların bile sınıflar arası dağılımı temel orana
(%78/%22) çok yakın — gerçek bir sınıf ilişkisi YOK. **Yorum:** k-NN tabanlı
`mutual_info_classif` tahmincisi, neredeyse-sabit/düşük-kardinaliteli
değişkenlerde bilinen bir kararsızlık sergiler; bu durumda MI değeri YANILTICI
kabul edilmiş, Cliff's delta ve AUC'nin uyuştuğu "sıfır sinyal" sonucu esas
alınmıştır (bkz. `docs/decisions.md`). Bu, üç bağımsız yöntemin birlikte
kullanılmasının (checklist'te istenen) somut bir faydasıdır — tek yönteme
güvenilseydi `Number` yanlışlıkla önemli bir öznitelik sayılabilirdi.

## 6. Korelasyon / Çoklu-Doğrusallık

Spearman korelasyon matrisi (`results/tables/phase1_spearman_correlation.csv`,
Şekil: `phase1_03_correlation_heatmap.png`). **25 çift** |ρ|>0.9 (tam liste:
`results/tables/phase1_high_correlation_pairs.csv`), başlıcaları:
`fin_flag_number`↔`fin_count` (1.000), `rst_flag_number`↔`rst_count` (1.000),
`syn_flag_number`↔`syn_count` (1.000), `IPv`↔`LLC` (1.000), `Std`↔`Variance`
(1.000), `AVG`↔`Tot size` (1.000), `ARP`↔`IPv`/`LLC` (−1.000), `Rate`↔`IAT`
(−0.987). Bu neredeyse-kusursuz eşleşmeler beklenen bir durum: `*_flag_number`
ve `*_count` sütunları muhtemelen aynı sayacın farklı ölçeklenmiş halleri;
`AVG`/`Tot size` ve `Std`/`Variance` matematiksel olarak birbirinin türevi.
Faz 3'te bu kümelerden hangi temsilcinin tutulacağı (çoklu-doğrusallık azaltma)
kıyaslanarak karara bağlanacak.

## 7. Görseller

- `phase1_01_class_distribution.png` — split bazında sınıf dağılımı
- `phase1_02_top10_discriminative_features.png` — en ayırt edici 10 özniteliğin sınıf-bazlı kutu grafikleri
- `phase1_03_correlation_heatmap.png` — Spearman korelasyon ısı haritası
- `phase1_04_suspicious_feature_histograms.png` — şüpheli/artefakt özniteliklerin sınıf-bazlı histogramları (sağa-çarpık olanlar log-ölçekte)

## 8. Özet Değerlendirme

- **Umut vaat eden öznitelikler:** `IAT`, `Rate`, `Time_To_Live`, `Protocol Type`,
  `Std`/`Variance`, `Max`/`Min` — hem Cliff's delta hem MI'da tutarlı şekilde üst
  sıralarda.
- **Artefaktlar:** 12 sabit/neredeyse-sabit öznitelik (özellikle `Telnet`, `SMTP`
  tamamen bilgisiz); `Number`'ın MI skoru güvenilmez.
- **Riskler:** 25 yüksek-korelasyonlu çift (çoklu-doğrusallık, Faz 3'te ele
  alınacak); split'ler arası ~%0.4-0.7 satır örtüşmesi (Faz 4'te dedup kontrolü
  ile izlenecek).
- **Olumlu bulgu:** Sızıntı işareti yok (tek-öznitelik AUC≤0.72), eksik/sonsuz
  değer yok, önceki çalışmadaki IAT artefaktı bu veri setinde tekrarlanmadı.

---
**Karar defteri güncellendi:** `docs/decisions.md` (3 yeni satır: split oranı,
bozuk satır tanımı genişletmesi, `Number` MI güvenilirlik kararı, IAT artefaktının
tekrarlanmaması).

## Sıradaki faz
Faz 2 — Hipotez Tabanlı Öznitelik Mühendisliği. Faz 1'in ayrışma haritası ve
korelasyon bulguları, aday özniteliklerin ön-testinde referans olarak kullanılacak.

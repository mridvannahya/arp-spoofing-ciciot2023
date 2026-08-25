# Faz A Raporu — Tanı: Başarısızlık Nereden Geliyor?

**Kapsam:** Tüm analizler train/validation üzerinde yapılmıştır (A.9 hariç, o da
test/train/validation ikili alt-kümesinin TAMAMEN DIŞINDaki 32 saldırı sınıfını
kullanır — Altın Kural #1'i ihlal etmez). Mevcut hiçbir model, tablo, şekil
DEĞİŞTİRİLMEDİ; sadece yeni `phaseA_*` çıktıları eklendi. Referans model: **LightGBM**
(Faz 4 baseline, 39 öznitelik, F1=0.9218 validation).

---

## A.1 — Hata Tavanı (Irreducible Error)

**Yöntem:** train+validation birleştirilip (1.143.899 satır) aynı 39-öznitelik
vektörüne sahip ama farklı etiketli satır grupları arandı.

| Varyant | Çelişkili grup | Çelişkili satır | Oran | Teorik Tavan F1 |
|---|---|---|---|---|
| Tam eşitlik | 384 | 21.081 | %1.84 | **0.9961** |
| Binlenmiş (q=20) | — | 167.383 | %14.63 | 0.9743 |
| Binlenmiş (q=10) | — | 377.539 | %33.01 | 0.9204 |

**Kritik duyarlılık bulgusu:** Tavan, "aynılık" tanımına ÇOK DUYARLI. Tam eşitlikte
tavan (0.9961) mevcut modelin F1'inden (0.9218) **7.43 puan** yüksek — ama bu,
sadece verinin %1.84'ünü etkileyen, neredeyse bir "arama tablosu" (lookup table)
mükemmelliği gerektiren iyimser bir üst sınırdır. Öznitelikleri sadece 10 dilime
bölerek (daha gerçekçi bir "pratik olarak ayırt edilemez" tanımı) tavan **0.9204**'e
düşüyor — yani mevcut model (0.9218) bu daha gerçekçi tavana ZATEN ULAŞMIŞ,
hatta marjinal olarak GEÇMİŞ durumda.

**HÜKÜM:** Ulaşılabilir boşluk, "aynılık" tanımına göre **0.00 ile 0.074 puan
arasında** değişiyor. Tam-eşitlik tavanı (%1.84 veri) gerçekçi bir hedef
DEĞİLDİR (ezber gerektirir); q=10 tavanı ise modelin zaten neredeyse optimal
olduğunu gösteriyor. **Bu tek başına Faz B'yi iptal etmek için yeterli değil**
(gap<0.005 kesin kuralı sadece EN KATI/gerçekçi olmayan tanımda geçerli) ama
büyük bir mimari sıçrama BEKLENMEMELİ — bkz. A.2'nin daha pratik tahmini.

![Şekil A1 yok — sayısal analiz](../results/tables/phaseA1_irreducible_error_ceiling.csv)

---

## A.2 — Oracle Üst Sınırı (Ensemble Headroom)

6 modelin (Faz 4'te KAYDEDİLMİŞ, yeniden eğitilmeden) validation tahminleri
kullanıldı.

| Metrik | Değer |
|---|---|
| En iyi tekil model | LightGBM (F1=0.9218) |
| **Oracle F1** (≥1 model doğru) | **0.9464** |
| Oracle Accuracy | 0.9775 |
| **Ensemble için mevcut boşluk** | **+0.0246** |
| Tüm modellerin yanıldığı satır (ortak hata çekirdeği) | 4.551 (%2.25) |
| Modellerin ayrıştığı satır (kurtarılabilir bölge) | 31.804 (%15.76) |

**HÜKÜM:** Birleştirme **en fazla +0.0246 puan** kazandırabilir (pratik,
6-model sınırlı üst sınır — A.1'in iyimser 0.074 tavanından çok daha
GERÇEKÇİ bir hedef). Bu KÜÇÜK ama SIFIR DEĞİL bir boşluktur — Faz B'de
denenmeye değer, ama beklenti yönetimi önemli: mevcut Kol A/B'nin
başarısız olmasının (ΔF1≈0.0001-0.0005) aksine, buradaki +0.0246 bir
büyüklük mertebesi daha büyük, ÖLÇÜLMÜŞ bir hedef sunuyor.

---

## A.3 — Hata Örtüşme / Çeşitlilik Matrisi

| Model çifti | Q-statistic | Disagreement | Error Jaccard |
|---|---|---|---|
| **LogisticRegression–MLP** | **0.9043** (en düşük = en çeşitli) | 0.1448 | 0.1701 |
| LogisticRegression–CatBoost | 0.9070 | 0.1460 | 0.1583 |
| LogisticRegression–XGBoost | 0.9131 | 0.1460 | 0.1541 |
| ... | ... | ... | ... |
| XGBoost–LightGBM | **0.9995** (en yüksek = en az çeşitli) | 0.0057 | 0.8429 |

![Çeşitlilik ısı haritası](../results/figures/phaseA_03_diversity_heatmap.png)

**Önemli nüans:** "En tamamlayıcı çift" LogisticRegression–MLP çıktı (Q=0.9043)
ama bu Q DEĞERİ BİLE hâlâ çok yüksek (1.0 = özdeş hata örüntüsü; pratikte
<0.5 "gerçekten çeşitli" sayılır). **Güçlü modellerin (RF/XGB/LightGBM/CatBoost)
TÜMÜ birbiriyle Q>0.997** — yani neredeyse AYNI satırlarda yanılıyorlar. LR
en çeşitli olsa da kendisi çok zayıf (F1=0.57), ensemble'a "doğru cevap"
değil çoğunlukla "farklı ama yine yanlış cevap" katıyor olabilir.

**HÜKÜM:** En tamamlayıcı çift LR-MLP'dir ama bu çeşitlilik ZAYIFLIKTAN
kaynaklanıyor olabilir, güçten değil. Güçlü modeller arası çeşitlilik
DÜŞÜK — bu, A.2'deki +0.0246 boşluğun BASİT bir ağırlıklı oylamayla değil,
DAHA DİKKATLİ bir stratejiyle (ör. sadece anlaşmazlık bölgesindeki %15.76'lık
kesimde ikincil bir mekanizma) hedeflenmesi gerektiğini gösteriyor.

---

## A.4 — Hata Popülasyonunun Profili

**Kümeleme (KMeans, k=2 seçildi, silhouette=0.2692):**

| Küme | n | Karakterizasyon (doğru sınıflandırılanlara göre Cliff's δ) |
|---|---|---|
| 0 | 4.609 (%69) | HTTPS (+0.283), Header_Length (+0.251), UDP (−0.243) |
| 1 | 2.039 (%31) | ack_flag_number (−0.717), ack_count (−0.716), TCP (−0.709) |

![Hata kümeleri](../results/figures/phaseA_04_error_clusters.png)

**Kritik test — meta-sınıflandırıcı:** 39 özniteliği kullanarak "bu satır hata
mı?" sorusunu tahmin eden bir LightGBM meta-modeli eğitildi (validation
%70/%30 meta-train/meta-test, sızıntısız).

**Meta-sınıflandırıcı AUC: 0.8394**

**HÜKÜM: Hatalar ÖĞRENİLEBİLİR bir yapıdadır** (AUC>0.75 eşiğinin belirgin
üzerinde) — gürültü DEĞİL, sistematik bir örüntü. İki farklı hata "modu"
var: (0) HTTPS/UDP-ağırlıklı akışlar, (1) TCP/ack-sayaç düşük akışlar. Bu,
**ikinci-aşama/uzman model mimarisinin ANLAMLI olabileceğinin somut kanıtıdır.**

---

## A.5 — Öğrenme Eğrisi

| Train oranı | n | F1_train | F1_val | Açık |
|---|---|---|---|---|
| %5 | 47.101 | 0.9896 | 0.9097 | +0.0800 |
| %25 | 235.508 | 0.9442 | 0.9180 | +0.0261 |
| %50 | 471.017 | 0.9329 | 0.9200 | +0.0129 |
| %100 | 942.034 | 0.9284 | 0.9218 | +0.0066 |

![Öğrenme eğrisi](../results/figures/phaseA_05_learning_curve.png)

Son iki nokta arası F1_val değişimi: **+0.0005** (düzleşmiş). Tam veride
train-val açığı: **+0.0066** (küçük).

**HÜKÜM: Problem VERİ-SINIRLI DEĞİL.** Eğri düzleşmiş, yüksek varyans
belirtisi yok. **Müdahale mimari/öznitelik tarafında olmalıdır** — daha
fazla veri toplamak F1'i artırmayacaktır.

---

## A.6 — Olasılık Kalibrasyonu

| Yöntem | Brier | ECE |
|---|---|---|
| Ham | 0.0273 | **0.0025** |
| Platt scaling | 0.0285 | 0.0071 (KÖTÜLEŞTİ) |
| Isotonic | 0.0275 | 0.0062 (KÖTÜLEŞTİ) |

![Reliability diagram](../results/figures/phaseA_06_reliability_diagram.png)

**HÜKÜM: Model ZATEN çok iyi kalibre** (ECE=0.0025, çok düşük). Platt/Isotonic
recalibrasyonu FAYDA SAĞLAMIYOR, hatta hafifçe kötüleştiriyor (aşırı-düzeltme).
**Bu, Faz 6 Kol B'nin (belirsizlik bandı mekanizması) güvenilirliğini
DOĞRULUYOR** — o mekanizma zaten iyi kalibre bir olasılık üzerine kuruluydu.

---

## A.7 — SHAP Etkileşim Analizi

TreeSHAP interaction values (1000 satır örneklem, 39×39 matris):

| Öznitelik 1 | Öznitelik 2 | Ortalama \|Etkileşim\| |
|---|---|---|
| Max | IAT | 0.1742 |
| Min | Max | 0.1482 |
| Time_To_Live | IAT | 0.1455 |
| Max | AVG | 0.1371 |
| Time_To_Live | Max | 0.1164 |
| Tot sum | Max | 0.1091 |
| ARP | Min | 0.0984 |
| IPv | Min | 0.0942 |
| Min | IAT | 0.0942 |
| Max | Std | 0.0869 |

![Etkileşim ısı haritası](../results/figures/phaseA_07_interaction_heatmap.png)
![Üst-3 etkileşim dependence](../results/figures/phaseA_08_top3_interaction_dependence.png)

**Yorum:** En güçlü etkileşimler zaten SHAP'ta bireysel olarak üst sıralarda
olan özniteliklerin (Max, Min, IAT, Time_To_Live) BİRBİRLERİYLE olan
etkileşimleri — beklenen ama DOĞRULAYICI bir sonuç. **Türetilmiş öznitelik
adayları (Faz 3 protokolüyle test edilmeye değer):** `Max×IAT`, `Min×Max`
(zaten kısmen `size_range_ratio` ile test edilmişti ama etkileşim AÇIKÇA
Max-Min ikilisini işaret ediyor, tek başına fark değil), `Time_To_Live×IAT`.

**HÜKÜM:** Veri, yeni öznitelik türetimi için Max-IAT ve TTL-IAT etkileşimlerini
işaret ediyor — Faz B.2'de hipotez-tabanlı adaylar olarak test edilecek.

---

## A.8 — `Min` Paradoksunun Çözümü (DÜZELTİLMİŞ Bulgu)

**İlk otomatik hipotez YANLIŞ çıktı** (SHAP etkisinin "kuyruktan" geldiği
varsayımı) — veri kontrol edildiğinde asıl mekanizma şu:

| Min değeri | n | Benign oranı | ARP oranı |
|---|---|---|---|
| 46.0 | 3.079 | %0.0 | **%100.0** |
| 54.0 | 4.314 | %0.0 | **%100.0** |
| 60.0 | 65.364 | **%94.7** | %5.3 |
| 66.0 (en sık) | 96.244 | %81.5 | %18.5 |
| 1494.0 | 1.551 | %18.4 | **%81.6** |
| 1514.0 | 7.413 | **%83.4** | %16.6 |

**Gerçek mekanizma:** `Min`, küçük sayıda AYRIK değerde yoğunlaşıyor (801
tekil değer ama %80'i sadece 2 değerde: 60.0 ve 66.0) ve HER BİR AYRIK DEĞER
ZIT yönlü güçlü bir sınıf sinyali taşıyor — muhtemelen standart Ethernet/
IP/ARP minimum çerçeve boyutu eşiklerine karşılık geliyor (çıplak ARP≈42-54
byte, Ethernet dolgu tabanı=60 byte, yaygın IP+TCP=66 byte, MTU-yakını
değerler=1494/1514 byte). Faz 5'teki "TP/FN/TN/FP medyanı hep 66.0" bulgusu
YANILTICIYDI — medyan sadece en sık görülen TEK değerin baskınlığını
yansıtıyor, diğer ayrık değerler arasındaki güçlü sinyali GİZLİYOR.

**HÜKÜM:** `Min`'in SHAP'taki yüksek önemi **GERÇEK bir sinyaldir**, LIME'ın
`SSH`'taki kararsızlığından (Faz 5) **FARKLI bir mekanizmadır** — orada
near-constant bir öznitelik LIME'ı yanıltmıştı (sahte yüksek önem, gerçek
sinyal YOK), burada ise near-constant GÖRÜNEN ama aslında kategorik-benzeri
bir öznitelik GERÇEK bir sinyal taşıyor. Bu, "near-constant öznitelik =
güvenilmez" genellemesinin HER ZAMAN doğru olmadığını gösteren, metodolojik
olarak değerli bir karşı-örnektir.

---

## A.9 — Genelleme Sınırı (Operasyonel Değer)

Ham CSV'deki diğer 32 saldırı sınıfından stratified örneklem (sınıf başına
≤3.000 satır, toplam 93.357 satır) LightGBM baseline'a verildi.

**Genel yanlış-alarm oranı: %21.98** (32 sınıfın ortalaması)

| En kötü 5 (ARP ile en çok karışan) | Oran |
|---|---|
| MIRAI-GREIP_FLOOD | %99.3 |
| MIRAI-GREETH_FLOOD | %90.5 |
| DDOS-UDP_FLOOD | %86.5 |
| DOS-UDP_FLOOD | %85.1 |
| DNS_SPOOFING | %75.9 |

| En iyi 5 (en az karışan) | Oran |
|---|---|
| DDOS-ACK_FRAGMENTATION | %0.5 |
| VULNERABILITYSCAN | %2.5 |
| RECON-HOSTDISCOVERY | %3.6 |
| RECON-OSSCAN | %4.4 |
| DOS-TCP_FLOOD | %4.5 |

![Genelleme sınırı](../results/figures/phaseA_10_generalization_by_class.png)

**HÜKÜM:** İkili dedektör TEK BAŞINA gerçek/karışık trafikte GÜVENİLİR
DEĞİLDİR — özellikle UDP-flood-benzeri (Mirai, DDoS/DoS-UDP) ve DNS
sahtekarlığı saldırıları ARP Spoofing ile ciddi şekilde karışıyor (muhtemelen
benzer küçük-paket/yüksek-Rate flow imzaları paylaştıkları için). **Katmanlı
mimari (önce çok-sınıflı/anomali tespiti, sonra ikili ARP sınıflandırması)
GEREKLİDİR** — bu dürüstçe raporlanmaktadır.

---

## FAZ A SONUCU — Üç Soruya Yanıt

### (i) İyileştirme için ne kadar boşluk var?
**+0.0246 puan (pratik, A.2)** ile **+0.074 puan (iyimser teorik tavan, A.1)**
arasında. A.1'in duyarlılık analizi (q=10 tavanı≈mevcut F1) bu üst sınırın
kırılgan olduğunu gösteriyor. **En güvenilir hedef: +0.02-0.025 puan** —
küçük ama Faz 2/6'nın başarısız denemelerinden (ΔF1≈0.0001-0.0005) bir
BÜYÜKLÜK MERTEBESİ daha büyük ve ÖLÇÜLMÜŞ.

### (ii) Boşluk hangi mekanizmayla kapatılabilir?
- **A.4 (meta-sınıflandırıcı AUC=0.84):** Hatalar öğrenilebilir → **iki-aşamalı
  mimari** (hızlı tarama + hata-riskli akışlar için uzman model) en güçlü
  aday.
- **A.3:** Basit ağırlıklı oylama/stacking ile GÜÇLÜ modeller arası düşük
  çeşitlilik (Q>0.997) nedeniyle SINIRLI getiri; LR-MLP çifti en çeşitli
  ama LR zayıf.
- **A.7:** Max×IAT, Min×Max, TTL×IAT etkileşimlerinden türetilen özellikler,
  Faz 3 protokolüyle test edilebilir.
- **A.5:** Daha fazla veri KAPALI bir yol (öğrenme eğrisi düzleşmiş).
- **A.6:** Kalibrasyon zaten iyi; Kol B benzeri mekanizmalar güvenilir zemin
  üzerinde duruyor.

### (iii) Hangi yol KAPALI olduğu kanıtlandı?
1. **Daha fazla veri toplamak** (A.5) — düzleşmiş eğri.
2. **Basit ağırlıklı oylama/stacking, sadece mevcut 6 modelle** (A.3) —
   güçlü modeller arası çeşitlilik çok düşük (Q>0.997), potansiyel kazanç
   A.2'nin +0.0246 tavanıyla sınırlı.
3. **Olasılık recalibrasyonu (Platt/Isotonic)** (A.6) — zaten iyi kalibre,
   recalibrasyon FAYDA SAĞLAMIYOR.
4. **Tam-eşitlik tavanına (7.4 puan) ulaşmayı hedeflemek** (A.1) — bu tavan
   sadece verinin %1.84'ünde geçerli ve ezber gerektirir; gerçekçi değil.

---

## FAZ B ÖNERİSİ

Boşluk **<0.005 DEĞİL** (en gerçekçi tahminle +0.0246, en iyimser tahminle
+0.074) — **Faz B'nin iptal edilmesini ÖNERMİYORUM.** Ancak beklenti net
olmalı: hedef büyük bir sıçrama değil, **+0.02-0.03 puan aralığında,
ÖLÇÜLEBİLİR ve gerekçeli** bir iyileştirmedir. En güçlü aday mekanizma,
A.4'ün gösterdiği "hatalar öğrenilebilir" bulgusuna dayanan bir
**iki-aşamalı mimari**dir; ikincil olarak A.7'nin işaret ettiği etkileşim
öznitelikleri denenebilir. Basit ensemble ağırlıklandırması (A.3 nedeniyle)
düşük öncelikli olmalıdır.

---

**Karar defteri güncellendi:** `docs/decisions.md`.

**DUR VE ONAY BEKLENİYOR — Faz B'ye geçmeden önce onayınızı istiyorum.**

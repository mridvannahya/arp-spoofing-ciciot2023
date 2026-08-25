# Faz 2 Raporu — Hipotez Tabanlı Öznitelik Mühendisliği

## 1. Metodolojik ön-karar: zaman-penceresi proxy öznitelikleri TERK EDİLDİ

Önceki çalışmada, gerçek zaman damgası olmayan bu veri setinde "zaman-penceresi"
fikrini taklit etmek için satır sırası capture sırası varsayılarak rolling
istatistikler (`tw50_*`, `tw200_*`) türetilmişti. Bu çalışmada bu yaklaşım
**hiç denenmedi** çünkü ampirik kontrol iki şeyi gösterdi:
1. Ham `CIC2023_FULL_MERGED.csv` dosyasında ardışık satırların `multiclass_label`'i
   neredeyse HER satırda değişiyor — dosya zaten sınıflara göre interleave/karıştırılmış,
   gerçek bir capture kronolojisi DEĞİL.
2. `sklearn.train_test_split(shuffle=True)` ile yapılan split, işlenmiş
   `train.csv`/`validation.csv`/`test.csv` dosyalarındaki satır sırasını bir kez
   daha rastgeleleştirdi.

Bu iki bulgu birlikte, satır-sırası tabanlı herhangi bir özniteliğin ne geçerli
bir zamansal proxy olacağını (rastgele sıra, gerçek yakınlık yok) ne de güvenli
olacağını (sıralı/bloklu olsaydı ciddi sızıntı riski taşırdı) gösteriyor. Karar:
bu fikir tamamen dışlandı, aşağıdaki tüm adaylar SATIR-İÇİ (tek flow-istatistiği
satırının kendi sütunlarından türetilen) ve sıra-bağımsızdır.

## 2. Aday Öznitelikler: Hipotez + Formül

| # | Öznitelik | Hipotez | Formül |
|---|---|---|---|
| 1 | `arp_isolation_score` | Meşru ARP trafiği genelde taşıyıcı protokollerle (TCP/UDP/ICMP/DNS vb.) birlikte görülür; saldırı ARP'ı izole flow'lardır | $\text{ARP} \times \left(1 - \mathbb{1}\left[\sum_{p \in P} p > 0\right]\right)$, $P$=12 taşıyıcı protokol sütunu |
| 2 | `arp_without_dhcp` | Meşru ARP çözümlemesi DHCP ile tanınan bir havuzdan gelir; saldırıda DHCP görünürlüğü yok | $\mathbb{1}[\text{ARP}>0 \land \text{DHCP}=0]$ |
| 3 | `size_cv` | ARP paketleri sabit/minimal boyutlu (42-60 byte) olduğundan boyut değişim katsayısı düşük olmalı | $\text{Std}/(\text{AVG}+\epsilon)$, $\epsilon=10^{-6}$ |
| 4 | `ttl_deviation` | Saldırı aracının çalıştığı host'un TTL'i yaygın OS varsayılanlarından (64/128/255) sapabilir | $\min(\lvert TTL-64\rvert, \lvert TTL-128\rvert, \lvert TTL-255\rvert)$ |
| 5 | `header_to_size_ratio` | ARP paketleri minimal olduğundan header/boyut oranı yüksek olmalı | $\text{Header\_Length}/(\text{AVG}+\epsilon)$ |
| 6 | `size_range_ratio` | Saf ARP-flood'da boyut tekdüze (Max≈Min≈AVG) olmalı | $(\text{Max}-\text{Min})/(\text{AVG}+\epsilon)$ |

$\epsilon$ sadece savunma amaçlı eklendi — bu veri setinde `AVG` hiçbir zaman 0
değil (min=46, bkz. Faz 1 öznitelik künyesi), yani pratikte tanımsızlık riski yok.

## 3. Ön-Kayıtlı Kabul Eşiği (test SONUÇLARINI görmeden sabitlendi)

$$|\text{Cliff's } \delta| \geq 0.15 \ \land\ \text{MI} \geq 0.01 \ \land\ \max|\rho_{\text{Spearman}}| < 0.95 \ \land\ \text{sabit-değer oranı} < 0.90$$

## 4. Ön-Test Sonuçları (train, tam tablo: `results/tables/phase2_candidate_features.csv`)

| Öznitelik | Cliff's δ | MI | max\|ρ\| (ile) | VIF | Sabit oranı | Karar |
|---|---|---|---|---|---|---|
| arp_isolation_score | 0.000 | 0.00021 | 0.025 (Protocol Type) | 1.02 | 0.9999 | **RED** |
| arp_without_dhcp | 0.062 | 0.01385 | 0.984 (ARP) | 3.85 | 0.8470 | **RED** |
| size_cv | 0.178 | 0.13203 | 0.687 (Variance) | 3.27 | 0.0830 | **KABUL** |
| ttl_deviation | 0.244 | 0.07551 | 0.652 (Time_To_Live) | 1.94 | 0.0998 | **KABUL** |
| header_to_size_ratio | 0.144 | 0.15200 | 0.953 (AVG) | 4.49 | 0.0550 | **RED** |
| size_range_ratio | 0.250 | 0.16131 | 0.657 (Variance) | 3.03 | 0.0830 | **KABUL** |

**Elenme gerekçeleri (dürüstçe raporlanıyor — "denedik, elendi"):**
- **`arp_isolation_score`**: δ=0.000, MI≈0 — **sıfır ayırt edici güç**. Bu, önceki
  çalışmada TAMAMEN BAĞIMSIZ bir veri seti üzerinde bulunan aynı negatif sonucun
  bu çalışmada da tekrarlanmasıdır — bu, "ARP izolasyon skoru" fikrinin CICIoT2023
  aile veri setlerinde genel olarak işlemediğine dair güçlü bir kanıttır (tek bir
  veri setine özgü bir tesadüf değil).
- **`arp_without_dhcp`**: δ=0.062, eşiğin (0.15) belirgin şekilde altında; ayrıca
  `ARP` sütununun kendisiyle max\|ρ\|=0.984 — neredeyse birebir kopyası, yeni bilgi
  taşımıyor.
- **`header_to_size_ratio`**: δ=0.144, eşiğe (0.15) çok yakın ama altında; asıl
  belirleyici neden max\|ρ\|=0.953>0.95 — `AVG` ile neredeyse doğrusal ilişkili,
  eşiği MI ve delta'da geçmiş olsa bile korelasyon eşiğinde reddedildi.

## 5. Ablation Sonucu (LightGBM, sabit hiperparametre, validation)

**Tablo — Öznitelik Mühendisliği Ablation Sonuçları**

| Varyant | Öz. sayısı | F1 | Precision | Recall | ROC-AUC | FPR |
|---|---|---|---|---|---|---|
| Baseline (orijinal) | 39 | 0.9203 | 0.9632 | 0.8811 | 0.9790 | 0.0094 |
| Genişletilmiş (+3 kabul edilen) | 42 | 0.9204 | 0.9629 | 0.8815 | 0.9790 | 0.0095 |

**ΔF1 = +0.0001** — gürültü düzeyinde, ölçülebilir bir fayda YOK.

**Yorum (neden tutmadı — Altın Kural #6):** 3 aday (`size_cv`, `ttl_deviation`,
`size_range_ratio`) bireysel/ikili ön-testlerde (Cliff's delta, MI, korelasyon)
anlamlı sinyal gösterdi ve kabul edildi. Ancak çok-değişkenli ortamda (LightGBM
ile diğer 39 öznitelikle birlikte) ek bir fayda sağlamadılar. Bunun olası nedeni:
her üç aday da mevcut özniteliklerle orta düzeyde korele (`size_cv`↔`Variance`
ρ=0.687, `ttl_deviation`↔`Time_To_Live` ρ=0.652, `size_range_ratio`↔`Variance`
ρ=0.657) — LightGBM'in ağaç-bölme mekanizması, bu adayların taşıdığı bilgiyi
zaten `Std`, `Variance`, `Time_To_Live`, `Max`, `Min` sütunlarının doğrusal
OLMAYAN kombinasyonlarıyla örtük olarak yakalayabiliyor. Yani "yeni bir oran/fark
hesaplamak", ağaç tabanlı bir modele zaten çıkarabildiği bilgiyi sadece farklı bir
biçimde sunmuş oluyor.

## 6. Karar

**Final öznitelik kümesi Faz 3/4'te orijinal 39 öznitelikle devam edecek.**
3 kabul edilen aday, ölçülebilir kazanç sağlamadığı için final kümeye
EKLENMEMİŞTİR (sadelik/Occam's razor gerekçesiyle — bkz. `docs/decisions.md`).

---
**Karar defteri güncellendi:** `docs/decisions.md` (3 yeni satır).

## Sıradaki faz
Faz 3 — Ön İşleme Kararları (ölçekleme, dengesizlik, eşik seçimi, metrik
gerekçesi), 39 özniteliklik final kümesi üzerinde.

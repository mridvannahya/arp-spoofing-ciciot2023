# Faz 0 Raporu — Temizlik ve Kurulum

## 1. Silinen ve korunan dosyalar

**Silindi** (kullanıcı onayıyla):
- `CICIOT23/1.çalışma/` (42 MB) — eski scriptler, `results/`, log dosyaları
- `CICIOT23/2.çalışma/` (292 MB) — eski `data/`, `models/`, `notebooks/`, `reports/`
  (makale dahil), `src/`

**Korundu** (hesaplama hattının çıktısı değil, makale için gerekli):
- `CICIOT23/` kökündeki 9 literatür PDF'i: `1-s2.0-S1084804525002930-main.pdf`,
  `1-s2.0-S2352484725007735-main.pdf`, `1-s2.0-S277250302400015X-main.pdf`,
  `A_Comprehensive_Approach_for_Detecting_and_Handling_MitM-ARP_Spoofing_Attacks.pdf`,
  `applsci-15-12147-v2.pdf`, `applsci-16-03533-v2.pdf`, `s41598-025-85547-5.pdf`,
  `Trusted_Operations_of_a_Military_Ground_Robot_...pdf`, `LİTARATÜR TARAMASI.pdf`
- `paper_overleaf__1_.pdf` — dosya adı kullanıcının kendi Overleaf projesine ait bir
  çıktı olduğunu düşündürüyor; eski hesaplama hattının parçası olmadığı için
  varsayılan olarak korundu. **Şüpheli kalırsa bana söyleyin, silinsin.**
- `AISC/1.makale/` — kullanıcı açıkça "dokunma" dedi.
- `CICIOT23/.claude/` — araç durumu, çalışma çıktısı değil.

## 2. Repo iskeleti

```
CICIOT23/3.çalışma/
├── data/
│   ├── raw/            ← CIC2023_FULL_MERGED.csv (8.9 GB) buraya taşındı
│   └── processed/
├── src/
├── results/
│   ├── tables/
│   └── figures/
├── docs/
│   ├── decisions.md
│   └── phase_0_report.md  (bu dosya)
├── paper/
└── requirements.txt
```

Ortam doğrulandı: mevcut `.venv` (Python, proje kökünde) kullanılıyor.
Eksik olan `catboost`, `shap`, `lime`, `psutil` kuruldu (Faz 4/5 için gerekli).
`requirements.txt` mevcut sürümlerle sabitlendi.

## 3. Yeni veri seti envanteri: `data/raw/CIC2023_FULL_MERGED.csv`

| Özellik | Değer |
|---|---|
| Boyut | 8.9 GB |
| Satır sayısı | 45.019.243 (başlık hariç) |
| Sütun sayısı | 41 (39 sayısal öznitelik + `multiclass_label` + `binary_label`) |
| Split durumu | **Hazır DEĞİL.** Sağlayıcı train/test/validation ayrımı bu dosyada yok — tek parça. Split'i biz yapacağız (önerilen: stratified train/val/test, `random_state=42`, test setine Faz 7'ye kadar dokunulmayacak). |
| Bütünlük | 9 satırda bozuk/eksik alan tespit edildi (çoğu sütun boş — muhtemelen satır-sonu/parse hatası). Oran: 9/45.019.243 ≈ %0.00002, ihmal edilebilir düzeyde ama Faz 1'de kayıt altına alınıp atılacak. |

**39 öznitelik sütunu:** `Header_Length`, `Protocol Type`, `Time_To_Live`, `Rate`,
`fin_flag_number`, `syn_flag_number`, `rst_flag_number`, `psh_flag_number`,
`ack_flag_number`, `ece_flag_number`, `cwr_flag_number`, `ack_count`, `syn_count`,
`fin_count`, `rst_count`, `HTTP`, `HTTPS`, `DNS`, `Telnet`, `SMTP`, `SSH`, `IRC`, `TCP`,
`UDP`, `DHCP`, `ARP`, `ICMP`, `IGMP`, `IPv`, `LLC`, `Tot sum`, `Min`, `Max`, `AVG`, `Std`,
`Tot size`, `IAT`, `Number`, `Variance`

**⚠️ Önemli bulgu — önceki çalışmayla şema farkı:** Önceki çalışmada (silinen
`2.çalışma`) kullanılan CICIoT2023 kopyası 46 sütun içeriyordu. Bu yeni birleştirilmiş
dosyada **39 öznitelik** var — ör. `Duration`, `Srate`, `Drate`, `Weight`,
`flow_duration` gibi sütunlar bu sürümde görünmüyor (kesin liste Faz 1'de
karşılaştırmalı olarak çıkarılacak). Bu, önceki çalışmadaki `Weight`/`flow_duration`
temelli bazı bulguların (SHAP sıralamasında üst sıralarda çıkan öznitelikler) bu yeni
veri setinde tekrarlanamayacağı anlamına gelir — makalede bu açıkça "yeni veri
setiyle sıfırdan yapılan bağımsız bir çalışma" olarak konumlandırılacak, eski
sonuçlarla doğrudan kıyaslanmayacak.

**Sınıf dağılımı (`multiclass_label`, 34 sınıf + 9 bozuk satır):**

| Sınıf | Satır | Sınıf | Satır |
|---|---|---|---|
| DDOS-ICMP_FLOOD | 6.893.259 | RECON-HOSTDISCOVERY | 128.677 |
| DDOS-UDP_FLOOD | 5.181.027 | RECON-OSSCAN | 93.970 |
| DDOS-TCP_FLOOD | 4.306.086 | RECON-PORTSCAN | 78.730 |
| DDOS-PSHACK_FLOOD | 3.920.372 | DOS-HTTP_FLOOD | 68.799 |
| DDOS-SYN_FLOOD | 3.886.130 | DDOS-HTTP_FLOOD | 27.597 |
| DDOS-RSTFINFLOOD | 3.872.808 | DDOS-SLOWLORIS | 22.400 |
| DDOS-SYNONYMOUSIP_FLOOD | 3.445.659 | DICTIONARYBRUTEFORCE | 12.522 |
| DOS-UDP_FLOOD | 3.177.323 | BROWSERHIJACKING | 5.630 |
| DOS-TCP_FLOOD | 2.558.256 | COMMANDINJECTION | 5.168 |
| DOS-SYN_FLOOD | 1.942.176 | SQLINJECTION | 5.022 |
| **BENIGN** | **1.051.373** | XSS | 3.705 |
| MIRAI-GREETH_FLOOD | 949.381 | BACKDOOR_MALWARE | 3.078 |
| MIRAI-UDPPLAIN | 852.695 | RECON-PINGSWEEP | 2.161 |
| MIRAI-GREIP_FLOOD | 719.655 | UPLOADING_ATTACK | 1.196 |
| DDOS-ICMP_FRAGMENTATION | 433.157 | (bozuk/boş satır) | 9 |
| VULNERABILITYSCAN | 357.583 | | |
| **MITM-ARPSPOOFING** | **294.469** | | |
| DDOS-UDP_FRAGMENTATION | 274.909 | | |
| DDOS-ACK_FRAGMENTATION | 272.793 | | |
| DNS_SPOOFING | 171.468 | | |

**İkili alt-küme için havuz:** BENIGN = 1.051.373, MITM-ARPSPOOFING = 294.469
(toplam 1.345.842 satır — önceki çalışmadaki 236.663 satırlık havuzdan ~5.7× büyük).

## 4. Sonraki adım için açık sorular (Faz 1'de cevaplanacak)
- 39 vs 46 sütun farkının tam eşleşme tablosu (hangi sütunlar kayıp/yeniden adlandırılmış)
- 9 bozuk satırın kaynağı ve dışlanma gerekçesi
- Stratified split stratejisinin kesinleşmesi (oranlar, `random_state=42`)

---
**Karar defteri güncellendi:** `docs/decisions.md`

## Sıradaki faz
Faz 1 — Veri Denetimi ve Keşifsel Analiz (EDA), yukarıdaki BENIGN/MITM-ARPSPOOFING
ikili alt-kümesi üzerinde başlayacak.

**Faz 1'e geçebilir miyim? Onayınızı bekliyorum.**

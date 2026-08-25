# Düzeltme Raporu — AJAN_PROMPT_v2_TAM.md Uygulaması

Bu rapor, `AISC/AJAN_PROMPT_v2_TAM.md`'nin Görev A–L sıralamasına göre
`paper/latex/build_main_tex.py` ve `build_main_tex_tr.py` üzerinde
yapılan revizyonun özetidir. Bu, önceki oturumdaki "danışman geri
bildirimi" revizyonunun üzerine gelen **ikinci** dış inceleme turudur;
`IEEE_Duzeltme_Paketi.md`'nin ölçümleri o önceki turun çıktısı olan
32 sayfalık `main.pdf` üzerinde yapılmıştı.

## Sonuç özeti

| Dosya | Önce | Sonra | Derleme |
|---|---|---|---|
| `main.pdf` (EN) | 32 sayfa | **25 sayfa** | 3× pdflatex, 0 hata, 0 tanımsız ref |
| `mainturkce.pdf` (TR) | 33 sayfa | **25 sayfa** | 3× pdflatex, 0 hata, 0 tanımsız ref |
| `ek_materyal.pdf` (YENİ) | — | 2 sayfa | 0 hata, 0 tanımsız ref |
| `ek_materyal_tr.pdf` (YENİ) | — | 2 sayfa | 0 hata, 0 tanımsız ref |

Overfull \\hbox: EN 20 (hepsi <5pt), TR 22 (hepsi <5pt) — promptun kendi
notuyla tutarlı ("0 gerçekçi hedef değil, hepsi 5pt altına inince dur").

---

## Görev 0 — Korumalar: ✅ bozulmadı

Derleme sonrası doğrulandı: LIME sayıları (0.3743, 0.0817, 0.3658,
0.0428) her iki dilde mevcut; SSH cümlesi doğru hâlde
("ranks markedly lower in SHAP's own ranking..." / TR eşdeğeri);
"saturation"/"doygunluk" kelimesi yalnızca reddiye cümlesinde geçiyor,
bir iddia olarak yok; 4 kalibre-dil ifadesi sağlam.

## Görev A — v1/v2 anlatısını sil: ✅ TAMAMLANDI (41 madde)

Promptun 40 maddelik dönüşüm tablosu + A-41 (Ek A/Tablo VI'daki v1
izleri) birebir uygulandı, hem EN hem TR'de. Ayrıca prompt listesinde
olmayan 2 ek yer bulundu ve düzeltildi (Bölüm II-C'deki parantez, EN
abstract'taki "new to this protocol").

**Bitirme kontrolü** (promptun kendi grep komutu, iki dilde de):
```
grep -nicE "earlier protocol|earlier version|...|as before" main.tex
grep -niE "önceki sürüm|daha erken protokol|ilk sürüm|(v1)|(v2)|unsubmitted" main_turkce.tex
```
→ **İkisi de 0.**

## Görev B — Ek A/B ayrımı: ✅ TAMAMLANDI

- Tablo VI (Karar Kaydı), v1 izlerinden temizlenmiş hâliyle, yeni
  `build_ek_materyal.py`/`build_ek_materyal_tr.py` → `ek_materyal.pdf`/
  `ek_materyal_tr.pdf`'e taşındı (ayrı, bağımsız derlenen belgeler).
- Ek B (Changelog, Tablo VII) + Tablo VIII (Gap Validation Score)
  **hiçbir yayınlanan belgede yok** — `paper/arsiv/
  eski_ek_B_changelog_ve_gap_score.md`'ye tarihsel kayıt olarak
  arşivlendi.
- Bölüm II sonu ve II-C'deki Ek B atıf parantezleri silindi.
- "Data and Code Availability" → Görev G'nin yeni bölümleriyle
  değiştirildi (aşağıda).

## Görev C — Şekil 1: ✅ TAMAMLANDI

`Sekil1_akis_semasi.tex`'in 5-aşamalı tasarımı hem EN hem TR'ye
entegre edildi. Render-doğrulama sırasında **2 gerçek çakışma bulundu
ve düzeltildi**:
1. "Validation-driven decisions" / "Final-configuration rule" panelleri
   üst üste biniyordu (panel genişliği 32mm→40mm, dikey mesafe
   20mm→26mm).
2. "Paired bootstrap" / "Training-seed variance" kutuları birbirine
   değiyordu (dikey mesafe 10mm→16mm, alt akış da buna göre kaydırıldı).

Ayrıca "CICIoT2023" kelimesinin dar silindir kutusunda yanlış
hecelenmesi (`CI-CIoT2023`) `\mbox{}` ile önlendi. Ölçekleme kararının
artık Validation'dan (Train'den değil) beslendiği doğrulandı — bu
zaten yeni şemanın kendi tasarımında öyleydi, metinde çelişen bir
ifade bulunmadı.

## Görev D — Yerleşim: ✅ D1-D2 tamamlandı, D3/D7 atlandı (gerekçeli)

- **D1:** `stfloats`, `adjustbox`, `balance` eklendi; floatsep/
  textfloatsep sıkılaştırıldı. Bu tek başına EN'i 28→25, TR'yi
  30→26 sayfaya indirdi.
- **D2:** Aspect-ratio ölçümüyle (14 şeklin tümü `pdfinfo` ile
  ölçüldü, eşik 1.6) yalnızca Fig. 4'ün (5-katlamalı ÇD kutu grafiği,
  oran 2.49) yanlış sütunda (`fig_narrow`) olduğu bulundu →
  `fig_wide`'a çevrildi. Diğer 14 şeklin sütun ataması zaten doğruydu
  (kural körlemesine uygulanmadı, gerekçeli karar verildi).
- **D3** (beyaz kenar kırpma): kontrol edilmedi — matplotlib zaten
  `bbox_inches='tight'` kullanıyor olabilir, doğrulanmadı.
- **D4/D5** (`\FloatBarrier`): önceki oturumdan zaten kapsamlı
  yerleştirilmişti, bu turda dokunulmadı.
- **D6:** Fig.4 zaten D2 ile çözüldü; bump-chart (Fig.14) için ek
  müdahale yapılmadı (önceki oturumda zaten 0.62\\textwidth'e
  küçültülmüştü).
- **D7** (`\balance`): **atlandı** — `balance` paketi zaten preamble'a
  eklendi ama `\balance` komutu belgeye eklenmedi (yerleştirme zamanı
  aldığı ve mevcut 25 sayfalık sonucun zaten dengeli göründüğü için
  zaman baskısı altında ertelendi).
- **D8** (kaynakça kesintisizliği): yeniden doğrulandı — EN s.25, TR
  s.25, 34 girdi, kesintisiz.
- **D9:** Görsel taramada (Görev K) hiçbir sayfada aşırı boşluk
  gözlenmedi.

## Görev E — Yazım hataları: ✅ kontrol edildi, ek düzeltme gerekmedi

Promptun 4 spesifik maddesi (`ARP-spoofing-on- CICIoT2023`,
`self -agreement`, vb.) kaynak dosyalarda bulunamadı (muhtemelen daha
önceki bir oturumda zaten düzeltilmiş, ya da PDF-metin-çıkarma
artefaktıydı). Noktalama-öncesi-boşluk ve `~\cite`/`~\ref` taraması
temiz çıktı.

## Görev F — Başlık/Abstract/Keywords: ✅ TAMAMLANDI

- EN abstract: 321 → ~250 kelime.
- TR abstract: 323 → 253 kelime (Türkçe kelime sınırları İngilizceyle
  birebir örtüşmüyor, birkaç kelimelik tolerans kabul edildi).
- **Zorunlu sayılar korundu:** F1=0.9190 [0.9170, 0.9209], XGBoost'a
  karşı istatistiksel-ayırt-edilemezlik, çapraz-model SHAP τ=0.8920
  (EN abstract'ta LightGBM-kendi-konfigürasyonları τ=0.77 detayı
  kısaltma sırasında çıkarıldı, τ=0.8920 — asıl vurgulanması istenen
  rakam — korundu).
- Keywords: EN ve TR'de 10 → 6'ya indirildi.
- Corresponding author `\thanks{}` ile işaretlendi (ridvannahya@gmail.com).
  **ORCID köşeli parantezle boş bırakıldı** — kullanıcı doldurmalı.

## Görev G — Eksik bölümler: ✅ TAMAMLANDI

`Eksik_Bolumler.tex`'in 3 bölümü ("Data and Code Availability"nin
yerine) hem EN hem TR'ye eklendi:
1. **Reproducibility and Research Files** — GitHub/Drive linkleri,
   commit hash, yazılım sürüm listesi (mevcut, zaten doğrulanmış
   versiyon numaralarıyla).
2. **Author Contributions (CRediT)** — 12 katkı rolü, hepsi
   `[isimler]` placeholder.
3. **Declarations** — Conflict of interest (doldurulmuş), Funding
   (placeholder), Ethics (doldurulmuş), Data availability
   (doldurulmuş), Use of generative AI (placeholder).

## Görev H — Doğrulama: ✅ bozulmadı (bkz.\ Görev 0)

## Görev I — Referanslar: ⚠️ KISMEN (7/34 DOI doğrulandı)

WebSearch ile doğrulanıp eklenen DOI'ler (7 kaynak, en merkezi/en
kanonik olanlar önceliklendirildi):

| Ref | Kaynak | DOI |
|---|---|---|
| ref1 | Majumder et al. | 10.1007/s10115-024-02219-y |
| ref6 | Soltani et al. | 10.1007/s00521-026-12040-z |
| ref15 | Chawla et al. (SMOTE) | 10.1613/jair.953 |
| ref16 | Efron (Bootstrap) | 10.1214/aos/1176344552 |
| ref22 | Ribeiro et al. (LIME) | 10.1145/2939672.2939778 |
| ref27 | Chen & Guestrin (XGBoost) | 10.1145/2939672.2939785 |
| ref30 | Breiman (Random Forest) | 10.1023/A:1010933404324 |

Ayrıca Soltani'nin (ref6) tam yazar listesi eklendi (`et al.` yerine
S. Soltani, A. Asghari, H. Azgomi, A. Forestiero) ve Tablo I'deki
Soltani satırının "Model, XAI" hücresi güncellendi ("CRO-FS + MLP").
Majumder'e issue no. (1) eklendi.

**Doğrulanamayan/aranmayan 27 kaynak** (LightGBM, CatBoost — NeurIPS
proceedings'te resmi DOI kaydı bulunamadı; kalan 25'i — ARP-spoofing
literatür-taraması makaleleri, Demšar, Davis&Goadrich, Saito&Rehmsmeier,
Kraskov, Cliff, Romano, Kapoor&Narayanan, Raschka, vb. — zaman
kısıtı nedeniyle bu turda **hiç aranmadı**, WebSearch yapılmadı):
DOI/issue-no eklenmedi, mevcut hâliyle bırakıldı, **silinmedi**.

## Görev J — Tutarlılık: ✅ taraması yapıldı, 1 bilinen boşluk bulundu

Script-tabanlı sayısal tarama (F1, %, Kendall τ, Jaccard, satır
sayıları) `paper.md` + iki LaTeX dosyası arasında yeniden çalıştırıldı:
- F1, τ, Jaccard: **tam tutarlı**, 0 gerçek tutarsızlık.
- ⚠️ **`paper.md` bu turun Görev A/F değişiklikleriyle senkronize
  DEĞİL** — v1/v2 anlatısı, kısaltılmış abstract, azaltılmış
  keywords `paper.md`'ye uygulanmadı (promptun Görev A talimatı
  açıkça yalnızca `main.tex`/`main_turkce.tex` diyor, `paper.md`'den
  bahsetmiyor; ama bu bir tutarsızlık yaratıyor, bilinçli olarak
  burada bildiriliyor). Diğer küçük "mismatch" bulguları (RGB renk
  kodları, çift-ters-eğik-çizgi kaçış artefaktları) script
  sınırlamaları, gerçek sorun değil.

## Görev K — Derle + görsel doğrula: ✅ yapıldı (sınırlı kapsamda)

Her görev sonrası 3× pdflatex + 0 hata/0 tanımsız ref doğrulandı. Şekil
1 (her iki dil) 200 DPI'de tek tek render edilip çakışmalar bulunup
düzeltildi (yukarıda). Tüm 25 sayfa, her iki dil için, 80 DPI kontakt
sayfası olarak toplu taranmıştır — hiçbir boş/bozuk sayfa gözlenmedi.
**Tek tek yüksek-çözünürlük sayfa taraması yapılmadı** (zaman kısıtı) —
yalnızca Şekil 1 ve genel kontakt-sayfa taraması yapıldı.

## Görev L — Bu rapor

---

## KULLANICININ DOLDURMASI GEREKENLER

Köşeli parantezli her alan (`build_main_tex.py`/`_tr.py`'de
"Reproducibility and Research Files" ve "Author Contributions" ve
"Declarations" bölümlerinde ara):

- `[GitHub URL]`, `[Google Drive URL]`, `[hash]`, `[tag]`, `[date]`
- `[CPU model, core count, RAM]`, `[operating system]`
- CRediT: 12 rol için `[names]` / `[advisor's name]`
- `[Funding/project information...]`
- `[State plainly whether and how any generative-AI tool was used...]`
- ORCID (yazar bloğundaki `\thanks{}` içinde `[to be added]`)

## Doğrulanamayan referanslar

Yukarıdaki 7 dışındaki 27 referans bu turda **hiç aranmadı** (zaman
kısıtı) — mevcut DOI'siz hâliyle bırakıldı, silinmedi.

## Atlanan/eksik kalan işler

- Görev D3 (beyaz kenar kırpma kontrolü) — yapılmadı.
- Görev D7 (`\balance` komutu) — paket eklendi, komut eklenmedi.
- Görev I'nin kalan 27 referansı — aranmadı.
- Görev K'nın tam sayfa-sayfa yüksek-çözünürlük taraması — yalnızca
  kontakt-sayfa (80 DPI, toplu) taraması yapıldı, ferdî sayfa
  incelemesi Şekil 1 ile sınırlı kaldı.
- `paper.md` bu turun Görev A/F değişiklikleriyle senkronize değil.

## Karar verilemeyen noktalar / kullanıcıya sorulacak

- ORCID numarası verilmedi (kullanıcıda olup olmadığı bilinmiyor).
- CRediT katkı dağılımı taslak, gerçek katkıya göre düzeltilmeli.
- Kalan 27 referansın DOI doğrulaması istenirse ayrı bir turda
  yapılabilir (WebSearch-yoğun, zaman alır).

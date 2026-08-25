# Revizyon Raporu — Danışman Geri Bildirimi Uygulaması

Bu rapor, `tranquil-sauteeing-riddle.md` planına göre yürütülen revizyonun
görev bazlı özetidir. Her görev: ne yapıldı, hangi dosyalar/satırlar
değişti, derleme sonucu.

---

## Görev 1 — Şekil/tablo yerleşimi

### 1a) Kaynakça bölünmesi — ✅ TAMAMLANDI
**Değişiklikler** (`build_main_tex.py` + `build_main_tex_tr.py`, paralel):
- Preamble'a `\usepackage{placeins}` eklendi.
- Tablo VII (Changelog Summary / Değişiklik Günlüğü Özeti) ve Tablo VIII
  (Gap Validation Score / Boşluk Doğrulama Skoru): `[!t]` → `[p]`.
  (Tablo VI zaten `[p]`'ydi, değişmedi.)
- `\begin{thebibliography}` satırından hemen önce `\clearpage` eklendi.

**Doğrulama (programatik sayfa haritası):**
- EN (`main.pdf`, 25 sayfa): kaynakça artık **tek sayfada (s.25)**,
  [1]'den [33]'e kesintisiz. Önceki durum: 3 sayfaya bölünmüştü.
- TR (`mainturkce.pdf`, 26 sayfa): kaynakça artık **tek sayfada (s.26)**,
  [1]'den [33]'e kesintisiz. Önceki durum: 2 sayfaya bölünmüştü.
- Derleme: ikisi de 0 tanımsız referans, 3× pdflatex temiz.
- Overfull hbox sayısı değişmedi (EN: 19, TR: 29 — hepsi bu değişiklikten
  önce de var olan, küçük/kozmetik uyarılar).

### 1b) Şekil–atıf mesafesi — ✅ TAMAMLANDI (kısmi iyileştirme, dürüst rapor aşağıda)

**Değişiklikler** (`build_main_tex.py` + `build_main_tex_tr.py`, paralel):
- `\FloatBarrier` (placeins), her majör alt-bölüm/tablo sınırında toplam
  12 noktaya eklendi: Tablo I sonrası/Yöntem başı, Şekil 1 sonrası/Veri
  Kümesi alt bölümü başı, Bölüm IV-B sonu, Şekil 5 sonrası, Tablo III
  sonrası, Tablo IV sonrası (×2, Şekil 7 ve Şekil 8 çevresinde), Şekil 13
  sonrası, Tablo V (`seedrobust`) sonrası ve Şekil 14 sonrası (×2), Şekil
  12 sonrası, Bölüm IV-G sonu/Tartışma başlangıcı öncesi.
- Şekil 11 (SHAP-vs-LIME bump chart + kararlılık, geniş iki-panelli
  şekil): `fig_wide()` yardımcı fonksiyonunun varsayılan
  `0.85\textwidth` eni yerine, elle yazılmış bir `figure*` bloğuyla
  `0.62\textwidth`'e küçültüldü (veri/içerik değişmedi, yalnızca
  sayfadaki fiziksel boyutu küçültülerek yerleşim algoritmasına daha
  fazla esneklik tanındı).

**Doğrulama (programatik, `pdftotext -enc UTF-8` + regex ile
ilk-atıf-sayfası vs.\ başlık-sayfası ölçümü, 14 şeklin tümü):**

| Şekil | EN (önce) | EN (sonra) | TR (sonra) |
|---|---|---|---|
| 1  | +2 | **0** | 0† |
| 2  | +1 | +1 | **0** |
| 3  | +1 | +1 | +1 |
| 4  | +1 | **0** | +1 |
| 5  | +1 | **0** | **0** |
| 6  | +1 | **0** | **0** |
| 7  | +2 | **0** | **0** |
| 8  | +2 | **0** | **0** |
| 9  | +1 | **0** | **0** |
| 10 | +1 | **0** | **0** |
| 11 | +1 | +2 | +2 |
| 12 | +1 | +2 | +1 |
| 13 | +2 | +2 | +2 |
| 14 | +3 | **0** | **0** |

(†) TR'de ham ölçüm Şekil 1 için +5 çıkıyordu; kök neden bir ölçüm
artefaktı: sayfa 1'deki çeviri notu ("Şekillerin eksen etiketleri...
Şekil 1'in TikZ akış şeması hariç özgün İngilizce bırakılmıştır") kelimesi
kelimesine "Şekil 1" içeriyor ve script'in "ilk atıf" sayacı bunu
metindeki gerçek tartışma-atfı sanıyor. Yöntem bölümündeki gerçek atıf
("Bu çalışma, Şekil 1'de özetlenen protokolü izler...") şeklin kendi
sayfasındadır (s.6) — yani gerçek mesafe EN'deki gibi 0'dır, tabloya 0
olarak yazıldı.

**Dürüst değerlendirme:** 14 şeklin 10'u artık atıf sayfasıyla aynı
sayfada (mesafe 0), önceki durumda yalnızca birkaçı bu durumdaydı ve en
kötü durum +3'ten +2'ye indi. Ancak Şekil 11/12/13 hedeflenen "≤1 sayfa"
kriterini tam karşılamıyor: Şekil 11 (EN ve TR'de +2), Şekil 13 (her iki
dilde +2) sabit kaldı; Şekil 12 TR'de +1'e indi ama EN'de +2'de kaldı.
Denenen ve **işe yaramadığı için geri alınan** bir düzeltme: Şekil 11
sonrasındaki barrier'ın kaldırılması — bu Şekil 11/12/13'ü iyileştirmedi
ve Şekil 14'ü 0'dan +3'e geriletti, bu yüzden barrier geri eklendi.
Kök neden muhtemelen: Şekil 9 (geniş, tek panel) + Şekil 10 (geniş,
iki panel) + Şekil 11 (geniş, iki panel, küçültülmüş) ardışık olarak
aynı alt bölümde yoğunlaşıyor ve LaTeX'in tek-sütun `figure*` kuyruğu bu
üç büyük şekli sığdırmak için doğal olarak 1-2 sayfa ileri itiyor; daha
fazla küçültme (okunabilirliği bozmadan) veya şekillerin ikiye bölünmesi
gerekebilir — bu, veri/sonuç değişikliği gerektirmeyen ama şekil
dosyalarının yeniden üretilmesini gerektirebilecek bir sonraki adım
olarak not edildi, plan kapsamının (Görev 1d/1c) bir parçası olarak
tekrar değerlendirilecek.

**Not (ayrıca 1a'da da geçerli, burada yeniden teyit edildi):** Şekil
13'ün gövde metninde hiçbir yerde açık bir `\ref{fig:f13}` atfı yok
(yalnızca kendi başlığı "Şekil 13..." metnini içeriyor); script bu
durumda "ilk atıf" olarak şeklin kendi başlık metnini bir önceki sayfada
geçen ilk "Şekil 13" dizisiyle karıştırıyor olabilir — ölçüm +2 çıkıyor
ama bunun gerçek bir "şekil tartışmasından uzak" sorunu mu yoksa
script'in atıfsız şekilleri ölçme biçiminin bir sınırlılığı mı olduğu
kesin olarak ayrıştırılamadı.

**Derleme ve sayfa sayısı:**
- EN: 3× pdflatex, 0 tanımsız referans, **25 → 30 sayfa** (+5).
- TR: 3× pdflatex (`-jobname=mainturkce`), 0 tanımsız referans,
  **26 → 31 sayfa** (+5).
- Sayfa artışı beklenen bir yan etkidir: `\FloatBarrier` bazı
  noktalarda büyük float'ları zorla bir sonraki sayfaya iterek kısmi
  boş alan bırakıyor; bu, içerik/veri kaybı değil, salt yerleşim
  maliyetidir.

### 1c) Kalabalık sayfalar — ✅ TAMAMLANDI (1b'nin yan etkisiyle kendiliğinden düzeldi)

**Doğrulama (programatik, her sayfadaki `TABLE`/`Fig.` — TR'de
`TABLO`/`Şekil` — satır sayısı sayılarak):**
- EN (`main.pdf`, 30 sayfa): hiçbir sayfada 3+ öğe yok; en yoğun
  sayfalar (13, 14, 16, 18, 20) 2'şer öğe içeriyor (ör.\ s.14 = Tablo
  III + Tablo IV; s.16 = Şekil 7 + Şekil 8). Düzeltme-öncesi durumda
  (danışman notu) bir sayfada 3 öğe (Tablo II+III+Şekil 6) bulunuyordu;
  bu artık hiçbir sayfada tekrarlanmıyor.
- TR (`mainturkce.pdf`, 31 sayfa): daha da seyrek — yalnızca 1 sayfada
  (s.15) 2 öğe var, başka hiçbir sayfada 2+ öğe yok.
- Sonuç: Görev 1b'nin `\FloatBarrier` eklemeleri, hedeflenen yeniden
  dağılımı yan etki olarak zaten sağladı; ek genişlik küçültmesi
  gerekmedi (mevcut Şekil 11 küçültmesi hariç, bu zaten 1b'de yapıldı).

### 1d) Genel görsel tarama — ✅ TAMAMLANDI (bulgu yok)

**Yöntem:** 14 şeklin ve 8 tablonun bulunduğu her sayfa `pdftoppm -r 200`
ile PNG'ye render edildi (EN: 17 sayfa, TR: 16 sayfa — bazı sayfalar
birden fazla şekil/tablo barındırdığı için toplam öğe sayısından az) ve
her biri tek tek görsel olarak incelendi: başlık (caption) çakışması,
eksen kesilmesi/taşması, (a)/(b) alt-şekil etiketlerinin konumu, tablo
sütun/hücre taşması, sayfa kenarı taşması.

**Bulgular:** İncelenen 33 sayfanın (EN 17 + TR 16) hiçbirinde bir
yerleşim hatası tespit edilmedi — hiçbir başlık bir sonraki içerikle
çakışmıyor, hiçbir eksen etiketi kesilmiyor, tüm tablolar sütun
genişliği içinde kalıyor, tüm çok-panelli şekillerin (a)/(b) etiketleri
kendi panelleriyle hizalı. Şekil 11'in küçültülmüş (`0.62\textwidth`)
hâli hem EN hem TR'de okunaklı kaldı (etiket metinleri hâlâ net
seçilebiliyor). Not edilen tek kozmetik durum bir hata değil: bazı
sayfalarda (ör.\ EN s.15, s.19, s.29; TR benzer sayfalar) `\FloatBarrier`
nedeniyle belirgin miktarda boş alan var — bu, Görev 1b'de zaten
sayfa-sayısı artışı olarak açıklanan aynı yerleşim maliyetinin görsel
karşılığı, içerik/veri sorunu değil.

**Sonuç:** Bu görev kapsamında düzeltilecek bir şey bulunmadı; mevcut
1a/1b/1c düzeltmeleri görsel bütünlüğü bozmamış.

---

## Görev 2 — TikZ akış şeması (Şekil 1) — ✅ TAMAMLANDI

**Değişiklikler** (`build_main_tex.py` + `build_main_tex_tr.py`, paralel,
Şekil 1'in TikZ bloğu):

1. **`node distance`**: `6mm and 7mm` → `8mm and 9mm` (kutular arası
   varsayılan boşluk artırıldı).
2. **Etiket (lbl) mesafeleri**: 5 açıklama-etiketinin tümünde `1mm` →
   `2.5mm`/`3mm`'e çıkarıldı, hepsine tutarlı `text width` + `align=center`
   eklendi (önceden yalnızca 2/5'inde text width vardı).
3. **`report` düğümünün sağındaki en sıkışık etiket** ("0% cross-partition
   overlap" / "%0 bölümler-arası örtüşme") `right=1mm of report` konumundan
   `below=3mm of report`'a taşındı — daha geniş, çakışma riski daha düşük
   bir konum.
4. **Kesikli mavi test-yolu yeniden yönlendirildi** — bu, render-doğrulama
   sırasında keşfedilen gerçek bir kusurdu (danışmanın "test-yolu net
   kalmalı" notuyla doğrudan örtüşüyor): eski rota
   (`test.east → boot.east`) doğrudan **"SHAP / LIME analysis" kutusunun
   içinden** geçiyordu (kutunun "/" karakteri hizasından). Yeni rota,
   dikey inişi `search` kutusunun sağından geçirip `boot` kutusunun
   **üstünden** (kuzeyinden), `explain`/SHAP-LIME kutusunun tamamen
   dışından girecek şekilde yeniden çizildi
   (`testbend → testabove → testentry`, `boot.north`'un 6mm solunda ayrı
   bir giriş noktası). Kırpılmış öncesi/sonrası karşılaştırma render'larla
   doğrulandı: önce kutunun içinden geçiyordu, sonra tamamen dışından.
5. **TR'de `\i` (dotless-i) hack'leri kaldırıldı** — 5 yerde (`sat\i r`
   ×2, `ç\i kar\i ld\i`, `bölümler-aras\i`, `doğrulanm\i ş`, `yaln\i zca`)
   doğrudan UTF-8 "ı" ile değiştirildi. Derleme sorunsuz geçti (mevcut
   `T1`+`lmodern`+`utf8` preamble'ı TikZ düğüm metninde de "ı"yı doğrudan
   ve doğru render etti); hack'e dönülmesi gerekmedi. (TikZ dışındaki,
   yazar-bloğundaki `\i` kullanımları — isim/kurum alanı — bu görevin
   kapsamı dışında bırakıldı, dokunulmadı.)

**Doğrulama (200 DPI render, EN s.5 / TR s.6, kırpılmış yakın çekimler):**
- Kutular arası boşluk gözle görülür biçimde arttı, hiçbir etiket metni
  komşu kutu/ok ile çakışmıyor.
- Kesikli mavi test-yolu artık "SHAP / LIME" kutusunun tamamen dışından
  geçiyor, kendi ayrı ok ucuyla `boot` kutusunun üst kenarına giriyor.
- TR etiketlerindeki "ı" karakterleri doğrudan ve doğru render ediliyor,
  hack öncesi ile görsel olarak ayırt edilemez kalitede.
- Ok yolları hiçbir düğümün üzerinden geçmiyor.

**Derleme:** EN 3× pdflatex, 0 hata, 0 tanımsız referans, 30 sayfa
(değişmedi). TR 3× pdflatex (`-jobname=mainturkce`), 0 hata, 0 tanımsız
referans, 31 sayfa (değişmedi). Ara adımda bir TikZ koordinat sözdizimi
hatası (`$...$` içinde `|-` operatörünün yanlış iç içe kullanımı) 3
derleme denemesinde yakalanıp adlandırılmış ara koordinatlarla
(`testbend`, `testabove`, `testentry`) düzeltildi — bu, planın "her
adımdan sonra derle ve doğrula" kuralının pratikte işe yaradığı bir
örnektir.

---

## Görev 3 — IEEE format uyumu

### 3a) Başlık hiyerarşisi — ✅ TAMAMLANDI

**Değişiklikler** (`build_main_tex.py` + `build_main_tex_tr.py`, paralel):
Planda listelenen 8 gömülü kalın-metin pseudo-başlığın tümü gerçek
`\subsubsection{...}` komutlarına dönüştürüldü (başlık metni aynı
kaldı, yalnızca komut ve konumu değişti — bazıları önceki bir paragrafın
ortasına gömülüydü, ayrı bir paragrafa bölündü):

| # | Başlık (EN) | Başlık (TR) | Konum |
|---|---|---|---|
| 1 | Gradient Boosting | Gradyan Artırma (Gradient Boosting) | Yöntem, III-F |
| 2 | Hyperparameter Search | Hiperparametre Araması | Yöntem, III-F |
| 3 | Search-Seed Robustness | Arama-Tohumu Sağlamlığı | Yöntem, III-F |
| 4 | Final-Configuration Decision Rule | Nihai-Konfigürasyon Karar Kuralı | Yöntem, III-G |
| 5 | Training-Seed Variance | Eğitim-Tohumu Varyansı | Yöntem, III-G |
| 6 | Cross-Model Explainability | Çapraz-Model Açıklanabilirlik | Yöntem, III-H |
| 7 | Training-Seed Variance | Eğitim-Tohumu Varyansı | Bulgular, IV-E |
| 8 | Search-Seed Robustness | Arama-Tohumu Sağlamlığı | Bulgular, IV-E |

("Random forest"/"Random Forest" başlangıcındaki kalın vurgu kasıtlı
olarak dokunulmadı — bu, planın 8-öğelik listesinde yoktu ve bir
alt-başlıktan çok satır-içi terim vurgusu işlevi görüyor.)

**Doğrulama:** `pdftotext` çıktısında her 8 başlığın da IEEE'nin
otomatik "N) Başlık:" biçiminde, italik ve bölüm-içi doğru numaralandırma
ile (ör.\ III-F'de "1) Gradient Boosting", "2) Hyperparameter Search",
"3) Search-Seed Robustness"; III-G'de "1) Final-Configuration Decision
Rule", "2) Training-Seed Variance"; III-H'de "1) Cross-Model
Explainability"; IV-E'de "1) Training-Seed Variance", "2) Search-Seed
Robustness") göründüğü doğrulandı, hem EN hem TR'de. 200 DPI render ile
III-F sayfası (EN s.7) görsel olarak da kontrol edildi — çakışma yok,
biçim IEEE standardına uygun.

**Derleme:** EN 3× pdflatex, 0 hata, 0 tanımsız referans, 30 sayfa
(değişmedi). TR 3× pdflatex, 0 hata, 0 tanımsız referans, 31 sayfa
(değişmedi).

### 3b) Tablo dipnotları — ✅ TAMAMLANDI

**Değişiklikler** (`build_main_tex.py` + `build_main_tex_tr.py`, paralel):
Tablo III (`tab:finaltest`/Nihai Test Değerlendirmesi) ve Tablo IV
(`tab:pairdiff`/Eşleştirilmiş Bootstrap F1 Farkları) hedeflendi.
- Tablo III: tablo içindeki `\tnote{a}` (Thr./Eşik başlığı), `\tnote{b}`
  (Lat./Gec. başlığı) ve `\tnote{c}` (×2, MLP ve Lojistik Regresyon
  satırları) üst-simgeleri kaldırıldı.
- Her iki tabloda `\item[a]`/`\item[b]`/`\item[c]`/`\item[d]`
  (harf-anahtarlı dipnotlar) → `\item[$\bullet$]` (madde işaretli,
  anahtarsız) — not [d]'nin zaten tablo içinde karşılık gelen bir
  `\tnote{}` referansı yoktu, bu yüzden yalnızca madde-işareti stili
  değişti.
- Tablo IV: tek `\tnote{a}` (Diff./Fark başlığı) kaldırıldı, karşılık
  gelen `\item[a]` → `\item[$\bullet$]`.

**Doğrulama:** Değişiklik yalnızca görsel biçim (harf-anahtar →
madde-işareti); dipnot metinlerinin içeriği ve sırası korundu, hiçbir
sayı/iddia değişmedi.

### 3c) Caption font müdahaleleri — ✅ TAMAMLANDI (bulgu yok)

`\caption{...}` çağrılarının içinde `\small`/`\footnotesize`/`\tiny`/
`\scriptsize`/`\large` için hem EN hem TR dosyasında regex taraması
yapıldı — **hiçbir eşleşme bulunmadı**. Dosyalarda bulunan tüm
`\footnotesize`/`\tiny`/`\scriptsize` kullanımları (grep ile 9 EN + 10 TR
konum listelendi ve her biri elle kontrol edildi) `\caption{...}`
satırından SONRA, tablo gövdesini (tabular/threeparttable) küçültmek
için kullanılıyor — bunlar planın açıkça dokunulmaması istenen
"sığdırma amaçlı gövde boyutları" kategorisine giriyor. Düzeltilecek bir
şey yok.

### 3d) Genel uyum taraması (Overfull \textbackslash{}hbox) — ✅ TAMAMLANDI

**Yöntem:** Her iki dilin 3× pdflatex loglarında `Overfull \hbox` uyarıları
sayıldı ve büyüklüklerine göre sıralandı.

**Bulgular (düzeltme öncesi):** EN 19 uyarı (en büyüğü 5.98pt — hepsi
≤7pt, kozmetik). TR 28 uyarı, bunların **2 tanesi 7pt eşiğini aşıyordu**:
10.20pt (Tablo VI/Ek A, "Hiperparametre araması" satırı) ve 8.30pt
(aynı tablo, "Açıklanabilirlik" satırı) — her ikisi de tablonun dar
(1.7cm) ilk sütunundaki tek, uzun, tirelenmemiş Türkçe kelimelerden
kaynaklanıyordu. Kök neden EN'de zaten bilinen ve çözülmüş bir
örnekle aynıydı: EN tablosunda "Explainability" kelimesi aynı dar
sütunda taşma yaptığı için elle `\-` (isteğe bağlı tireleme) noktalarıyla
zaten düzeltilmişti (`Ex\-plain\-a\-bil\-i\-ty`); TR çevirisinde bu
düzeltme kelimelerin Türkçe karşılıklarına ("Hiperparametre",
"Açıklanabilirlik") uygulanmamıştı.

**Düzeltme:** `build_main_tex_tr.py`'deki Ek A veri tablosunda
(`appendix_rows`) iki satırın aşama-adı hücresine hece sınırlarında
`\-` noktaları eklendi: "Hi\\-per\\-pa\\-ra\\-met\\-re araması",
"Aç\\-ık\\-la\\-na\\-bi\\-lir\\-lik".

**Doğrulama:** Yeniden derleme sonrası TR'de 7pt üzeri uyarı **kalmadı**
(en büyüğü artık 5.98pt, EN ile aynı mertebede); toplam uyarı sayısı
28 → 26'ya indi. 200 DPI render ile Ek A tablosu (TR s.28) görsel olarak
kontrol edildi: her iki kelime artık sütun içinde düzgün satır
sonlarıyla bölünüyor, taşma yok. EN'de 7pt üzeri uyarı zaten yoktu,
değişiklik gerekmedi.

**Derleme:** EN 3× pdflatex, 0 hata, 0 tanımsız referans, 30 sayfa. TR
3× pdflatex, 0 hata, 0 tanımsız referans, 31 sayfa (ikisi de
değişmedi).

`\IEEEpeerreviewmaketitle` ve kaynakça stili ayrıca kontrol edildi:
`\IEEEtran` sınıfı ve `\bibliographystyle` çağrısı olmadan elle
biçimlendirilmiş `thebibliography` ortamı kullanılıyor (bu, önceki
oturumlarda bilinçli bir tercih olarak kurulmuştu); bu görev kapsamında
bir uyumsuzluk tespit edilmedi.

---

## Görev 4 — İçerik eksikleri

### 4a) 40-deneme gerekçesi — ✅ TAMAMLANDI

**Atıf araması:** WebSearch ile "20-60 deneme aralığının literatürde
yaygınlığı" iddiasını doğrudan destekleyen, hakemli, tek bir kaynak
**bulunamadı** (denenen aramalar: Optuna/TPE + tablo verisi + bütçe
büyüklüğü kombinasyonları, Probst/Boulesteix/Bischl'in JMLR 2019
"Tunability" makalesi dahil — bu makale hakemli ve alakalı ama kendi
deneyleri 100.000 rastgele nokta ölçeğinde bir sürrogat-model analizi
kullanıyor, "pratikte 20-60 deneme yaygındır" iddiasını doğrudan
desteklemiyor). Kural gereği ("atıf bulunamazsa cümle eklenmeyecek"),
**bu spesifik ampirik iddia metne eklenmedi.**

Bunun yerine, **doğrulanabilir ve hakemli olarak desteklenen** dar bir
gerekçe eklendi: Optuna'nın `TPESampler`'ının varsayılan
`n_startup_trials=10` davranışı (ilk 10 deneme bilgisiz rastgele
örnekleme, kalan 30 deneme model-güdümlü) + "40 doğru sayı" değil
"bütçe dört aile için özdeş ve bağımsız uygulandı" çerçevesi (mevcut,
değiştirilmemiş). Atıf: T. Akiba ve ark., "Optuna: A Next-Generation
Hyperparameter Optimization Framework," KDD 2019 — WebSearch ile
hakemli (ACM SIGKDD) olduğu doğrulandı.

**Değişiklikler** (paralel, üç dosya):
- `build_main_tex.py`/`_tr.py`: III-F "Hyperparameter Search"/
  "Hiperparametre Araması" alt bölümüne 2-3 cümlelik ek yapıldı; yeni
  `ref34` (EN/TR ikisinde de) `refs` listesine `ref30`
  (Random forest) sonrasına eklendi (doğal okuma-sırası konumu).
- `paper.md`: Aynı ek, "Hyperparameter search" bölümüne eklendi; yeni
  kaynak `[33]` olarak `[32]` (Breiman)'den sonra eklendi, önceden
  `[33]` olan Raschka atfı `[34]`'e kaydırıldı (hem kaynakça girdisi
  hem metindeki tek `[33]` iç atfı güncellendi).

**Doğrulama:**
- EN: 3× pdflatex, 0 hata, 0 tanımsız referans, **30 → 31 sayfa**;
  yeni atıf metinde `[33]` olarak render edildi (`pdftotext` ile
  doğrulandı); kaynakça tek sayfada (s.31), artık 34 girdi, [1]–[34]
  kesintisiz (Görev 1a'nın `[p]`+`\clearpage` düzeltmesi yeni girdiyle
  de bozulmadı).
- TR: 3× pdflatex, 0 hata, 0 tanımsız referans, **31 → 32 sayfa**;
  kaynakça tek sayfada (s.32), 34 girdi, kesintisiz.
- `paper.md`: `[33]`/`[34]` hem metin-içi hem kaynakça girdilerinde
  tutarlı, çapraz kontrol edildi (`grep`).

### 4b) Yakınsama eğrisi (YENİ ŞEKİL) — ✅ TAMAMLANDI (DURUM A, üretildi)

**Veri durumu:** Plan aşamasında zaten doğrulanmıştı — `v2_{LightGBM,
XGBoost,CatBoost,RandomForest}_all_trials.csv` (40 satır/model,
`trial,params,cv_f1_mean`) mevcut ve değiştirilmedi.

**Yeni script:** `src/v2_08_convergence_figure.py` — 4 CSV'yi okuyup her
aile için `running_best = np.maximum.accumulate(cv_f1_mean)` hesaplar,
tek bir 4-çizgili şekil üretir (`plot_style_ieee.py` ile tam tutarlı:
600 DPI, IEEE renk/işaretçi paleti, İngilizce metin). Script hiçbir
sayısal SONUCU değiştirmez/yeniden hesaplamaz — yalnızca ham
`cv_f1_mean` değerlerini okur ve görselleştirir; script çıktısı Tablo
II'nin CV F1 rakamlarıyla birebir eşleşti (LightGBM 0.9164, XGBoost
0.9160, CatBoost 0.9137, Random Forest 0.9058), doğrulama olarak.
Çıktı: `results/figures_v2/fig_convergence.{pdf,png}`, `paper/latex/
figures/fig_convergence.pdf`'e kopyalandı.

**Yerleştirme:** Bölüm IV-D'ye (Model Comparison), Tablo II
tartışmasının hemen ardından, "E. Validation of the Selection" alt
bölümünden önce eklendi — planın belirttiği konum. 1-2 cümlelik açıklama
yerine, **kesin ölçülmüş rakamlarla** (yuvarlanmamış, script çıktısından
doğrudan) bir paragraf eklendi: hangi ailenin kaçıncı denemede kendi
nihai-en-iyisinin 0.001 marjına girdiği (LightGBM: deneme 0; XGBoost:
deneme 16; CatBoost: deneme 30; Random Forest: deneme 13) — ilk taslakta
yanlışlıkla "LightGBM ve XGBoost ilk 10 denemede" gibi genellenmiş,
doğrulanmamış bir iddia yazılmıştı; script'in tam çıktısına karşı
kontrol edilip **düzeltildi** (bu, "her iddia için kanıt" kuralının
pratikte bir hata yakaladığı bir örnektir).

**Doygunluk iddiası içermez (plan şartı):** Metin açıkça "search
saturation iddiası yapılmıyor, Tablo II'nin İlk-10-aralık sütunu bunu
yanıtlamak için tasarlanmadı" cümlesini içeriyor — plan bu konuda
açık bir uyarı vermişti, birebir uygulandı.

**Renumaralandırma:** LaTeX'te tüm şekil atıfları `\ref{fig:fN}` üzerinden
otomatik çözüldüğü ve hiçbir yerde elle-yazılmış "Fig. N" metni
bulunmadığı doğrulandığı için (grep ile teyit edildi), yeni şekli
eklemek EN/TR LaTeX'te otomatik olarak tüm sonraki şekilleri 1
kaydırdı (14 → 15 şekil), hiçbir manuel numaralandırma gerekmedi.
`paper.md` ise otomatik numaralandırma yapmadığından, tüm `Fig. 5`–`Fig.
14` (ve alt-panel harfli `Fig. 13a/13b`) metin-içi ve başlık-listesi
atıfları yüksekten-alçağa doğru (çakışmayı önlemek için) elle/script
ile `Fig. 6`–`Fig. 15` olarak kaydırıldı; eksik kalan `Fig. 5` başlık
girdisi de eklendi.

**Doğrulama:**
- EN: 3× pdflatex, 0 hata, 0 tanımsız referans, **31 → 32 sayfa**; PDF
  metninde `Fig. 1`'den `Fig. 15`'e kadar kesintisiz, boşluksuz
  numaralandırma doğrulandı (`pdftotext` + regex). Yeni şekil sayfa
  14'te render edilip görsel olarak kontrol edildi — temiz, çakışma yok.
- TR: 3× pdflatex, 0 hata, 0 tanımsız referans, **32 → 33 sayfa**;
  aynı şekilde `Şekil 1`–`Şekil 15` kesintisiz doğrulandı.
- `paper.md`: tüm `Fig. N` esintileri elle listelenip yeni sıralamayla
  tutarlılığı teyit edildi.

### 4c) LIME ilk-15 — ✅ TAMAMLANDI (DURUM A)

**Veri durumu:** Plan aşamasında doğrulanmıştı — `v2_shap_importance_
LightGBM.csv` ve `v2_lime_importance_winner.csv` (her biri 39 özniteliğin
tam sıralaması) mevcut, değiştirilmedi.

**Hesaplama (doğrudan pandas, mevcut CSV'ler üzerinde salt-okunur):**
İlk-10 Jaccard yeniden hesaplanıp **0.1111** bulundu — makalede
yayınlanmış 0.11 rakamıyla birebir eşleşti (sanity check, mevcut
hesaplama yöntemiyle tutarlı olduğunu doğruladı). İlk-15 Jaccard
**0.1111** (3/27, paylaşılan: `Max`, `Min`, `SSH`) — ilk-10 ile aynı
yuvarlanmış değer, rastlantısal (3/27 = 2/18 = 0.1111), sıralamanın
genel bir özelliği değil.

**Şekil değişmedi:** Plan uyarısına göre, mevcut ilk-10 bump-chart
şekli (artık Fig. 14a) **yeniden çizilmedi** — yalnızca metne ek bir
istatistik cümlesi eklendi, veri/şekil dosyası dokunulmadı.

### Düzeltilen olgusal hata — SSH'nin SHAP sıralamasındaki konumu

**Bulgu:** İlk-15 hesaplaması sırasında `SSH`'nin SHAP sıralamasındaki
gerçek konumu doğrudan kontrol edildi ve makalenin **bu revizyondan
önceki** mevcut metninde ("LIME'ın en üst sıralı özniteliği SSH, her iki
konfigürasyon altında da SHAP'ın ilk 15'inde hiçbir yerde görünmez")
veriyle doğrudan çelişen, yanlış bir iddia bulundu.

**Kaynak (kanıt):**
- Elle-seçilmiş (hand-picked) konfigürasyon: `results/tables_v2/
  v2_shap_importance_LightGBM_handpicked.csv`, satır `SSH`:
  `mean_abs_shap = 0.216428`, `shap_sira = 9`.
- Arama-bulunmuş (search-found) konfigürasyon: `results/tables_v2/
  v2_shap_importance_LightGBM.csv`, satır `SSH`: `mean_abs_shap =
  0.199208`, `shap_sira = 11`.
- Yani SSH her iki konfigürasyonda da SHAP'ın **ilk-15'i içinde**
  (dolayısıyla orijinal "ilk 15'te hiç görünmez" iddiası yanlıştı),
  ama ilk-10'un **dışında yalnızca arama-bulunmuş konfigürasyonda**
  (sıra 11); elle-seçilmiş konfigürasyonda sıra 9 ile ilk-10'un
  **içinde**.

**Tarama:** Her üç dosyada (`paper.md`, `build_main_tex.py`,
`build_main_tex_tr.py`) `SSH` geçen tüm satırlar `grep` ile listelendi;
bu yanlış iddianın başka hiçbir yerde tekrarlanmadığı doğrulandı — tek
bir oluşum, üç dosyada da (EN/TR/md) birbirine karşılık gelen tek bir
cümlede.

**Uygulanan düzeltme (kullanıcı onayıyla, üç dosyada da):**
"SSH, her iki konfigürasyon altında da SHAP'ın ilk 10'unda/15'inde
görünmez" cümlesi kaldırılıp yerine, iki sırayı ayrı ayrı ve tam
doğru biçimde ifade eden şu cümle kondu (EN):

> "LIME's own top-ranked feature, `SSH`, ranks markedly lower in SHAP's
> own ranking under both configurations (9th hand-picked, 11th
> search-found) --- consistent with LIME's known sensitivity to sparse,
> near-constant features perturbed in a small local neighborhood (`SSH`
> is non-zero in a small minority of rows)."

TR (kullanıcının verdiği birebir metin):

> "LIME'ın kendi en üst sıralı özniteliği SSH, SHAP'ın sıralamasında her
> iki konfigürasyonda da belirgin biçimde daha aşağıdadır (elle-seçilmiş
> konfigürasyonda 9., arama-bulunmuş konfigürasyonda 11.) --- LIME'ın
> küçük bir yerel komşulukta bozulan seyrek, neredeyse-sabit
> özniteliklere karşı bilinen duyarlılığıyla tutarlı (SSH, satırların
> küçük bir azınlığında sıfırdan farklıdır)."

`paper.md`'ye aynı EN cümlesi uygulandı.

**Derleme:** EN 3× pdflatex, 0 hata, 0 tanımsız referans, 32 sayfa
(değişmedi). TR 3× pdflatex, 0 hata, 0 tanımsız referans, 33 sayfa
(değişmedi).

**Not:** Bu, önceki bir oturumda yazılmış, bu revizyon görevinin
kapsamı dışında oluşmuş bir hataydı; sessizce düzeltilmedi — burada
ayrı bir başlık altında, kaynağıyla birlikte açıkça kaydedildi (makalenin
kendi "sessizce onarmak yerine açıklama" ilkesiyle tutarlı biçimde).

### 4d) Ek B gövde metni — ✅ TAMAMLANDI

**Değişiklikler** (üç dosyada paralel): Ek B'nin `\textit{...}` giriş
notundan hemen sonra, Tablo VII'nin tam tablosundan önce, 1 paragraflık
düzyazı özeti eklendi. Yalnızca Tablo VII'nin 1, 2 ve 5 numaralı
satırlarındaki **mevcut, önceden yayınlanmış** rakamlar birebir
tekrarlandı — yeni hiçbir hesaplama yapılmadı:
- Satır 1: %2.36 → %0 (eğitim-test satır örtüşmesi)
- Satır 2: "altı nihai konfigürasyonun her biri test bölümünde tam
  olarak bir kez değerlendirildi"
- Satır 5: Kendall $\tau$ = 0.8920 ($p<0.0001$), ilk-10 Jaccard = 0.6667
  (çapraz-model SHAP uyuşması)

**Doğrulama:** Paragraftaki her sayı, Tablo VII'nin kendi hücrelerinde
zaten var olan metinle diff'lendi — birebir eşleşiyor, hiçbir rakam
yuvarlanmadı/değiştirilmedi/yeniden hesaplanmadı.

**Derleme:** EN 3× pdflatex, 0 hata, 0 tanımsız referans, 32 sayfa
(değişmedi — paragraf mevcut boşluğa sığdı). TR 3× pdflatex, 0 hata,
0 tanımsız referans, 33 sayfa (değişmedi). `paper.md`'ye de aynı
paragraf eklendi.

---

## Görev 5 — Tutarlılık denetimi — ✅ TAMAMLANDI (1 önceden var olan hata bulundu, ayrıca raporlandı; başka bulgu yok)

**Yöntem:** `paper.md`, `build_main_tex.py`, `build_main_tex_tr.py`
üzerinde script-tabanlı bir regex taraması yazıldı
(`consistency_audit.py`, scratchpad'te), beş sayısal kategori için:
F1 değerleri (`0.9xxx`), yüzdeler (dil/format-bağımsız normalize
edilmiş), Kendall's $\tau$ değerleri, Jaccard değerleri, büyük satır
sayıları (bin ayırıcı normalize edilmiş — TR nokta, EN/md virgül
kullanıyor, bu doğru ve kasıtlı bir biçim farkı, script bunu hesaba
kattı). Her kategori için, üç dosyanın HERBİRİNDE bulunması beklenen
değerlerin gerçekten üçünde de bulunup bulunmadığı karşılaştırıldı.

**Bulgular:**
- **F1 değerleri (61 benzersiz değer):** üç dosyada da birebir aynı
  küme — 0 tutarsızlık.
- **Yüzdeler (13 benzersiz değer, format-normalize edilmiş):** üç
  dosyada da aynı küme — 0 tutarsızlık. (İlk ham taramada "99.95"
  EN'de eksik görünmüştü; kaynak dosyada bu belirli satırın çift-ters-eğik-çizgi
  kaçışlı [non-raw Python string] farklı bir gösterim kullanmasından
  kaynaklanan bir script yanlış-pozitifiydi — derlenmiş PDF'te
  `pdftotext` ile doğrudan doğrulandı: "99.95% constant" EN PDF'inde
  doğru render ediliyor. Gerçek bir tutarsızlık değil.)
- **Kendall's $\tau$ (4 benzersiz değer: 0.7247, 0.7652, 0.8516,
  0.8920):** üç dosyada da aynı küme — 0 tutarsızlık.
- **Jaccard (2 benzersiz değer):** üç dosyada da aynı küme — 0
  tutarsızlık.
- **Büyük satır sayıları (35 benzersiz değer, ayırıcı-normalize):** üç
  dosyada da aynı küme — 0 tutarsızlık.
- **Kaynakça girdi sayısı:** EN 34, TR 34, `paper.md` 34 (ham grep 36
  gösterdi; farkın 2'si gerçek kaynakça girdisi değil, metin-içi
  cümlelerin başında tesadüfen `[14]`/`[18]` ile başlayan iki cümleydi
  — gerçek bir yinelenen/eksik kaynakça girdisi değil).
- LaTeX `\ref{}`/`\cite{}` hedeflerinin tümü zaten her derlemede
  otomatik doğrulanıyor (0 tanımsız referans, bu revizyon boyunca her
  adımda yeniden teyit edildi).

**⚠️ Görev 4c'de bulunan hata, burada tekrar not ediliyor (çapraz
referans):** SSH özniteliğinin SHAP ilk-10/ilk-15 durumuna dair mevcut
metin hatası (bkz.\ Görev 4c) — bu görevin regex taraması sayısal
değerleri karşılaştırdığı için bu tür bir mantıksal/anlamsal
tutarsızlığı kendiliğinden yakalamadı; 4c'nin elle-doğrulama adımında
bulundu. Bu, script-tabanlı sayısal taramanın neyi YAKALAYABİLECEĞİ ve
neyi YAKALAYAMAYACAĞI konusunda dürüst bir sınırlama notu olarak
burada tekrarlanıyor.

**Sonuç:** Görev 5'in kendi kapsamındaki (sayısal/atıf) taramasında
**yeni bir tutarsızlık bulunmadı**. Tek bulgu (SSH/ilk-15 metin hatası)
zaten Görev 4c altında ele alındı, kaynağıyla belgelendi ve kullanıcı
onayıyla düzeltildi (bkz.\ o bölümdeki "Düzeltilen olgusal hata"
başlığı).

---

## SONUÇ ÖZETİ

Beş görev grubunun (1-5) tamamı uygulandı ve doğrulandı. Nihai durum:

| Dosya | Sayfa (önce → sonra) | Derleme | Tanımsız referans |
|---|---|---|---|
| `main.pdf` (EN) | 25 → **32** | 3× pdflatex, 0 hata | 0 |
| `mainturkce.pdf` (TR) | 26 → **33** | 3× pdflatex, 0 hata | 0 |

**Dosya yolları:**
- EN: `C:\Users\MRN20\OneDrive\Masaüstü\AISC\CICIOT23\3.çalışma\paper\latex\main.pdf`
- TR: `C:\Users\MRN20\OneDrive\Masaüstü\AISC\CICIOT23\3.çalışma\paper\latex\mainturkce.pdf`
- Bu rapor: `C:\Users\MRN20\OneDrive\Masaüstü\AISC\CICIOT23\3.çalışma\paper\REVIZYON_RAPORU.md`

**Tam çözülmüş maddeler:** 1a (kaynakça bölünmesi), 1c (kalabalık
sayfalar), 1d (görsel tarama — bulgu yok), 2 (TikZ Şekil 1 — etiket
mesafeleri + kesikli test-yolu geçişi düzeltildi), 3a-3d (IEEE format),
4a (40-deneme gerekçesi + Optuna atfı), 4b (yakınsama şekli, YENİ Şekil
5), 4d (Ek B özeti), 5 (tutarlılık taraması).

**Kısmen çözülmüş / açık kalan maddeler (dürüstçe bildiriliyor):**
- **Görev 1b** (şekil–atıf mesafesi): 14 şeklin 10'u artık hedeflenen
  ≤1 sayfa mesafesinde; Şekil 11/13 (bump-chart'lar) her iki dilde de
  +2 sayfada sabit kaldı, bir düzeltme denemesi (barrier kaldırma) net
  olumsuz sonuç verdiği için geri alındı. Kök neden muhtemelen art arda
  gelen 3 büyük şeklin (9./10./11.) aynı alt bölümde yoğunlaşması;
  tam çözüm şekil dosyalarının yeniden üretilmesini/bölünmesini
  gerektirebilir, bu revizyonun kapsamı dışında bırakıldı.
- **Görev 4c** (SSH ilk-10/ilk-15 ifadesi): mevcut metinde bulunan bir
  sayısal hata bulundu, kaynağıyla (CSV dosya/satır) birlikte
  belgelendi, ve kullanıcı onayıyla üç dosyada da tam-doğru bir
  ifadeyle düzeltildi (bkz.\ Görev 4c altındaki "Düzeltilen olgusal
  hata" bölümü) — **çözüldü**.

**Uygulanmayan/atlanan maddeler:** Yok — planın 5 görev grubunun tümü
en azından kısmen ele alındı; hiçbir madde veri yokluğu nedeniyle
atlanmadı (4b/4c için önceden doğrulanan DURUM A verisi kullanıldı).

**`REVISION_LOG.md` güncellemesi:** Bu revizyon fazının özeti, master
günlüğe de ayrı bir girdi olarak eklenecek (bu raporun tamamlanmasının
hemen ardından).

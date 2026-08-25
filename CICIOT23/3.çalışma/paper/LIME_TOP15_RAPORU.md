# LIME Top-15 Raporu — Ek Görev

## 1. Veri nereden alındı

`results/tables_v2/v2_lime_importance_winner.csv` — bu dosya önceki bir
oturumda zaten üretilmiş ve `paper/latex/` build script'lerinde daha önce
(bu ek görevden önce) "ilk-15 Jaccard = 0.11" istatistiğini hesaplamak
için kullanılmıştı, ama **sonucu (tam sıralama) hiçbir zaman makaleye
bir tablo olarak yazılmamıştı** — yalnızca özet istatistik (Jaccard)
metne girmişti. Bu dosya, 39 özniteliğin tamamı için `oznitelik,
mean_abs_lime_weight, lime_sira` sütunlarını içeriyor; nihai
(arama-bulunmuş) LightGBM konfigürasyonu altında, aynı katmanlı
doğrulama örneklemi üzerinde LIME'ın 39 özniteliğin tümü için ürettiği
tam sıralama.

Yeniden hesaplama gerekmedi — mevcut, önceden üretilmiş dosya
doğrudan kullanıldı.

## 2. Üç doğrulama testinin sonucu

Programatik olarak (`python`, pandas/csv ile) çalıştırıldı:

**Test A (ilk 1–10 birebir tutmalı):** ✅ GEÇTİ.
CSV'nin ilk 10 satırı tam olarak: SSH, Min, Max, ece_flag_number,
cwr_flag_number, DHCP, rst_count, IGMP, rst_flag_number, ICMP —
promptun §2.1'de verdiği listeyle birebir aynı sırada.

**Test B (bilinen SHAP-top10 özniteliklerinin LIME sıraları tutmalı):**
✅ GEÇTİ. CSV'den okunan sıralar: HTTP=17, IAT=21, AVG=22, Tot sum=23,
Time_To_Live=24, Std=26, HTTPS=29, psh_flag_number=31 — promptun
§2.2'de verdiği 8 değerin **tamamı** birebir eşleşti.

**Test C (Jaccard aritmetiği):** ✅ GEÇTİ.
LIME ilk-15 ∩ SHAP ilk-15 (promptun §2.3 listesiyle) = tam olarak
`{Max, Min, SSH}` (3 öğe); birleşim = 27; Jaccard = 3/27 = 0.1111 →
makalede zaten yayınlanmış "0.11" rakamıyla birebir tutarlı.

Üç test de geçtiği için veri güvenilir kabul edildi ve doğrudan
kullanıldı.

## 3. LIME sıra 11–15'te bulunan beş öznitelik

```
11. fin_count
12. fin_flag_number
13. syn_flag_number
14. syn_count
15. IRC
```

## 4. §5.4'teki nitelemenin doğruluğu

Prompt taslağı "LIME'ın kalan top-15 yuvaları... neredeyse tamamen
seyrek ikili protokol-bayrağı özniteliklerinden oluşur" diyordu.
Gerçek veriyle kontrol edildi: LIME sıra 4–15'in **on ikisinin
on ikisi de** (`ece_flag_number`, `cwr_flag_number`, `DHCP`,
`rst_count`, `IGMP`, `rst_flag_number`, `ICMP`, `fin_count`,
`fin_flag_number`, `syn_flag_number`, `syn_count`, `IRC`) gerçekten
seyrek/ikili protokol veya TCP-bayrağı gösterge öznitelikleri —
nitelik **"neredeyse tamamen" değil, tamamen** doğru çıktı; makale
metninde bu şekilde (daha güçlü, veriyle tam desteklenen haliyle)
yazıldı: "occupied entirely by sparse, near-binary protocol and
TCP-flag indicator features."

## 5. Yapılanlar

- Bölüm IV-G'ye (`\label{tab:top15}`) yeni, tek-sütunlu bir tablo
  eklendi — SHAP ve LIME'ın tam ilk-15 sıralamalarını yan yana
  gösterir, "Ortak" sütunuyla paylaşılan 3 özniteliği (Max, Min, SSH)
  işaretler. Hem EN hem TR'de, promptun `table[!t]` (tek sütun)
  talimatına uyularak.
- Metin cümlesi, tabloyu referans alacak şekilde yeniden yazıldı
  (§5.2'deki öneriye göre).
- Şekil 14a'nın (bump chart) caption'ına, ilk-15 sıralamaların
  Tablo'da olduğunu belirten tek cümle eklendi (§5.3) — şekil
  yeniden çizilmedi.
- §5.4'teki yorum cümlesi eklendi, veriyle doğrulanmış (§4) haliyle.
- **SSH cümlesine dokunulmadı** — zaten doğru hâlde duruyordu.

### ⚠️ Yan bulgu: TR dosyasında bir Görev A kaçağı bulundu ve düzeltildi

Bu tabloyu eklerken TR kaynağında ("SHAP ve LIME keskin biçimde
uyuşmaz, yapısal olarak farklı (bölme-öncesi-tekilleştirme) bir
protokol altında **daha erken protokol sürümünün bulgusunu
tekrarlayarak**") önceki `AJAN_PROMPT_v2_TAM.md` turunda kaçırılmış bir
v1/v2 anlatı cümlesi bulundu. Kaçırılma nedeni: ifade kaynak dosyada
iki satıra bölünmüştü ("...altında daha" / "erken protokol
sürümünün...") ve önceki turun `grep` tabanlı bitirme-kontrolü
kaynak `.tex` dosyası üzerinde satır-satır çalıştığı için bunu
yakalayamadı (derlenmiş PDF metninde satırlar birleştiği için orada
görünür olurdu, ama o kontrol PDF üzerinde çalıştırılmamıştı).
Bu ek görev sırasında fark edilip düzeltildi. **Bu, geçmişe dönük bir
ders:** bundan sonraki tüm "sıfır sonuç" grep kontrolleri hem kaynak
dosya hem `pdftotext` çıktısı üzerinde ayrı ayrı çalıştırılmalı.

### ⚠️ Yan bulgu: EN dosyasında bir kopya-paragraf hatası bulundu ve düzeltildi

Tabloyu doğru konuma yerleştirirken, `build_main_tex.py`'de **önceden
var olan** (bu ek görevden bağımsız, muhtemelen birkaç oturum önceki
bir refactor'dan kalma) bir değişken-adı hatası ortaya çıktı: Bölüm
IV-G'nin giriş paragrafı (`ivg1`) doğru yerde bir kez render ediliyordu,
ama TTL'nin geriye dönük açıklamasını içeren ayrı bir paragraf
(`ivg4`) yanlışlıkla `p(cp(ivg1))` çağrısıyla render ediliyordu —
sonuç: `ivg1` paragrafı **derlenmiş main.pdf'te iki kez** basılıyor,
`ivg4`'ün kendi asıl içeriği ise (Şekil 9'dan önce) hiç basılmıyordu
(daha sonra kendi doğru yerinde, `ivg3` ile birlikte, zaten ayrıca
basılıyordu — o kısım etkilenmedi). Bu, `pdftotext` ile programatik
olarak doğrulanıp (`grep -c` ile paragraf başlangıcının 2 kez
geçtiği görüldü) düzeltildi; düzeltme sonrası 1 kez geçtiği
doğrulandı. **main.pdf'in daha önceki sürümlerinde bu kopya paragraf
muhtemelen zaten vardı** — bu ek görev bunu tesadüfen ortaya çıkardı.

## 6. Derleme sonucu

| | EN | TR |
|---|---|---|
| Sayfa sayısı (önce → sonra) | 25 → **25** | 25 → **27** |
| Overfull \\hbox (toplam / >5pt) | 20 / **0** | 22 / **0** |
| Tanımsız referans | 0 | 0 |
| Derleme hatası | 0 | 0 |
| Kaynakça kesintisizliği | ✅ tek sayfa, 34 girdi | ✅ tek sayfa, 34 girdi |

TR'nin 2 sayfa büyümesi tabloyla birlikte v1/v2-anlatı düzeltmesinden
ve Türkçenin doğal olarak daha uzun satır dökümünden kaynaklanıyor;
80 DPI toplu sayfa taramasında hiçbir boş/bozuk/izole sayfa
gözlenmedi, kaynakça hâlâ tek sayfada ve kesintisiz.

Tablo, her iki dilde de metin akışının içine (çift sütunlu sayfa
düzeninde tek-sütun genişliğinde) doğal olarak yerleşti — kendi başına
izole bir sayfada değil, metinle aynı sayfada, sağ sütunun üst
kısmında.

## 7. Karar verilemeyen / sorulması gereken noktalar

Yok — üç test de sorunsuz geçti, veri kaynağı net, hiçbir tahmin
yapılmadı.

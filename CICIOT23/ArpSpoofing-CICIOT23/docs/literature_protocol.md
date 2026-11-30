# Faz 5.1 — Literatür Arama Protokolü

*(Bu dosya, ARAMA SONUÇLARINI GÖRMEDEN, aramaya başlamadan ÖNCE yazılmıştır —
prompt.md madde 5.1 gereği. Sonrasında değiştirilmeyecektir; sapmalar varsa
Faz 5 raporunda AYRICA not edilecektir.)*

## Kaynaklar
IEEE Xplore, ScienceDirect, MDPI, SpringerLink, ACM DL, arXiv, Google Scholar
(bu oturumda WebSearch aracıyla erişim; DOI/yayın yeri her kayıt için ayrıca
doğrulanacaktır).

## Tarih aralığı
2020–2026. **İstisna:** temel yöntem makaleleri için tarih sınırı YOK
(SMOTE 2002, LIME 2016, XGBoost 2016, LightGBM 2017, SHAP 2017, Random
Forest 2001, CatBoost 2018 vb. — bu makaleler ne zaman yayımlanmış olursa
olsun dahil edilir, çünkü atıf nedeni "güncellik" değil "yöntemin kaynağı"dır).

## Dahil etme ölçütleri
- Hakemli (peer-reviewed) VEYA yüksek atıflı/tanınmış preprint (örn. arXiv'de
  yayımlanmış ama sonradan hakemli bir venue'de basılmış temel yöntem
  makaleleri — XGBoost/LightGBM gibi)
- İngilizce veya Türkçe
- Tam metne (en azından özet+yöntem+sonuç) erişilebilir
- Aşağıdaki DÖRT eksenden EN AZ birine doğrudan değen

## Hariç tutma ölçütleri
- Hakemden geçmemiş VE atıf almamış ön baskılar (istisna: yukarıdaki temel
  yöntem makaleleri)
- Tam metni hiçbir şekilde doğrulanamayan (sadece başlık/özet görülebilen ve
  içerik teyit edilemeyen) kayıtlar
- Yırtıcı dergi (predatory journal) şüphesi taşıyan yayın yerleri

## Dört eksen ve hedefler

| Eksen | Konu | Hedef aralık | Zorunlu mu |
|---|---|---|---|
| A | ARP Spoofing / MITM tespiti (ML tabanlı) | 8–12 | Hayır (mevcut kaynakça güncellenecek) |
| B | CICIoT2023 veri seti üzerine çalışmalar | 5–8 | **EVET** — aynı veri setiyle konumlandırma şart |
| C | ML model karşılaştırma metodolojisi (sızıntı, adil HP bütçesi, dengesiz veri metrikleri, bootstrap GA) | 5–8 | **EVET** — metodolojik iddianın dayanağı |
| D | Güvenlikte açıklanabilir yapay zeka (SHAP/LIME, kararlılık) | 5–8 | Hayır (mevcut kaynakça genişletilecek) |

**Toplam hedef: 28–40 kaynak.** Son 3 yıl (2024–2026) oranı ≥ %40. Her
eksende en az 5 kaynak. Aynı yazar grubundan 2'den fazla kaynak varsa
gerekçelendirilecek.

## Doğrulama kuralı (Altın Kural #5 — uydurma yasak)
Her künye WEB ARAMASI ile doğrulanacak: başlık, yazar(lar), dergi/konferans,
cilt/sayı, sayfa, yıl, DOI. "Bildirilen skor" ve "veri seti" sütunları
kaynağın kendi metninden (özet veya bulunabilen tam metin) birebir alınacak,
HATIRLAYARAK/TAHMİN EDEREK yazılmayacak. Doğrulanamayan alanlar
**"DOĞRULANAMADI"** olarak bırakılacak — asla "düzeltilmiş gibi" doldurulmayacak.

## Çıktı
- `docs/literature_matrix.csv` (tüm kayıtlar, 16 sütun — bkz. Faz 5.3 spesifikasyonu)
- Bu protokol dosyası (değiştirilmeden)
- Faz 5 raporu: eksen dağılımı, doğrulama durumu, boşluk kanıtı (Tablo I),
  yeterlilik kontrolü

**DUR VE SOR:** Kaynakça kullanıcı onayı alınmadan makaleye (Faz 7) işlenmeyecektir.

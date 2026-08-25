# Faz 5 — B ve C Eksenleri TAMAMLANDI (kontrol noktası raporu)

*(Kullanıcı talimatı: "B ve C tamamlanınca DUR ve bana raporla." Bu rapor o
talimatın karşılığıdır. A ve D eksenleri kullanıcı kararıyla ŞİMDİLİK mevcut
haliyle bırakıldı — bkz. Bölüm 3.)*

## 1. Sonuç özeti

| Eksen | Hedef | Ulaşılan | Durum |
|---|---|---|---|
| **B — CICIoT2023 (ZORUNLU)** | ≥6 | **6** | ✅ Hedefe ulaşıldı |
| **C — ML karşılaştırma metodolojisi (ZORUNLU)** | ≥6 | **6** | ✅ Hedefe ulaşıldı |
| A — ARP/MITM tespiti | 8–12 | 2 | Kullanıcı kararıyla dondu |
| D — Güvenlikte XAI | 5–8 | 4 | Kullanıcı kararıyla dondu |
| Temel yöntem makaleleri | Eksiksiz | 4 (+3 C/D içinde: SMOTE, SHAP, LIME) | ✅ Tamam |
| **TOPLAM (matriste)** | 28–40 | **22** | — |

Tüm 22 kayıt GERÇEK web aramasıyla bulundu, künyesi (yazar/yıl/başlık/
yayın yeri/DOI) ikinci bir kaynakla ÇAPRAZ doğrulandı. Doğrulanamayan alanlar
`"DOĞRULANAMADI"` bırakıldı — hiçbir sayı/künye uydurulmadı (Altın Kural #5).

## 2. Eksen B (CICIoT2023) — 6 kaynak, öne çıkanlar

- **[B1] Neto ve ark. (2023, Sensors)** — veri setinin KAYNAK makalesi.
- **[B2] Chen ve ark. (2024, Sci. Rep.)** — LightGBM+XGBoost+CatBoost karşılaştırması
  ama eşit-bütçeli HP araması YOK, sadece SHAP (LIME yok).
- **[B3] Houichi & Bouhoula (2025, IET Smart Cities)** — RF/XGBoost, tam metin
  erişilemedi (çoğu sütun DOĞRULANAMADI).
- **[B4] Adewole ve ark. (2025, Sensors)** — **EN YAKIN model kümesi**
  (RF+AdaBoost+XGBoost+LightGBM+CatBoost, bizimkiyle neredeyse özdeş).
  **Kritik bulgu:** CICIoT2023'ün TAMAMINDA (45M satır) **24.013.505 (>%53)
  tekrarlanan satır** tespit edip kaldırmışlar — bu, bizim ikili alt-kümemizdeki
  %2,36'lık örtüşmenin (Faz 2.5) neden ÖLÇEK olarak küçük kaldığını (biz zaten
  önceden filtrelenmiş bir alt-kümedeyiz) bağlamsallaştırıyor. Eşit-bütçeli
  HP araması YOK (n_estimators=100 sabit, gerisi varsayılan), CV YOK.
- **[B5] Abd Elaziz ve ark. (2025, Frontiers Big Data)** — CV yok, sızıntı
  tartışılmıyor, açıklanabilirlik YOK.
- **[B6] Asry ve ark. (2025, PLOS ONE)** — dengesizlik için "veri artırma
  GEREKMİYOR" diyorlar (SMOTE kullanmıyorlar) — **bizim Faz 3 kararımızla
  (SMOTE/class_weight kullanılmadı) AYNI YÖNDE bağımsız bir bulgu.**

## 3. Eksen C (metodoloji) — 6 kaynak, öne çıkanlar

- **[C1] Demšar (2006, JMLR)** — çoklu-veri-seti hipotez testi standardı;
  KARŞIT-konumlandırma: bizim tek-veri-seti/büyük-tek-test-seti ayarımızda
  bootstrap GA'nın (Faz 2.1) neden daha uygun olduğunu bu referansla
  KONTRAST kurarak gerekçelendireceğiz.
- **[C2] Kapoor & Narayanan (2023, Patterns)** — 8 sızıntı türü taksonomisi;
  "veri setinde tekrarlanan satırlar" TAM OLARAK bizim Faz 2.5 bulgumuzla
  eşleşiyor.
- **[C3] Chawla ve ark. (2002, JAIR)** — SMOTE'un kaynağı.
- **[C4] Efron (1979, Annals of Statistics)** — bootstrap yeniden örneklemenin
  KAYNAK makalesi; Faz 2.1/4'ün matematiksel temeli.
- **[C5] Davis & Goadrich (2006, ICML)** — PR eğrisinin dengesiz veride
  ROC'tan neden daha bilgilendirici olduğunun TEORİK kanıtı.
- **[C6] Saito & Rehmsmeier (2015, PLOS ONE)** — 58 çalışmanın %67'sinin
  dengesiz veride BİLE yanlış (ROC) metriği birincil seçtiğini gösteren
  ampirik kanıt — bizim F1+PR-AUC kararımızı (decisions.md #33) güçlendiriyor.

## 4. Boşluk kanıtı — artık KISMEN sayısallaştırılabilir

Doğrulanan 6 B-ekseni çalışmasından (B1-B6) **metodoloji sütunları TAM
doğrulanabilen 4'ünde (B1, B2, B4, B5)**:
- **0/4'ü** eşleştirilmiş bootstrap GA kullanıyor (hepsi ya hiç GA vermiyor
  ya da CV std'sini yeterli sayıyor)
- **1/4'ü (B2)** çapraz doğrulama kullanıyor (3-katlı) — ama eşit-bütçeli
  HP araması YOK
- **1/4'ü (B4)** sızıntı/dedup kontrolünü AÇIKÇA raporluyor (ve bulduğu oran
  %53 gibi ÇOK yüksek — bizim %2,36'lık bulgumuzdan çok daha büyük, ki bu da
  onların ham/tam veri setinde çalışmasından kaynaklanıyor)
- **0/4'ü** eşit-bütçeli (≥40 deneme, aynı k-katlı CV) HP araması yapıyor
- **1/4'ü (B2)** açıklanabilirlik kullanıyor, ama SADECE SHAP (LIME yok,
  kararlılık ölçümü yok) — **0/4'ü iki bağımsız açıklayıcıyı karşılaştırıyor
  VEYA kararlılık ölçüyor**

**Taslak cümle (Faz 7'de kullanılacak, N=4 küçük örneklemle sınırlı olduğu
NOT edilerek):** *"İncelenen ve metodolojisi tam doğrulanabilen dört CICIoT2023
çalışmasından sadece biri sızıntı/tekrar kontrolü raporlamakta, sadece biri
çapraz doğrulama kullanmakta, hiçbiri eşit-bütçeli hiperparametre araması
uygulamamakta ve hiçbiri iki bağımsız açıklayıcı yöntemi karşılaştırmamaktadır."*

## 5. Sonraki adım

Kullanıcı talimatı gereği burada DURULDU. Onay alındıktan sonra Faz 3'e
geçilecek (A ve D eksenleri, makale taslağı olgunlaşınca — Faz 7 sırasında —
tamamlanacak, kullanıcının önceki kararı gereği).

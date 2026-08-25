# Tablo I (taslak) — Araştırma Boşluğu Kanıtı (Faz 5.4)

*(prompt.md madde 5.4: Eksen A + B kaynakları, son satır "Bu çalışma".
Kaynak: `docs/literature_matrix.csv`. DOĞRULANAMADI olarak işaretli hücreler
AYNEN korunmuştur — hiçbiri "düzeltilmiş gibi" doldurulmadı, Altın Kural #5.)*

| Ref | Veri seti | Yöntem | Skor | Sızıntı/dedup kontrolü | CV | Ön işleme kararları gerekçeli mi | HP arama adil mi | Açıklanabilirlik |
|---|---|---|---|---|---|---|---|---|
| [A1] Majumder ve ark. 2024/2025 | Kendi topladıkları (12 öz.) | KNN/DT/RF/ANN/DNN/CNN/hibrit | F1≈%99 (eğitim), %99,26 (gerçek-zamanlı) | DOĞRULANAMADI | DOĞRULANAMADI | DOĞRULANAMADI | DOĞRULANAMADI | Yok |
| [A2] Alani ve ark. 2023 (ARP-PROBE) | IoT-ID + SDN-IoT | MLP tabanlı DL | Acc=%99,98 F1=%99,9 | DOĞRULANAMADI | DOĞRULANAMADI | DOĞRULANAMADI | DOĞRULANAMADI | VAR (yöntem DOĞRULANAMADI — SHAP mi LIME mi belirsiz), TEK yöntem, kıyaslama YOK |
| [B1] Neto ve ark. 2023 (kaynak) | CICIoT2023 (33 saldırı) | RF, DNN | İkili RF F1=0,965 | DOĞRULANAMADI | DOĞRULANAMADI | DOĞRULANAMADI | DOĞRULANAMADI | Yok |
| [B2] Chen ve ark. 2024 | NSL-KDD+CICIoT2023 | LightGBM+XGBoost+CatBoost | İkili F1=%99,84 | KISMEN (yöntem belirsiz) | **EVET** (3-katlı) | Kısmen | **HAYIR** | SHAP (TEK yöntem) |
| [B3] Houichi & Bouhoula 2025 | CICIoT2023 | RF/DT/KNN/AdaBoost | RF F1=0,778 (benign) | DOĞRULANAMADI | DOĞRULANAMADI | DOĞRULANAMADI | DOĞRULANAMADI | Yok |
| [B4] Adewole ve ark. 2025 | CICIoT2023 (+CIC-IDS2017) | RF/AdaBoost/XGBoost/LightGBM/CatBoost | İkili XGBoost F1=%98,55 | **EVET** (%53,34 raporlu) | **HAYIR** | Kısmen | **HAYIR** (n_estimators=100 sabit) | Kural çıkarımı (TEK yöntem) |
| [B5] Abd Elaziz ve ark. 2025 | CICIoT2023+N-BaIoT+UNSW | Tab Transformer+EEFO | İkili F1=%99,65 | **HAYIR** | DOĞRULANAMADI | Kısmen | Belirsiz (EEFO grid-search yerine) | Yok |
| [B6] Asry ve ark. 2025 | UNSW+CICIDS2019+CICIoT2023 | XGBoost+LightGBM | Acc=%99,2 F1=%93,55 | **HAYIR** | **EVET** (RFECV) | Kısmen | Kısmen (RandomizedSearchCV, eşit-bütçe belirsiz) | SHAP (TEK yöntem) |
| **Bu çalışma** | **CICIoT2023 (BENIGN+MITM-ArpSpoofing ikili alt-küme)** | **LightGBM (LR/RF/XGBoost/CatBoost/MLP ile eşit-koşullu kıyaslanmış)** | **F1=0,9210 (test, %95 bootstrap GA=[0,9192; 0,9229])** | **EVET (satır-düzeyi %2,36 + sınıf-bazında kırılım + ham-veri kategori karşılaştırması)** | **EVET (5-katlı, Faz 4 + 3-katlı×40-deneme HP araması, Faz 2.2)** | **EVET (HER karar decisions.md'de gerekçe+kanıtla kayıtlı)** | **EVET (4 model, 40 deneme, AYNI 3-fold, arama-uzayı parite tablosu)** | **EVET (SHAP+LIME, AYNI N=1000 örneklem, 20-seed kararlılık ölçümü)** |

## Boşluk cümlesi (N=8 tam matris, N=4 tam-metin-doğrulanabilen alt-küme ile SINIRLI)

*Taslak, Faz 7'de son haline getirilecek:*

> "Tablo I'de özetlenen 8 ilgili çalışmadan (Eksen A+B), metodoloji
> sütunları tam metinle doğrulanabilen DÖRT çalışmadan (B2, B4, B5, B6)
> **sadece ikisi (B2, B6) çapraz doğrulama** kullanmakta, **sadece biri
> (B4) sızıntı/tekrar kontrolünü açıkça raporlamakta**, **hiçbiri eşit-
> bütçeli hiperparametre araması uygulamamakta** ve **hiçbiri iki bağımsız
> açıklayıcı yöntemi karşılaştırmamaktadır** (tamamı en fazla TEK yöntem
> — SHAP veya kural çıkarımı — kullanmaktadır). Kalan dört çalışmanın
> (A1, A2, B1, B3) metodolojik detayları yayınlarında yeterince
> belirtilmediği için değerlendirilememiştir — bu durumun kendisi de
> alanda metodolojik şeffaflığın sınırlı olduğuna işaret etmektedir."

**Dürüstlük notu:** N=8 (veya N=4 tam-doğrulanabilir) küçük bir örneklemdir;
bu KESİN bir literatür-genelinde iddia DEĞİLDİR, TARANAN VE BULUNAN
çalışmalarla SINIRLI bir gözlemdir. Eksen A ve D genişletildiğinde
(Faz 7, kullanıcı kararı) bu tablo ve cümle GÜNCELLENECEKTİR.

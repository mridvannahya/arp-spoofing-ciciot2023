# Faz 3 — Final Konfigürasyon Önerisi (ONAY BEKLİYOR, test setine HENÜZ DOKUNULMADI)

## Öneri

| Karar | Değer |
|---|---|
| **Model** | LightGBM |
| **Hiperparametreler** | `num_leaves=127, learning_rate=0.05, n_estimators=400` (Faz 4'ün EL-SEÇİLMİŞ konfigürasyonu — Optuna'nın bulduğu konfigürasyon DEĞİL, gerekçe aşağıda) |
| **Öznitelik sayısı** | 39 (1. tur, ek öznitelik yok) |
| **Ölçekleyici** | RobustScaler (`results/models/robust_scaler.joblib`) |
| **Karar eşiği** | 0,4633 (F1-optimal, validation) |
| **Dengesizlik stratejisi** | Yok (doğal dağılım) |

## Neden Optuna'nın bulduğu (daha yüksek val F1'li) konfigürasyon DEĞİL, el-seçilmiş?

Faz 2.2'de LightGBM için Optuna'nın bulduğu konfigürasyon TAM veride
val F1=0,9240 verdi — el-seçilmiş konfigürasyonun val F1'i olan 0,9218'den
**+0,0022 daha yüksek**. Buna rağmen el-seçilmiş konfigürasyonu öneriyorum:

1. **Fark, plato analizinde zaten "gürültü düzeyi" olarak nitelendirdiğimiz
   aralığın içinde.** LightGBM'in kendi üst-10 iç varyasyonu (arama
   içi) 0,0007 — el-seçilmiş ile Optuna-bulunan arasındaki 0,0022'lik fark
   bunun ~3 katı, yani TAMAMEN ihmal edilebilir değil ama BÜYÜK bir
   kazanım da değil. Aynı bulgunun (Faz 1'de zaten tespit edilen
   "Optuna vs elle-seçilmiş F1'in 4 haneye kadar aynı çıkması" tesadüfü)
   bir devamı: model bu görevde geniş bir konfigürasyon uzayında ~0,92
   civarı bir performans platosuna sahip.
2. **Altın Kural #6 (mevcut doğru sonuçları yeniden hesaplama):** Faz 2.1
   (bootstrap GA), Faz 2.3 (hata analizi, Cliff's delta/Wasserstein), Faz
   2.4 (SHAP/LIME, kararlılık ölçümü) TAMAMI el-seçilmiş LightGBM modeli
   üzerinde yürütüldü. Optuna-bulunan konfigürasyona geçmek bu ÜÇ ANALİZİN
   TAMAMININ yeniden yapılmasını gerektirir — kazanım (+0,0022 val F1)
   bu maliyeti karşılamıyor.
3. **Tutarlı anlatı:** Makalenin mesajlarından biri tam olarak bu —
   "eşit-bütçeli arama, kazananı DEĞİŞTİRMEDİ ve el-seçilmiş konfigürasyon
   zaten platoya yakındı." El-seçilmiş konfigürasyonda kalmak bu anlatıyı
   GÜÇLENDİRİYOR: "arama yapıldı, doğruladı, model DEĞİŞTİRİLMEDİ" —
   hakemin "aramayı neden yapıp kullanmadınız" sorusuna karşı savunması
   net: kazanım gürültü düzeyinde kaldığı için deterministik/basit seçenek
   korundu, bu METODOLOJİK bir tercih, ihmal değil.

**Alternatif:** Siz isterseniz Optuna-bulunan konfigürasyona geçmemi
isteyebilirsiniz — bu durumda Faz 2.1/2.3/2.4'ü o modelle YENİDEN
çalıştırmam gerekir (ek süre). Varsayılan önerim el-seçilmiş konfigürasyonda
KALMAK yönünde.

## Faz 3'te yapılacaklar (onay sonrası, TEK dokunuş)

1. LightGBM'i (yukarıdaki konfigürasyonla) train'de eğit (zaten eğitilmiş
   halde `results/models/LightGBM.joblib` mevcut — yeniden eğitime gerek
   YOK, Altın Kural #6).
2. Test setinde TEK sefer değerlendir (bu, Faz 2.1'in bootstrap GA'sıyla
   ZATEN yapılmıştı — `phase2_1_bootstrap_ci_per_model.csv`, LightGBM
   F1=0,9210 [%95 GA 0,9192-0,9229] — Faz 3 bu sonucu AYNEN kullanacak,
   test'e İKİNCİ bir dokunuş YAPILMAYACAK).
3. Validation-test farkını raporla (zaten `phase7_final_results.csv`'de
   mevcut: val=0,9218 → test=0,9210, Δ=-0,0008 — aşırı uyum işareti yok).
4. "İki ayaklı seçim" gerekçesini final tabloya işle: F1 üstünlüğü
   (bootstrap GA, sıfırı dışlıyor) + eğitim süresi/model boyutu
   avantajı (Faz 2.2 final tablosu: 7,06s, 6,245MB — 4 model arasında
   en hızlı, rekabetçi boyut).

**Önemli:** Test setine bu üç analizde ZATEN dokunulmuştu (kullanıcının
Faz 1 onayında verdiği açık istisna — "erken risk-değerlendirmesi için").
Faz 3, YENİ bir test-seti dokunuşu DEĞİL, mevcut sonuçların RESMİ
DOĞRULAMA turu olarak ele alınacak — bu netliği onayınızda teyit
etmenizi rica ediyorum.

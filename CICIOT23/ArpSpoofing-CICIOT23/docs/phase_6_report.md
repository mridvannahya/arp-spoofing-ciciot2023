# Faz 6 Raporu — Açıklanabilirlik-Güdümlü İyileştirme (Çalışmanın Asıl Katkısı)

## Kol A — Modeller-Arası Konsensüs Öznitelik Seçimi

**Yöntem:** Faz 4'teki 6 modelin (LR, RF, XGBoost, LightGBM, CatBoost, MLP)
her biri kendi en iyi HP konfigürasyonuyla yeniden eğitildi; her biri için
**permutation importance** (validation'dan 5.000 satırlık stratified
alt-örneklem, n_repeats=5, scoring=F1) hesaplandı. SHAP yerine permutation
importance kullanıldı çünkü SHAP sadece ağaç modellerde native/hızlıdır; LR ve
MLP için farklı bir ölçüt kullanmak metodolojik tutarsızlık yaratırdı.
Permutation importance MODEL-AGNOSTİK olduğundan 6 modele TAMAMEN aynı
yöntemle uygulandı.

**Çarpıcı bulgu:** `Max` özniteliği **6 modelin TAMAMINDA** (LR dahil!) 1.
sırada çıktı — mimari-bağımsız, çok güçlü bir konsensüs sinyali. `Min` de
çoğu modelde üst-3'te. Bu, Faz 5'in SHAP bulgusuyla (Min/Max ilk 2 sırada)
TUTARLIDIR — iki bağımsız yöntem (SHAP + 6-model permutation konsensüsü) aynı
sonuca varmıştır.

**Konsensüs sıralaması (Borda/ortalama sıra, ilk 10):** Max, Min,
Header_Length, psh_flag_number, IAT, HTTPS, Time_To_Live, Std, TCP, HTTP
(tam liste: `results/tables/phase6_consensus_ranking.csv`).

**k-taraması:** Konsensüs üst-k öznitelikle LightGBM yeniden eğitildi
(k=5,10,...,39), F1-optimal eşikle validation'da değerlendirildi:

| k | F1 | FPR | Model boyutu (MB) |
|---|---|---|---|
| 5 | 0.8845 | 0.0147 | 5.275 |
| 10 | 0.9157 | 0.0106 | 5.278 |
| **15** | **0.9183** | 0.0122 | 5.289 |
| 20 | 0.9210 | 0.0125 | 5.294 |
| 25 | 0.9215 | 0.0098 | 5.298 |
| 30 | 0.9216 | 0.0095 | 5.300 |
| 35 | 0.9218 | 0.0092 | 5.302 |
| 39 (tam) | 0.9220 | 0.0098 | 5.304 |

![F1 vs k](../results/figures/phase6_02_f1_vs_k.png)

**Önerilen k=15** (önceden ilan edilen %0.5 tolerans kuralıyla: tam-39'un
F1'ine en yakın en küçük k). F1 eğrisi k=20'den sonra pratik olarak düzleşiyor.

**Dürüst nüans (Altın Kural #6/#7):** Hedeflenen "daha küçük model" kazanımı
**GERÇEKLEŞMEDİ** — LightGBM'in serileştirilmiş model boyutu k=15'te 5.289MB,
k=39'da 5.304MB (fark ~%0.3, ihmal edilebilir). Bunun nedeni: LightGBM'de
model boyutu esas olarak ağaç sayısı/yaprak sayısına bağlıdır, öznitelik
sayısına DEĞİL. **Gerçek kazanım farklı bir yerde**: üretimde bir ağ akışından
TOPLANMASI/HESAPLANMASI gereken öznitelik sayısı 39'dan 15'e (**%61 azalma**)
düşüyor — bu, gerçek zamanlı bir sistemde veri toplama/ön işleme maliyetini
azaltan, ölçülebilir ve dürüst bir kazanımdır; "model boyutu küçüldü" iddiası
YAPILMAMIŞTIR.

## Kol B — "Sınırda Akış" Güven-Skoru Mekanizması

**Yöntem:** Faz 5 hata analizinin bulgusuna (`Time_To_Live` açısından FN/FP'nin
karşı sınıfa benzemesi) dayanarak, olasılık-tabanlı bir güven/belirsizlik
skoru tanımlandı: $\text{margin} = |\text{proba} - \text{eşik}|$. Küçük margin
= model kararsız (karar sınırına yakın).

**Çapraz doğrulama:** En belirsiz %5'lik dilimin medyan TTL'si (89.7), tüm
verinin medyan TTL'sinden (96.9) ve TP'nin (76.0)/TN'nin (99.1) tipik
değerlerinin ARASINDA — beklenen "sınırda" örüntüyle yönsel olarak tutarlı
(güçlü değil ama tutarlı).

**Verim (yield) eğrisi:** Gerçek bir ikincil-sınıflandırıcı SİMÜLE
EDİLMEDİ (kapsam dışı); bunun yerine "en belirsiz X% akışı incelemeye
yönlendirirsem hataların ne kadarını yakalarım" sorusu doğrudan ölçüldü:

| İncelemeye yönlendirilen | Yakalanan hata oranı |
|---|---|
| %1 | %13.18 |
| %5 | **%42.85** |
| %10 | %59.94 |
| %20 | %73.24 |
| %50 | %91.53 |

![Verim eğrisi](../results/figures/phase6_01_borderline_yield_curve.png)

Rastgele seçime göre (referans doğru: %X inceleme → %X hata yakalama) GÜÇLÜ
bir "lift" var — örneğin sadece %5'lik bir inceleme bütçesiyle hataların
%42.85'i yakalanabiliyor (rastgele seçimde beklenen %5'in ~8.6 katı).

**Operasyonel yorum:** Bir savunma sistemi, LightGBM'in en belirsiz kaldığı
küçük bir akış alt-kümesini (ör. %5-10) ikincil bir kontrole (daha yüksek
hassasiyetli bir kural veya insan onayı) yönlendirerek, toplam inceleme
yükünün küçük bir kısmıyla hataların önemli bir bölümünü azaltabilir.

## Özet

| Kol | Sonuç | Durum |
|---|---|---|
| A: Konsensüs öznitelik seçimi | k=15 ile F1 kaybı ihmal edilebilir (%0.4), öznitelik toplama maliyeti %61 azaldı; model boyutu KÜÇÜLMEDİ (dürüstçe raporlandı) | Kısmi başarı |
| B: Sınırda-akış mekanizması | %5 inceleme bütçesiyle hataların %42.85'i yakalanıyor — güçlü, ölçülebilir operasyonel değer | Başarılı |

---
**Karar defteri güncellendi:** `docs/decisions.md` (6 yeni satır).

## Sıradaki faz
Faz 7 — Final Test Seti Değerlendirmesi (TEK dokunuş, test setine bu çalışmada
İLK KEZ erişilecek).

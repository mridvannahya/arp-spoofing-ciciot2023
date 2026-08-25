# Faz 7 Raporu — Final Test Seti Değerlendirmesi (Tek Dokunuş)

## 1. Test Setine Dokunulmadığının Kanıtı

Faz 7 script'i (`src/14_final_evaluation.py`) yazılmadan ÖNCE, kod tabanında
grep taraması yapıldı:

```
grep -rn "test\.csv|test_s\b|X_test|y_test" src/
```

**Sonuç:** `test.csv`, sadece `02_eda.py`'de (Faz 1, split-özet + satır-örtüşme
sızıntı kontrolü için — dokümante edilmiş, sınırlı, karar-etkilemeyen bir
kullanım) ve `pipeline.py`'nin `load_splits()` yardımcı fonksiyonunda (her
scriptin üçünü de yükleyip test'i kullanmadan bırakması) okunmuştur.
`06_model_comparison.py`'de kullanılmadan bırakılmış (hiç okunmamış) bir
`test_s` (ölçeklenmiş kopya) değişkeni bulunup **temizlendi** — zarar yoktu
(sadece transform, hiç değerlendirilmedi) ama şeffaflık için düzeltildi.

**Sonuç: Test setine bu script'ten ÖNCE hiçbir metrik/karar/eşik/hiperparametre
için erişilmemiştir.**

## 2. Değerlendirilen Modeller (Değiştirilmeden, Önceden Belirlenmiş Ayarlarla)

1. **Baseline:** LightGBM, 39 öznitelik (Faz 4), eşik=0.4633 (validation'da bulunmuş)
2. **İyileştirilmiş:** LightGBM, konsensüs k=15 öznitelik (Faz 6 Kol A), eşik=0.4210 (validation'da bulunmuş)

## 3. Final Sonuçlar

| Model | Split | F1 | Precision | Recall | ROC-AUC | PR-AUC | FPR | Accuracy |
|---|---|---|---|---|---|---|---|---|
| Baseline (39 öz.) | validation | 0.9218 | 0.9594 | 0.8870 | 0.9797 | 0.9644 | 0.0105 | 0.9671 |
| **Baseline (39 öz.)** | **test** | **0.9210** | 0.9598 | 0.8852 | 0.9800 | 0.9644 | 0.0104 | 0.9668 |
| İyileştirilmiş (k=15) | validation | 0.9183 | 0.9531 | 0.8859 | 0.9776 | 0.9614 | 0.0122 | 0.9655 |
| **İyileştirilmiş (k=15)** | **test** | **0.9169** | 0.9525 | 0.8839 | 0.9780 | 0.9616 | 0.0124 | 0.9649 |

Naif "hep Benign" tahmini (test): Accuracy=%78.12 (Faz 3'teki metrik gerekçesi
test'te de doğrulandı).

## 4. Sapma Yorumu

- **Baseline F1 sapması (test−validation): −0.0008**
- **k=15 F1 sapması (test−validation): −0.0014**

**Her iki model de test'te validation'a göre marjinal olarak DÜŞTÜ** — bu
beklenen yöndür (validation, esik/model seçiminde kullanıldığı için hafif
iyimser olması normaldir) ve sapmaların büyüklüğü (**<%0.15**) İHMAL
EDİLEBİLİR düzeydedir. **Bu, Faz 3-6 boyunca tüm kararların (ölçekleme, eşik,
model seçimi, k seçimi) SADECE validation'a dayandırılmasının işe yaradığını
ve modelin validation'a "ezberlenmediğini" göstermektedir** — sağlam bir
genelleme kanıtıdır.

## 4.5. Dedup-Duyarlılık Kontrolü (Faz 1'de Vaat Edilmişti)

Faz 1'de "%0.69 satır örtüşmesi" olarak raporlanan sayı, aslında train/test
arasında **benzersiz** (tekil) hash-değeri örtüşmesiydi — bu, tekrarlanan
satırları bir kez sayan, düşük bir tahmindi. Bu fazda GERÇEK satır-düzeyi
örtüşme ölçüldü: test'in **4.764 satırı (%2.36)** train'de birebir aynı
öznitelik değerlerine sahip bir satırla eşleşiyor. Bu satırlar test'ten
çıkarılıp model yeniden değerlendirildiğinde:

| | F1 |
|---|---|
| Tam test (201.865 satır) | 0.9210 |
| Dedup test (197.101 satır) | 0.9166 |
| **Fark** | **−0.0044** |

**Sonuç: örtüşen satırlar sonucu ÖNEMLİ ÖLÇÜDE şişirmiyor** (fark <%0.5) —
LightGBM'in test performansı bir ezberleme artefaktı değil.

## 5. Sonuç

Final model olarak **LightGBM (39 öznitelik, F1=0.9210, test)** önerilir;
kaynak-kısıtlı bir dağıtım senaryosunda **k=15 varyantı** (F1=0.9169, %61 daha
az öznitelik toplama maliyeti) makul bir alternatiftir. Fark (ΔF1=0.0041)
küçüktür ve k=15'in operasyonel avantajı bu farkı haklı çıkarabilir.

---
**Karar defteri güncellendi:** `docs/decisions.md` (3 yeni satır).

## Sıradaki faz
Faz 8 — Makale Yazımı (Giriş, İlgili Çalışmalar, Özet/Abstract, Tartışma,
Sonuç, Ek A).

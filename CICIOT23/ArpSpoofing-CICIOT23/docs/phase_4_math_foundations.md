# Faz 4 — Matematiksel Temeller

Bu belge, çalışmada kullanılan HER yöntemin matematiğini, o yöntemi NEDEN
seçtiğimizi ve modelin/analizin sonucuyla nasıl bağlandığını açıklar.
Denklemler makalenin Bölüm III (Yöntem) ve Ek B'sine aktarılacaktır.
Notasyon: $x \in \mathbb{R}^{39}$ bir akış (flow) örneği, $y \in \{0,1\}$
etiketi (0=Benign, 1=ARP Spoofing), $N$ örneklem sayısı.

---

## 1. Gradyan Artırma (Gradient Boosting) — Genel Çerçeve

Üç kazanan/yakın-yarışan modelin (LightGBM, XGBoost, CatBoost) hepsi bu
ailenin üyesidir; farkları Bölüm 2-4'te.

**Fikir:** modeli tek seferde değil, **ardışık, zayıf öğrenicilerin
(karar ağaçları) toplamı** olarak inşa et:
$$F_M(x) = \sum_{m=1}^{M} \gamma_m h_m(x)$$
Her adımda $h_m$, önceki modelin ($F_{m-1}$) kayıp fonksiyonuna göre
NEGATİF GRADYANINA (fonksiyonel gradyan inişi) en iyi uyan ağaçtır:
$$h_m = \arg\min_h \sum_{i=1}^{N} \left[ -\frac{\partial L(y_i, F_{m-1}(x_i))}{\partial F_{m-1}(x_i)} - h(x_i) \right]^2$$
İkili sınıflandırmada $L$ genelde **log-loss** (lojistik kayıp):
$$L(y, p) = -\left[y \log p + (1-y)\log(1-p)\right], \quad p = \sigma(F(x)) = \frac{1}{1+e^{-F(x)}}$$
**Öğrenme oranı (learning rate/shrinkage)** $\eta$, her ağacın katkısını
küçültür ($F_m = F_{m-1} + \eta \gamma_m h_m$) — aşırı uyumu (overfitting)
frenler, daha fazla ağaç (yüksek $M$) gerektirir ama genelleşmeyi iyileştirir.
Bu bizim arama uzayımızda `learning_rate` (log-uniform, [0.01,0.2]) olarak
aranan parametredir (Faz 2.2).

**NEDEN bu aile bu görevde kazanıyor:** ARP/Benign sınırı DOĞRUSAL DEĞİL
(Bölüm 6'daki Logistic Regression F1=0.5694 — neredeyse rastgele — bunun
DOĞRUDAN kanıtıdır). Ardışık ağaçlar, her adımda ÖNCEKİ modelin
kaçırdığı (yüksek-gradyanlı) örneklere odaklanarak KARMAŞIK, parçalı-doğrusal
olmayan karar sınırlarını modelleyebilir.

**Modern (XGBoost-tarzı) formülasyon — optimal yaprak ağırlığı:** Bölüm 2'de
ayrıntılandırılan ikinci-derece Taylor açılımı $\mathcal{L}^{(t)} \approx
\sum_i [g_i f_t(x_i) + \tfrac12 h_i f_t^2(x_i)] + \Omega(f_t)$'den ($g_i,h_i$:
1. ve 2. türevler, $\Omega$: düzenlileştirme) yola çıkılırsa, SABİT bir ağaç
yapısı (hangi örneğin hangi yaprağa düştüğü belli) için HER yaprağın
$w_j^*$ ağırlığını ANALİTİK OLARAK minimize eden kapalı-form çözüm:
$$w_j^{*} = -\frac{G_j}{H_j + \lambda}$$
($G_j=\sum_{i\in I_j} g_i$, $H_j=\sum_{i\in I_j} h_i$: $j$. yaprağa düşen
örneklerin gradyan/Hessyen TOPLAMLARI, $I_j$: o yaprağa düşen örnek kümesi).
Bu formül, "bir yaprağın tahmini NE OLMALI" sorusuna KAPALI-FORM bir cevap
verir — ardından hangi BÖLMENİN (split) bu optimal ağırlıkla kaybı en çok
azalttığı Bölüm 2'deki Gain formülüyle aranır.

---

## 2. XGBoost — İkinci Derece Taylor Yaklaşımı + Düzenlileştirilmiş Amaç

XGBoost, genel gradyan artırmayı İKİ yönde geliştirir:

**(a) İkinci derece (Newton) yaklaşım:** kayıp fonksiyonu $F_{m-1}(x_i)$
etrafında 2. dereceye kadar Taylor açılımıyla yaklaştırılır:
$$\mathcal{L}^{(m)} \approx \sum_{i=1}^N \left[ g_i h_m(x_i) + \tfrac{1}{2} q_i h_m(x_i)^2 \right] + \Omega(h_m)$$
burada $g_i = \partial L/\partial F_{m-1}(x_i)$ (1. türev/gradyan), $q_i =
\partial^2 L/\partial F_{m-1}(x_i)^2$ (2. türev/Hessyen). Sadece 1. türevi
kullanan standart gradyan artırmaya kıyasla, 2. türev EĞRİLİK bilgisi
katar — optimum adım boyutunu daha DOĞRU tahmin eder, daha AZ ağaçla
yakınsar.

**(b) Düzenlileştirme (regularization):** $\Omega(h) = \gamma T + \tfrac{1}{2}\lambda \|w\|^2 + \alpha\|w\|_1$
($T$=yaprak sayısı, $w$=yaprak ağırlıkları) — AÇIKÇA modelin amaç
fonksiyonuna dahil edilmiştir (çoğu klasik GBM'de yoktur). Bu bizim arama
uzayımızda `reg_alpha` ($\alpha$, L1) ve `reg_lambda` ($\lambda$, L2)
parametreleridir.

**Bölme kazancı (split gain):** bir düğümü $L$ (sol) ve $R$ (sağ) alt
kümelerine bölmenin kazancı:
$$\text{Gain} = \tfrac{1}{2}\left[\frac{G_L^2}{H_L+\lambda} + \frac{G_R^2}{H_R+\lambda} - \frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right] - \gamma$$
($G,H$: ilgili kümedeki $g_i, q_i$ toplamları). Bu formül HER aday bölme
noktası için hesaplanır; **histogram tabanlı** (`tree_method="hist"`,
Faz 2.2'de SABİT tutulan parametre) yaklaşım, sürekli öznitelikleri
önceden $\le 256$ kutuya (bin) ayırarak bu aramayı $O(N)$'den
$O(\text{kutu sayısı})$'na indirir — büyük veri setlerinde (bu çalışmada
train=942.035 satır) pratik zorunluluktur.

**Ağaç büyüme stratejisi:** XGBoost varsayılan olarak **derinlik-bazlı
(depth-wise)** büyür — bir seviyedeki TÜM düğümler bölünmeden bir sonraki
seviyeye geçilmez. `max_depth` bu büyümeyi doğrudan sınırlar.

---

## 3. LightGBM — Yaprak-Bazlı Büyüme + GOSS + EFB (kazananın mimari nedeni)

LightGBM, XGBoost'un histogram fikrini alır ama İKİ kritik farkla:

**(a) Yaprak-bazlı (leaf-wise) büyüme:** her adımda, TÜM ağaçtaki en
YÜKSEK kayıp-azaltımını sağlayacak TEK yaprak bölünür (seviye-bazlı değil).
Aynı yaprak sayısı için LEAF-WISE büyüme genelde DAHA DÜŞÜK kayıp üretir
(çünkü kazancı en yüksek dallara öncelik verir) ama kontrolsüz bırakılırsa
DERİN, dengesiz ağaçlara (aşırı uyum riski) yol açabilir — bu yüzden
`num_leaves` (bu ağacın kapasitesini KISITLAYAN ANA parametre) ve
`max_depth` BİRLİKTE düzenlenir. **`num_leaves` XGBoost/RF/CatBoost'ta
DOĞRUDAN karşılığı OLMAYAN, LightGBM'e ÖZGÜ bir parametredir** — bu yüzden
Faz 2.2'deki arama uzayı tablosunda LightGBM 9, diğerleri 8 parametre ile
arandı (asimetri BİLİNÇLİ ve gerekçeli bırakıldı, dengelenemedi).

**(b) GOSS (Gradient-based One-Side Sampling):** her yinelemede,
GRADYANI büyük olan (yani modelin hâlâ kötü tahmin ettiği) örneklerin
TAMAMI korunur, gradyanı küçük olan (iyi öğrenilmiş) örneklerden ise
KÜÇÜK rastgele bir alt küme örneklenir (ağırlıklandırılarak, sapma
düzeltmesiyle). Bu, bilgi kaybını en aza indirirken eğitim setini
etkin biçimde küçültür → DAHA HIZLI eğitim (bu çalışmada LightGBM'in
9.4s eğitim süresi, karşılaştırılabilir F1'e sahip modellerden [CatBoost
vb.] daha kısa olmasının bir nedeni).

**(c) EFB (Exclusive Feature Bundling):** birbirini SEYREK dışlayan
(nadiren aynı anda sıfırdan farklı olan) öznitelikler TEK bir öznitelikte
BİRLEŞTİRİLİR — öznitelik sayısını fiilen azaltarak histogram oluşturma
maliyetini düşürür. Bu veri setinde HTTP/HTTPS/DNS/SSH/Telnet gibi
protokol bayrakları (çoğu satırda çoğu sıfır) EFB için ideal adaylardır.

**Sonuç — NEDEN LightGBM kazandı (mimari argüman):** leaf-wise büyüme,
EŞİT ağaç/yaprak bütçesinde depth-wise'a göre sistematik olarak daha
düşük eğitim kaybına ulaşır; GOSS+EFB bu kazanımı hesaplama maliyetini
ARTIRMADAN sağlar. Bootstrap GA'da (Faz 2.1) gözlenen küçük ama
istatistiksel olarak ayırt edilebilir üstünlük (F1 farkı=+0.0020,
XGBoost'a karşı), bu mimari farkın ampirik izidir.

---

## 4. CatBoost — Sıralı Artırma (Ordered Boosting) + Simetrik Ağaçlar

**Hedef sızıntısı (target leakage) problemi:** klasik GBM'lerde, bir
örneğin gradyanı, O ÖRNEĞİN DE dahil olduğu bir modelle hesaplanır —
bu, eğitim setinde YAPAY OLARAK İYİMSER (hafif sızıntılı) gradyan
tahminlerine yol açabilir ("prediction shift").

**Sıralı artırma çözümü:** CatBoost, verinin RASTGELE bir permütasyonunu
alır; $i$. örneğin gradyanını hesaplarken SADECE permütasyonda ONDAN
ÖNCE gelen örneklerle eğitilmiş bir modeli kullanır — yani örnek KENDİ
gradyanının hesaplanmasında HİÇBİR ZAMAN dolaylı olarak bile kullanılmaz.
Bu, `random_strength` (bölme skoruna eklenen rastgelelik, bizim arama
uzayımızda aranan parametre) ile daha da güçlendirilir.

**Simetrik (oblivious) ağaçlar:** CatBoost'un ağaçları HER seviyede
AYNI bölme koşulunu (aynı öznitelik + aynı eşik) TÜM düğümlerde kullanır
— bu, ağacı bir KARAR TABLOSUNA indirger, çıkarım (inference) çok
hızlanır ama İFADE GÜCÜ (her dalın bağımsız bölünebildiği XGBoost/
LightGBM ağaçlarına kıyasla) bir miktar kısıtlanır. Bu çalışmada
CatBoost'un F1'inin (0.9150, bootstrap GA) LightGBM/XGBoost'un GERİSİNDE
kalmasının kısmi mimari açıklaması budur.

**`border_count`** (bizim arama uzayımızda `num_leaves`'e kısmi karşılık
verdiğimiz parametre): sürekli özniteliklerin kaç histogram kutusuna
ayrılacağını belirler — XGBoost/LightGBM'in histogram-kutu mantığının
CatBoost karşılığıdır.

---

## 5. Random Forest — Bagging ve Varyans Azaltma

Gradyan artırmadan TAMAMEN FARKLI bir ansambl stratejisi: ağaçlar
ARDIŞIK değil, BAĞIMSIZ ve PARALEL eğitilir, her biri verinin
**bootstrap** (yerine koyarak) örneklemiyle ve öznitelik alt-kümesiyle
(`max_features`).

**Varyans azaltma matematiği:** $B$ tane ÖZDEŞ DAĞILIMLI ama TAM
BAĞIMSIZ OLMAYAN (korelasyon $\rho$) tahminci $T_1,\dots,T_B$'nin
ortalamasının varyansı:
$$\text{Var}\left(\frac{1}{B}\sum_{b=1}^B T_b\right) = \rho\sigma^2 + \frac{1-\rho}{B}\sigma^2$$
$B \to \infty$ iken ikinci terim sıfıra gider ama BİRİNCİ terim ($\rho\sigma^2$)
KALIR — yani ağaçlar arası korelasyon $\rho$ ne kadar düşükse (öznitelik
alt-örneklemesi `max_features` tam olarak BUNUN İÇİNDİR: ağaçları
birbirinden DEKORELE eder), varyans o kadar düşer. Bagging YANLILIĞI
(bias) azaltmaz, sadece VARYANSI azaltır — bu yüzden RF, TEK bir derin
ağaca göre daha kararlıdır ama YETERSİZ ÖĞRENMEYE (underfitting) karşı
gradyan artırma kadar güçlü değildir (RF'nin F1'i=0.9163, bootstrap GA,
üç boosting modelinden düşük — ardışık HATA DÜZELTME mekanizması
YOKTUR).

**Neden ayrıca aranmadan dışlanmadı (Faz 2.2 düzeltmesi):** Faz 2.2'nin
ilk taslağında RF, model boyutu/gecikme dezavantajı gerekçesiyle ARAMA
DIŞI bırakılmıştı; kullanıcı bunu REDDETTİ ("seçilmeme kaynak maliyetine
dayanabilir, aranmama dayanamaz") — RF şimdi AYNI 40-deneme/3-katlı-CV
protokolüyle aranmaktadır (bkz. `results/tables/phase2_2_fair_hp_search_results.csv`).

---

## 6. Lojistik Regresyon — Temel Çizgi (Baseline)

$$P(y=1|x) = \sigma(w^\top x + b) = \frac{1}{1+e^{-(w^\top x+b)}}$$
Parametreler, log-loss'u (Bölüm 1'deki $L$) minimize eden **maksimum
olabilirlik tahmini (MLE)** ile bulunur; $L_2$ düzenlileştirme (`C`
parametresi, ters ceza katsayısı) aşırı uyumu önler.

**NEDEN kasıtlı olarak zayıf bir taban çizgisi:** LR, $w^\top x=\text{sabit}$
biçiminde DOĞRUSAL bir karar sınırı çizer. Bu çalışmadaki F1=0.5694
(bootstrap GA'da TÜM diğer modellerden büyük farkla düşük, Bölüm 2.1),
ARP/Benign ayrımının doğrusal bir hiper-düzlemle YAKALANAMAYACAĞININ
doğrudan ampirik kanıtıdır — ağaç-tabanlı modellerin (parçalı-sabit,
doğrusal-olmayan karar bölgeleri üretebilen) üstünlüğünün NEDEN
GEREKLİ olduğunu gösteren bir kontrol deneyidir, sadece bir "de dahil
edilsin" modeli değildir.

---

## 7. Sınıf Dengesizliği Stratejileri (test edildi, KULLANILMADI — Faz 3 kararı)

**SMOTE (Synthetic Minority Over-sampling):** azınlık sınıfından bir
$x_i$ ve onun $k$-en-yakın-komşularından rastgele biri $x_{zi}$ arasında
DOĞRUSAL ENTERPOLASYON ile sentetik örnek üretir:
$$x_{\text{yeni}} = x_i + u\cdot(x_{zi} - x_i), \quad u \sim \text{Uniform}(0,1)$$
**class_weight='balanced':** kayıp fonksiyonundaki her örneğin ağırlığı
sınıf frekansıyla TERS ORANTILI yapılır: $w_c = N / (K \cdot N_c)$
($K$=sınıf sayısı, $N_c$=$c$ sınıfının örnek sayısı) — azınlık sınıfın
HATALARI kayıp fonksiyonunda daha AĞIR basar.

**NEDEN İKİSİ DE kullanılmadı:** Faz 3'te LightGBM ile 3-yönlü
karşılaştırma yapıldı (decisions.md #31) — "yok" F1=0.9203, class_weight
F1=0.9111 (Recall +0.031 ama FPR neredeyse 3 KAT arttı: 0.0094→0.0252),
SMOTE F1=0.9187. Dengesizlik oranı (%78/%22) AĞIR bir dengesizlik
DEĞİL; ağaç-tabanlı modeller (özellikle boosting, HATALI sınıflandırılan
örneklere zaten ardışık olarak ODAKLANIYOR — Bölüm 1) bu ölçekte doğal
sınıf dağılımıyla YETERLİ sinyali görebiliyor. Bu, "SMOTE ağaç
modellerinde HER ZAMAN kazandırmaz" literatür bulgusuyla TUTARLI bağımsız
bir tekrardır.

---

## 8. Ölçekleyiciler

**StandardScaler:** $z = (x-\mu)/\sigma$ ($\mu$=ortalama, $\sigma$=standart
sapma) — AYKIRI DEĞERLERE duyarlıdır ($\mu,\sigma$ aykırı değerlerden
GÜÇLÜ etkilenir).

**RobustScaler (seçilen):** $z = (x - \text{medyan})/\text{IQR}$
(IQR = 75. yüzdelik − 25. yüzdelik) — medyan ve IQR aykırı değerlere
DUYARSIZDIR (breakdown point %25'e kadar). EDA'da (Faz 1) `Rate`
(0.0002–3.1M), `Variance` (maks 135M) gibi AĞIR çarpık/aykırı-değerli
sütunlar belgelenmişti (decisions.md #30) → RobustScaler teorik olarak
daha uygun; ampirik fark ihmal edilebilir düzeyde kalsa da (LR
F1: standart=0.5466 vs robust=0.5464), TEORİK gerekçe + ağaç
modellerine ZARAR VERMEMESİ (ölçek-bağımsız bölme kuralları) nedeniyle
TÜM modellerde ortak pipeline'da kullanıldı.

**Ölçeklemenin agaç modelleri için NEDEN önemsiz, LIME için NEDEN
ÖNEMLİ olduğu:** ağaç-tabanlı modellerin bölme kuralı ($x_j \le t$)
MONOTON bir dönüşüme (ölçekleme dahil) DUYARSIZDIR — bir özniteliğin
tüm değerlerini aynı sabitle bölmek/çıkarmak, HANGİ örneklerin eşiğin
altında/üstünde kaldığını DEĞİŞTİRMEZ, sadece $t$'nin sayısal değerini
kaydırır. LIME ise ($x$'e YAKINLIK ağırlığı $\pi_x(z)=\exp(-D(x,z)^2/
\sigma^2)$, Bölüm 14) öznitelik uzayında bir MESAFE ($D$, genelde
Öklid) hesaplar — ölçeksiz bir öznitelik (örn. `Variance`, 0-135M
aralığında) mesafe hesabına AŞIRI ağırlıkla girer ve diğer tüm
özniteliklerin etkisini GÖLGELER. Bu yüzden ortak RobustScaler
pipeline'ı LIME'ın anlamlı bir yerel komşuluk tanımlayabilmesi için de
GEREKLİDİR (sadece LR/MLP için değil).

---

## 9. Cliff's Delta — Parametrik-Olmayan Etki Büyüklüğü (Faz 2.3)

**NEDEN parametrik-olmayan (t-testi/Cohen's d DEĞİL):** Cohen's d gibi
parametrik etki büyüklükleri NORMALLİK ve eşit-varyans varsayımlarına
dayanır ($d=(\bar X-\bar Y)/s_{pooled}$, $s_{pooled}$ ortak standart
sapmadır — dağılım simetrik/normal değilse ANLAMINI YİTİRİR). Bizim
hata-analizi özniteliklerimiz (`Min`, `HTTP` vb.) AÇIKÇA normal DEĞİL —
çoğu neredeyse-sabit bir değerde YIĞILMIŞ, seyrek aykırı değerlerle
(Bölüm 2.3'teki `Min` bulgusu tam bu türden bir dağılımdır). Cliff's
delta bu varsayımları YAPMAZ — SIRALAMAYA (rank) dayanır, dağılımın
ŞEKLİNDEN bağımsızdır.

İki grup $X$ ($n_1$ eleman), $Y$ ($n_2$ eleman) için:
$$\delta = \frac{\#\{(i,j): x_i>y_j\} - \#\{(i,j): x_i<y_j\}}{n_1 n_2} \in [-1,+1]$$
Rastgele çekilen bir $X$ değerinin rastgele bir $Y$ değerinden BÜYÜK
olma olasılığı EKSİ küçük olma olasılığıdır — $P(X>Y)-P(X<Y)$.
**Hesaplama:** Mann-Whitney $U$ istatistiği TAM OLARAK
$\#\{x_i>y_j\}+0.5\cdot\#\{x_i=y_j\}$ olduğundan (sıralama-tabanlı,
$O(n\log n)$), $\delta = 2U/(n_1n_2) - 1$ eşitliğiyle VERİMLİ hesaplanır
— $n_1 n_2$ çiftini tek tek saymak (bu çalışmada FN×TN karşılaştırması
için ~791 milyon çift) PRATİK DEĞİLDİR. Yorum eşiği (Romano ve ark.
2006): $|\delta|<0.147$ ihmal edilebilir, $<0.33$ küçük, $<0.474$ orta,
$\ge 0.474$ büyük.

**NEDEN medyan yerine/yanında:** medyan TEK bir sıra istatistiğidir;
delta TÜM dağılımın bağıl sıralamasını karşılaştırır — kuyruktaki
(aykırı) sistematik bir kaymayı da yakalar (bkz. Bölüm 2.3'teki `Min`
bulgusu: medyan 4 grupta BİREBİR AYNI ama delta FP-vs-TN'de +0.213
küçük etki gösteriyor).

---

## 10. Wasserstein-1 Mesafesi (Faz 2.3)

1-boyutlu özel durumda, $X,Y$'nin kümülatif dağılım fonksiyonları
$F_X,F_Y$ olmak üzere:
$$W_1(X,Y) = \int_{-\infty}^{+\infty} |F_X(t)-F_Y(t)|\,dt$$
Sezgisel karşılığı: $X$ dağılımını $Y$'ye dönüştürmek için taşınması
gereken "kütle × mesafe" toplamının MİNİMUMU ("toprak taşıma
mesafesi"). Delta'dan farkı: delta SIRALAMA istatistiğidir (ölçek-
bağımsız), $W_1$ ÖZGÜN BİRİMDE bir mesafedir — "fark ne kadar BÜYÜK"
sorusuna (örn. TTL biriminde kaç birim) cevap verir. Farklı-ölçekli
öznitelikler arası kıyas için $W_1/\text{IQR}$ ile normalize edilir.

---

## 11. Karşılıklı Bilgi (Mutual Information)

$$I(X;Y) = \sum_{x,y} p(x,y)\log\frac{p(x,y)}{p(x)p(y)} = H(Y) - H(Y|X)$$
($H$=Shannon entropisi.) $Y$'yi (etiket) bilmenin, $X$'i (öznitelik)
bilerek KAZANDIĞI belirsizlik azalması. Sürekli değişkenler için
$k$-NN tabanlı (Kraskov) tahminci (`sklearn.feature_selection.
mutual_info_classif`) kullanılır — parametrik bir dağılım varsayımı
GEREKTİRMEZ (bu yüzden doğrusal-olmayan ilişkileri de yakalayabilir),
ama düşük-kardinaliteli/neredeyse-sabit değişkenlerde KARARSIZ
tahminler üretebilir (decisions.md #25 — `Number` özniteliğinde
gözlenen, MI'nin yanıltıcı çıktığı vaka).

**Üst sınır ve near-constant öznitelik elemesiyle bağlantı:** entropi
tanımından (Gibbs eşitsizliği ile) her zaman
$$I(X;Y) \le H(X)$$
doğrudur — yani bir öznitelik $Y$ hakkında $H(X)$'ten (kendi entropisi)
FAZLA bilgi TAŞIYAMAZ. `Number` gibi NEREDEYSE-SABİT bir öznitelik
(%99.95 oranında tek bir değerde, decisions.md #25) DÜŞÜK entropiye
($H(X)\approx 0$, çünkü değer neredeyse hiç DEĞİŞMİYOR) sahiptir; üst
sınır eşitsizliği gereği bu öznitelik $Y$ hakkında da ÇOK AZ bilgi
taşıyabilir — MI tahmincisinin (k-NN tabanlı, düşük-kardinalitede
KARARSIZ) yüksek bir MI değeri RAPORLAMASI, bu TEORİK üst sınırla
ÇELİŞTİĞİ için doğrudan bir KIRMIZI BAYRAK'tır ve tahmincinin
GÜVENİLMEZ olduğunun ek bir kanıtıdır (Cliff's delta=0.000 ve tek-
öznitelik AUC=0.500 ile ZATEN doğrulanmıştı, bkz. decisions.md #25).

---

## 12. VIF (Varyans Şişirme Faktörü)

Her öznitelik $x_j$ İÇİN, onu DİĞER TÜM özniteliklerin doğrusal
kombinasyonu olarak tahmin eden bir regresyon kurulur ($R_j^2$ bu
regresyonun belirlilik katsayısıdır):
$$\text{VIF}_j = \frac{1}{1-R_j^2}$$
$R_j^2 \to 1$ (yani $x_j$ diğerlerinden NEREDEYSE TAM tahmin edilebiliyor,
yüksek çoklu-doğrusal-bağlantı/multicollinearity) iken $\text{VIF}_j \to
\infty$. Öznitelik mühendisliği (Faz 2, `max|ρ|<0.95` ön-test eşiği)
sırasında yüksek VIF/korelasyonlu adaylar (örn. `header_to_size_ratio`,
`AVG`'nin neredeyse kopyası, max|ρ|=0.953) ELENDİ.

**NEDEN ağaç modelleri için VIF, PERFORMANSI değil AÇIKLAMAYI ilgilendirir:**
yüksek çoklu-doğrusallık, bir ağacın TAHMİN gücünü bozmaz — iki öznitelik
neredeyse aynı bilgiyi taşıyorsa ağaç ikisinden BİRİNİ (veya bölünerek
ikisini de kısmen) kullanarak AYNI F1'e ulaşabilir (bkz. Bölüm 6'nın
sonraki notu: `Faz 6`'da `Max` konsensüs sıralamada 1. çıkarken korelasyonlu
komşularının varlığı bunu ENGELLEMEDİ). Ama AÇIKLANABİLİRLİK (Bölüm 13-14)
için sorun BÜYÜKTÜR: SHAP/LIME iki neredeyse-özdeş özniteliğe önemi
KEYFİ biçimde BÖLÜŞTÜREBİLİR (hangi tekrarlanan kopyanın "asıl" katkıyı
aldığı model içi rastgele bölme kararlarına bağlıdır) — bu, "hangi
öznitelik gerçekten önemli" sorusuna İSTİKRARSIZ bir cevap üretir. Bu
yüzden VIF/korelasyon eleme, PERFORMANS için değil, AÇIKLAMANIN
GÜVENİLİRLİĞİ için yapılan bir ön-tedbirdir.

---

## 13. Shapley Değeri ve TreeSHAP (Faz 2.4)

**Oyun teorisi kökeni:** $N$ "oyuncu" (öznitelik) arasında bir "ödülü"
($f(x)$'in tahmini) ADİL paylaştırma problemi. Öznitelik $j$'nin Shapley
değeri:
$$\phi_j = \sum_{S \subseteq \{1,\dots,p\}\setminus\{j\}} \frac{|S|!(p-|S|-1)!}{p!}\left[f_x(S\cup\{j\}) - f_x(S)\right]$$
$j$'nin TÜM olası öznitelik ALT KÜMELERİNE ($S$) eklenmesinin ORTALAMA
MARJİNAL KATKISI (tüm sıralamalar üzerinden ağırlıklı ortalama). Shapley
değeri, oyun teorisinde TEK çözümdür ki aşağıdaki 4 aksiyomu AYNI ANDA
sağlar:
1. **Verimlilik (efficiency):** $\sum_j \phi_j = f(x) - E[f(X)]$ (katkılar
   tam tahmini AÇIKLAR, artık kalmaz).
2. **Simetri:** eşit marjinal katkı yapan iki öznitelik EŞİT $\phi$ alır.
3. **Kuklalık (dummy):** hiçbir marjinal katkısı olmayan öznitelik
   $\phi=0$ alır.
4. **Toplanabilirlik (additivity):** birleşik modellerin Shapley değeri,
   ayrı modellerin Shapley değerlerinin TOPLAMIDIR.

SHAP'ın kaynak makalesi (Lundberg & Lee 2017, [D1]) bu 4 klasik oyun-
teorisi aksiyomunu AÇIKLANABİLİRLİK bağlamına uyarlayıp KENDİ 3 terimiyle
yeniden adlandırır — makalede BU isimlerle anılacak:
- **Yerel doğruluk (local accuracy)** = Verimlilik: açıklama modelinin
  çıktısı, ORİJİNAL modelin o örnek İÇİN tahminiyle TAM eşleşir.
- **Eksiklik (missingness)** = Kuklalık: bir öznitelik GİRDİDE yoksa
  (veya modelde hiç kullanılmıyorsa) katkısı SIFIRDIR.
- **Tutarlılık (consistency):** bir öznitelliğin modeldeki marjinal
  katkısı ARTARSA (veya aynı kalırsa), o özniteliğin Shapley değeri
  ASLA AZALAMAZ — bu, farklı modelleri (örn. LightGBM vs XGBoost)
  Shapley değerleri üzerinden GÜVENLE kıyaslayabilmemizin aksiyomatik
  garantisidir.

**TreeSHAP:** ağaç modellerinde $2^p$ alt küme toplamını NAIF hesaplamak
İMKANSIZDIR ($p=39$ için $2^{39}$); TreeSHAP, ağacın YAPISINI (hangi
örneğin hangi yaprağa düştüğünü İZLEYEN bir polinom-zamanlı algoritma,
$O(TLD^2)$, $T$=ağaç sayısı, $L$=yaprak sayısı, $D$=derinlik) kullanarak
BU DEĞERLERİ TAM (yaklaşıksız) hesaplar — bu çalışmada `shap.
TreeExplainer` ile kullanılan yöntemdir.

---

## 14. LIME — Yerel Doğrusal Vekil Model

$$\xi(x) = \arg\min_{g\in G} \mathcal{L}(f,g,\pi_x) + \Omega(g)$$
$f$=orijinal (kutu-model), $g$=BASİT (doğrusal) bir vekil model, $\pi_x$
= $x$'e YAKINLIK ağırlığı (genelde Gauss çekirdeği: $\pi_x(z)=
\exp(-D(x,z)^2/\sigma^2)$), $\Omega(g)$=$g$'nin karmaşıklık cezası
(kaç öznitelik kullanılabileceğini SINIRLAR, `num_features=39` burada
TÜM özniteliklere izin verildi). Yöntem: $x$ etrafında RASTGELE
PERTURBASYONLAR ($z$) üretilir, $f(z)$ ile etiketlenir, $\pi_x(z)$
ağırlıklı bir ridge regresyonu $g$ bu noktalara UYDURULUR — $g$'nin
katsayıları $x$'in YEREL açıklamasıdır.

**NEDEN SHAP'tan TAMAMEN FARKLI matematik:** SHAP aksiyomatik/oyun-
teorik, TreeSHAP EXACT'tır; LIME PERTURBASYON-TABANLI ve YEREL bir
YAKLAŞIKLIK'tır (rastgele örnekleme + doğrusal regresyon içerir, bu
yüzden SEED'e duyarlıdır — Faz 2.4'teki 20-seed kararlılık ölçümü BU
YÜZDEN gereklidir). İki BAĞIMSIZ yöntemin AYNI özniteliklere işaret
etmesi, açıklamanın bir "yöntem artefaktı" olmadığının kanıtıdır; İKİSİ
AYRIŞIYORSA (bu çalışmada SHAP-LIME Kendall τ≈0.07, anlamsız — Bölüm 2.4),
bu da RAPORLANMASI gereken dürüst bir bulgudur (LIME'ın seyrek/neredeyse-
sabit özniteliklerdeki BİLİNEN kararsızlığına işaret eder — `SSH`
vakası, decisions.md #39).

**YEREL-KÜRESEL ayrımı ve global toplamanın SINIRI:** $\xi(x)$ formülü
TEK BİR $x$ örneği İÇİN yerel bir açıklamadır — LIME doğası gereği
KÜRESEL (global) bir öznitelik önemi TANIMLAMAZ. Bu çalışmada raporlanan
"LIME özniteliklik önemi" (`phase2_4_lime_importance_unified.csv`), N=1000
AYRI yerel açıklamanın $|w|$ katsayılarının ORTALAMASI alınarak elde
edilen bir YAKLAŞIKLIK'tır — SHAP'ın (TreeSHAP, Bölüm 13) aksiyomatik
olarak TUTARLI bir küresel toplamı GARANTİ ETMESİNİN aksine, LIME'ın
küresel toplamı hiçbir aksiyomla GARANTİ EDİLMEZ (N farklı yerel
doğrusal modelin katsayılarını basitçe ortalıyoruz). Bu, makalede
AÇIKÇA yazılacak bir SINIRLAMADIR: **"LIME yerel bir yöntemdir; küresel
toplama bir yaklaşıklıktır."**

---

## 15. Değerlendirme Metrikleri

$$\text{Precision} = \frac{TP}{TP+FP}, \quad \text{Recall} = \frac{TP}{TP+FN}, \quad F_1 = \frac{2\cdot\text{Precision}\cdot\text{Recall}}{\text{Precision}+\text{Recall}}$$
$F_1$, precision/recall'ın HARMONİK ortalamasıdır (aritmetik değil) —
İKİSİNDEN biri ÇOK düşükse $F_1$ de düşük kalır (aritmetik ortalama bunu
gizleyebilir). **NEDEN Accuracy DEĞİL, birincil metrik:** naif "hep
Benign" tahmini validation'da Accuracy=%78.12 verirken ARP sınıfı için
F1=0.0000 (decisions.md #33) — sınıf dengesizliği (%78/%22) nedeniyle
Accuracy TEK BAŞINA YANILTICIDIR.

**ROC-AUC:** $P(\text{proba}(\text{rastgele pozitif}) >
\text{proba}(\text{rastgele negatif}))$ — eşikten BAĞIMSIZ bir sıralama
kalitesi ölçüsü. **PR-AUC:** precision-recall eğrisinin altındaki alan;
dengesiz sınıflarda ROC-AUC'dan DAHA BİLGİLENDİRİCİDİR (negatif sınıf
çoğunluktayken ROC-AUC yanıltıcı derecede iyimser olabilir, çünkü FPR
paydası çok büyük $N$ içerir).

---

## 16. Bootstrap Güven Aralığı (Faz 2.1)

Test seti $\{(x_i,y_i)\}_{i=1}^n$ ($n$=201.865), POPÜLASYONUN TAMAMI
DEĞİL, KENDİSİ DE BİR ÖRNEKLEMDİR. $b=1,\dots,1000$ için, $n$ boyutunda
YERİNE KOYARAK (with replacement) yeniden örneklenir; her $b$'de metrik
(F1 vb.) yeniden hesaplanır → 1000 sayılık ampirik bir dağılım; bu
dağılımın 2.5/97.5. yüzdelikleri **%95 güven aralığıdır** (persentil
yöntemi). **EŞLEŞTİRİLMİŞ (paired) tasarım:** aynı $b$'de TÜM modeller
İÇİN AYNI indeks seti kullanılır — bu, model ÇİFTLERİ arası FARKIN
GA'sını, ORTAK örnekleme gürültüsünü İPTAL EDEREK (varyans azaltarak)
hesaplamayı sağlar.

**NEDEN CV std'sinden FARKLI bir şey ölçüyor:** $k$-katlı CV std'si,
FARKLI eğitim verisiyle eğitilmiş $k$ modelin performans VARYANSINI
(EĞİTİM SÜRECİNİN belirsizliği) ölçer. Bootstrap GA ise TEK, SABİT,
zaten-eğitilmiş bir modelin test seti üzerindeki DEĞERLENDİRME
belirsizliğini ölçer ("bu test setini FARKLI bir örneklemle değiştirseydik
metrik ne kadar değişirdi"). İkisi FARKLI sorulara cevap verir; CV std'si
KÜÇÜK olması (LightGBM, Faz 4: 0.0006), test-farkının da güvenle
ayırt edilebilir olacağı anlamına GELMEZ — bu yüzden Kural #4 gereği
bootstrap GA AYRICA hesaplandı (Faz 2.1).

---

*Bu belge, ilgili scriptlerin (`src/10_error_analysis.py`,
`src/11_bootstrap_ci.py`, `src/09_explainability.py`, `src/12_fair_hp_search.py`)
docstring'lerindeki İLGİLİ bölümlerle TUTARLIDIR; buradaki metin
makalenin Bölüm III/Ek B'sine DOĞRUDAN aktarılabilir.*

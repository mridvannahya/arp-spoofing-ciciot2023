# -*- coding: utf-8 -*-
"""main_turkce.tex'i (Türkçe dil, mainturkce.pdf'in LaTeX kaynağı) derler.
build_main_tex.py'nin (İngilizce özgün, v2/Faz-4 sonrası) BİREBİR AYNI
yapısını izler -- aynı sayılar, aynı atıflar (bibliyografya orijinal
dilinde bırakılır -- akademik gelenek), aynı tablo/şekil verisi; SADECE
düz metin (özet, bölüm gövdeleri, tablo başlıkları, şekil altyazıları,
TikZ etiketleri) Türkçeye çevrilmiştir. Rakam/ondalık biçimi kasıtlı
olarak İngilizce kaynaktaki gibi (nokta-ondalık, virgül-binlik)
BIRAKILMIŞTIR -- bu, binlerce sayı üzerinde yanlışlıkla değer bozma
riskini tamamen ortadan kaldırmak için bilinçli bir çeviri kararıdır.
Bu sürüm, v1 çevirisinin (author-centric İlgili Çalışmalar, eski
sayılar) TAMAMEN yerine v2/Faz-4 içeriğinin (concept-centric İlgili
Çalışmalar, dedup-before-split, arama-tohumu sağlamlığı, eğitim-tohumu
varyansı, çapraz-model SHAP, EK B) çevirisidir.
Çalıştır: python build_main_tex_tr.py  (main_turkce.tex'i doğrudan yazar)
"""
import sys, io, re, os
from md2tex import convert_prose as cp
OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "main_turkce.tex")

W = []
def p(s=""):
    W.append(s)

# ---------------------------------------------------------------- PREAMBLE
p(r"""\documentclass[10pt,conference]{IEEEtran}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{graphicx}
\usepackage{textcomp}
\usepackage{array}
\usepackage{booktabs}
\usepackage{threeparttable}
\usepackage{float}
\usepackage{stfloats}
\usepackage{placeins}
\usepackage[export]{adjustbox}
\usepackage{balance}
\usepackage{tikz}
\usetikzlibrary{shapes.geometric, shapes.symbols, arrows, arrows.meta, positioning, calc, fit, backgrounds}
\definecolor{CBblue}{HTML}{0072B2}
\definecolor{cData}{RGB}{226,236,248}
\definecolor{cDec}{RGB}{253,244,228}
\definecolor{cDecL}{RGB}{203,163, 92}
\definecolor{cTest}{RGB}{232,244,235}
\definecolor{cLine}{RGB}{ 30, 85,150}
\usepackage{multirow}
\usepackage{makecell}
\usepackage{url}
\usepackage[hyphens]{xurl}
\usepackage{hyperref}
\hypersetup{colorlinks=true, linkcolor=black, citecolor=black, urlcolor=black}

% Yerelleştirme: IEEEtran'ın otomatik ürettiği "Abstract" / "Index Terms" /
% "References" sözcüklerini Türkçeye çeviren makrolar -- babel Türkçe dil
% desteği bu sınıfta garanti olmadığından elle geçersiz kılınmıştır.
\renewcommand{\abstractname}{\"{O}z}
\providecommand{\IEEEkeywordsname}{Index Terms}
\renewcommand{\IEEEkeywordsname}{Anahtar Kelimeler}
\renewcommand{\refname}{Kaynaklar}
\renewcommand{\tablename}{TABLO}
\renewcommand{\figurename}{Şekil}
\renewcommand{\appendixname}{EK}

\graphicspath{{figures/}}

% Şekil/tablo yerleşimini gevşet (İngilizce sürümle aynı ayarlar).
\renewcommand{\topfraction}{0.92}
\renewcommand{\bottomfraction}{0.85}
\renewcommand{\textfraction}{0.07}
\renewcommand{\floatpagefraction}{0.85}
\renewcommand{\dbltopfraction}{0.92}
\renewcommand{\dblfloatpagefraction}{0.85}
\setcounter{topnumber}{4}
\setcounter{bottomnumber}{2}
\setcounter{totalnumber}{6}
\setcounter{dbltopnumber}{4}
\setlength{\floatsep}{6pt plus 2pt minus 2pt}
\setlength{\textfloatsep}{8pt plus 2pt minus 2pt}
\setlength{\dblfloatsep}{6pt plus 2pt minus 2pt}
\setlength{\dbltextfloatsep}{8pt plus 2pt minus 2pt}

\begin{document}

\title{CICIoT2023 Üzerinde ARP Sahtekârlığı (ARP Spoofing) Tespiti için Tekrarlanabilir Bir Model Seçim Protokolü: Hiperparametre Adilliği, Bootstrap Güven Aralıkları ve Açıklayıcı Yöntem Uyuşmazlığı}

% TODO(ask): P2-6 -- her iki yazar için ORCID, IEEE/AISC şablonu
% tarafından gerekli ancak bu depoda hiçbir yerde bir ORCID kimliği
% bulunamadı; burada uydurulmamıştır. Varsa, aşağıya yazar başına
% "ORCID: 0000-0000-0000-0000" olarak eklenmelidir. Ayrıca: her iki
% yazar da şu anda bir @gmail.com adresi listeliyor; varsa kurumsal
% (@balikesir.edu.tr) bir adres tercih edilir -- doğrulama beklenirken
% olduğu gibi bırakılmıştır, tahmin edilmek yerine kullanıcıya
% raporlanmıştır.
\author{
\IEEEauthorblockN{Muhammed R\i dvan Nahya\IEEEauthorrefmark{1}, Umut Ayberk Zeybek}
\IEEEauthorblockA{Bilgisayar M\"{u}hendisli\u{g}i B\"{o}l\"{u}m\"{u}\\
Bal\i kesir \"{U}niversitesi\\
Bal\i kesir, T\"{u}rkiye\\
\{ridvannahya, umutayberkzeybek1\}@gmail.com\\
\IEEEauthorrefmark{1}Sorumlu yazar: ridvannahya@gmail.com}
}

\maketitle

\noindent\textit{Bu belge, orijinal İngilizce makalenin ("A Reproducible
Model-Selection Protocol for ARP Spoofing Detection on CICIoT2023:
Hyperparameter Fairness, Bootstrap Confidence Intervals, and Explainer
Disagreement") yazarlar tarafından hazırlanmış, çalışmanın en güncel
(v2, kapsamlı yeniden-çalıştırma sonrası) sürümüne dayanan Türkçe
çevirisidir. Tüm sayısal sonuçlar (F1, kesinlik, duyarlılık, GA, $\tau$,
Jaccard, süre, satır sayısı vb.) özgün İngilizce biçimiyle -- nokta
ondalık ayırıcı, virgül binlik ayırıcı ile -- değiştirilmeden
aktarılmıştır; bu, sayısal değerlerin çeviri sırasında yanlışlıkla
bozulmasını önlemek için bilinçli bir tercihtir. Kaynakça, akademik
gelenek gereği özgün dilinde bırakılmıştır. Şekillerin eksen
etiketleri/açıklamaları da (Şekil 1'in TikZ akış şeması hariç) özgün
İngilizce görsellerdir; bu şekilleri yeniden üretmek bu çevirinin
kapsamı dışındadır.}
\vspace{4pt}
""")

# Şekil yardımcıları -- İngilizce sürümle birebir aynı.
def fig_wide(label, fname, caption):
    p(r"\begin{figure*}[!tbp]")
    p(r"\centering")
    p(r"\includegraphics[width=0.85\textwidth]{" + fname + "}")
    p(r"\caption{" + caption + "}")
    p(r"\label{" + label + "}")
    p(r"\end{figure*}")
    p()

def fig_narrow(label, fname, caption):
    p(r"\begin{figure}[htbp]")
    p(r"\centering")
    p(r"\includegraphics[width=0.92\columnwidth]{" + fname + "}")
    p(r"\caption{" + caption + "}")
    p(r"\label{" + label + "}")
    p(r"\end{figure}")
    p()

# ---------------------------------------------------------------- ÖZ
abstract = r"""ARP spoofing tespit edicileri için raporlanan
başarım literatür genelinde büyük ölçüde değişkenlik gösterir;
genellikle bir skorun daha iyi bir modeli mi yoksa daha az
denetlenmiş bir değerlendirmeyi mi yansıttığını yargılamaya yetecek
metodolojik ayrıntı eksiktir. Bu çalışma,
CICIoT2023 üzerinde tam denetimli bir protokol
yürütür: tam yinelenen satırlar, bölme
\textit{sonrasında} değil \textit{öncesinde} çıkarılır, böylece bölümler
arası tam-yinelenen sızıntı yapısal olarak imkânsız hâle gelir;
altı model ailesi özdeş ön işleme altında karşılaştırılır, dört
ağaç-topluluğu ailesi eşit, yayımlanmış bir bütçe
altında aranıp ikinci bir bağımsız
tohumla tekrar aranarak; kazanan konfigürasyon, model seçimi için bir kez
açılan bir test bölümü üzerinde eşleştirilmiş bootstrap güven
aralığıyla doğrulanır, eğitim-tohumu varyansı bu dondurulmuş
konfigürasyon altında 20 ek yeniden-eğitimle ölçülerek; ve kazanan
model SHAP ve LIME ile, LIME'ın kendi kararlılığı ve
bağımsız eğitilmiş bir rakip modelin kendi SHAP
sıralamasıyla çapraz kontrol edilerek açıklanır. LightGBM en yüksek test F1 skoruna
(0.9190, \%95 GA [0.9170, 0.9209]) ulaşmıştır, XGBoost'a karşı marjı
küçüktür (+0.0008), sıfırdan istatistiksel olarak ayırt edilemez,
ve LightGBM'in kendi 20-tohumlu eğitim gürültüsünün 2.81 katıdır ---
bu, eğitim rastgeleliğini eler, ancak marjın bu bölümün ötesine
genellediğini kurmaz. SHAP'ın öznitelik sıralaması XGBoost'un kendi SHAP
sıralamasıyla güçlü biçimde uyuşur (Kendall $\tau$ = 0.8920), bulguların
tek bir uydurulmuş modelden çok veriyi yansıttığının kanıtı. SHAP ve
LIME, kazanan model için keskin biçimde ayrışır ($\tau \approx -0.01$);
LIME'ın kendi ölçülen yeniden-çalıştırma kararsızlığı (ilk-5 tohum
kararlılığı 0.3743) bu ayrışmayı açıklamaya yeterlidir, bu nedenle
açıklayıcılardan birinin modelle uyuşmazlığı olarak okunmaz."""

p(r"\begin{abstract}")
p(cp(abstract))
p(r"\end{abstract}")
p()
p(r"\begin{IEEEkeywords}")
p("ARP spoofing, CICIoT2023, saldırı tespiti, model seçimi, açıklanabilir yapay zeka, SHAP, LIME, gradyan artırma.")
p(r"\end{IEEEkeywords}")
p()

# ------------------------------------------------------------- BÖLÜM I
p(r"\section{Giriş}")

intro1 = r"""Adres Çözümleme Protokolü (ARP) sahtekârlığı (ARP spoofing), bir
istemcinin kendi MAC adresini başka bir istemcinin --- tipik olarak
varsayılan ağ geçidinin --- IP adresiyle ilişkilendirmek için sahte ARP
yanıtları ürettiği, bağlantı katmanında (link-layer) gerçekleşen bir
saldırıdır; bu, trafiği saldırgan üzerinden yönlendirerek trafiğin
dinlenebildiği, değiştirilebildiği veya düşürülebildiği bir
Ortadaki-Adam (MITM) konumu oluşturur. Saldırı, ARP'nin kimlik
doğrulama eksikliği dışında hiçbir güvenlik açığı gerektirmez, hat
hızında (line rate) çalışır ve çok daha geniş bir MITM saldırı
sınıfının standart ilk adımıdır; bu nedenle ağ-akışı özniteliklerinden
güvenilir biçimde tespit edilmesi, iyi çalışılmış ama hâlâ çözülmemiş
bir makine öğrenmesi problemidir."""

intro2 = r"""Bu problem için raporlanan sonuçları çalışmalar arasında karşılaştırmak
zordur. Bölüm~\ref{sec:related}, ARP spoofing tespiti ve özellikle
CICIoT2023 üzerine en yakın önceki çalışmaları incelemekte ve açıkça
erişilebilir metinden metodolojisi doğrulanabilen çalışmalar arasında,
hem karşılaştırılan her modelde eşit-bütçeli bir hiperparametre araması
hem de test bölümü üzerinde bootstrap tabanlı bir belirsizlik aralığı
raporlayan, ve birden fazla bağımsız açıklanabilirlik yöntemini
karşılaştıran hiçbir çalışma bulunmadığını tespit etmektedir.
(Bölüm~\ref{sec:related}E, bu iddianın kapsamı dışında kalan --- yani
ARP-spoofing-CICIoT2023 ortamı dışındaki --- genel saldırı tespitine
birden fazla açıklanabilirlik yöntemi uygulayan çalışmaları ayrıca
incelemektedir.) Bu literatürdeki daha yüksek raporlanan skorlar, bu
nedenle daha iyi bir sınıflandırıcıdan çok denetlenmesi daha güç bir
değerlendirmeyi yansıtıyor olabilir; ``en iyi model'' iddiası, o iddiaya
ulaşırken neyin denetlendiği ve neyin denetlenmediği bilinmeden
çürütülebilir (falsifiable) değildir."""

intro3 = r"""Bu çalışmanın katkısı yeni bir model veya yeni bir öznitelik değildir.
Bir protokoldür: her ön işleme kararı, belirtilmiş bir alternatife ve
önceden ilan edilmiş bir kabul ölçütüne karşı gerekçelendirilir; dört
ağaç-topluluğu model ailesi, model başına elle seçilmiş tek bir
konfigürasyon yerine özdeş ve yayımlanmış bir hiperparametre bütçesi
altında aranır; model seçimi eşleştirilmiş bir bootstrap güven
aralığıyla doğrulanır --- bu, farklı bir belirsizlik kaynağını ölçen
çapraz doğrulama varyansından, gerekçesiyle birlikte açıkça ayrılır ---
ve seçilen modelin açıklaması, matematiksel olarak birbirinden bağımsız
iki yöntem arasında çapraz kontrol edilir; zayıf yöntemin güvenilirliği
varsayılmak yerine ölçülür. Bu protokolün desteklediği tek cümlelik tez
şudur: CICIoT2023 üzerinde ARP-spoofing tespitine en doğru yaklaşım,
hangi modelin en iyi olduğunu iddia etmek değil, savunulabilir bir
cevaba götüren her kararı gerekçelendirmek, ölçmek ve açıklamaktır ---
kanıt gerektirdiğinde, istatistiksel olarak ayırt edilebilir bir farkın
işlevsel olarak küçük olduğunu kabul etmek dahil."""

intro4 = r"""Bu makalenin geri kalanı şu şekilde düzenlenmiştir. Bölüm~\ref{sec:related},
bu çalışmayı ARP spoofing tespiti, özellikle CICIoT2023, adil model
karşılaştırma metodolojisi ve ağ güvenliğinde açıklanabilir yapay zekâ
üzerine en yakın önceki çalışmalara karşı konumlandırır ve ortaya çıkan
boşluğu nicel olarak ortaya koyar. Bölüm~\ref{sec:method}, veri
hazırlığından açıklanabilirliğe kadar tam protokolü --- ne yapıldığını ve
nedenini, her yöntemin matematiğini metin içinde vererek --- açıklar.
Bölüm~\ref{sec:results}, aynı sırayı izleyerek bulguları raporlar.
Bölüm~\ref{sec:discussion}, kazanan mimarinin neden kazandığını tartışır,
bulguları Bölüm~\ref{sec:related}'de incelenen literatüre karşı
konumlandırır ve bu çalışmanın sınırlılıklarını belirtir.
Bölüm~\ref{sec:conclusion} sonuçlandırır."""

for para in (intro1, intro2, intro3):
    p(cp(para))
    p()

p(cp(r"""Somut olarak, bu çalışmanın katkıları şunlardır:"""))
p(r"\begin{itemize}")
p(r"\item bölme-öncesi tekilleştirme, tam-yinelenen-satır eğitim-test sızıntısını yapısal olarak imkânsız kılar; sıfır kalan bölümler-arası örtüşme, varsayılmak yerine doğrudan doğrulanır (Bölüm~\ref{sec:method}A--B, Bölüm~\ref{sec:results}A);")
p(r"\item eşit, yayımlanmış bir hiperparametre-arama bütçesi, karşılaştırılan dört ağaç-topluluğu ailesinin tümüne özdeş biçimde uygulanır, sağlamlık için ikinci bağımsız bir örnekleyici tohumu altında tekrarlanır (Bölüm~\ref{sec:method}F, Bölüm~\ref{sec:results}D--E);")
p(r"\item test bölümü, model seçimi için bir kez açılır; kazanan konfigürasyon eşleştirilmiş-bootstrap güven aralığıyla doğrulanır ve eğitim-tohumu varyansı, bu dondurulmuş konfigürasyon altında 20 ek yeniden-eğitimle ayrıca ölçülür (Bölüm~\ref{sec:method}A, G, Bölüm~\ref{sec:results}E);")
p(r"\item kazanan modelin açıklaması, matematiksel olarak birbirinden bağımsız iki yöntem (SHAP ve LIME) arasında çapraz kontrol edilir; LIME'ın kendi tohumdan-tohuma kararlılığı varsayılmak yerine ölçülür ve ikinci-sıradaki modele karşı ayrıca bir çapraz-model SHAP kontrolü yapılır (Bölüm~\ref{sec:method}H, Bölüm~\ref{sec:results}G);")
p(r"\item model boyutu, eğitim süresi ve çıkarım gecikmesi, karşılaştırılan altı modelin tümü için her doğruluk ölçütünün yanında raporlanır; Bölüm~\ref{sec:related}B'nin belirttiğine göre bu, Tablo~\ref{tab:related}'de incelenen en yakın önceki çalışmaların hiçbirinde raporlanmamıştır (Tablo~\ref{tab:finaltest}, Bölüm~\ref{sec:results}E).")
p(r"\end{itemize}")
p()

p(cp(intro4))
p()

# ------------------------------------------------------------ BÖLÜM II
p(r"\section{İlgili Çalışmalar}\label{sec:related}")
p(r"""\textit{Bu bölüm, tek tek çalışmalar yerine temalar etrafında düzenlenmiştir
(baskın model aileleri, veri kümesi/doğrulama uygulaması, dengesizlik
işleme, açıklanabilirlik, verimlilik/dağıtım raporlaması ve
tekrarlanabilirlik); her biri, ``X şunu yaptı, Y bunu yaptı'' türü
kronolojik bir listeden çok, atıf gösterilen kanıtla neyin kurulduğu ve
neyin kurulmadığıyla kapanır.}""")
p()
p(r"\subsection{Problem ve Teknik Bağlam}")

iia1 = r"""Adres Çözümleme Protokolü (ARP) sahtekârlığı, yerel ve IoT ağlarında çok
daha geniş bir Ortadaki-Adam saldırı sınıfının düşük maliyetli,
bağlantı-katmanı ön koşuludur; ARP'nin kimlik doğrulama eksikliği
dışında hiçbir güvenlik açığı gerektirmediğinden, hem öğrenme-temelli
olmayan savunmaların~\cite{ref4} hem de makine-öğrenmesi tabanlı
dedektörlerin etkin bir hedefi olmaya devam etmektedir. Bu konuyu ele
alan iki örtüşen çalışma grubu vardır. Birincisi, sınıflandırıcıları
paylaşılan bir kamu kıyaslaması yerine amaca özel toplanmış,
istemci-düzeyi yakalamalar üzerinde değerlendirir~\cite{ref1,ref2,ref3,ref4,ref5,ref6};
bu, raporlanan skorlarını fizibilite açısından bilgilendirici ama
birbirleriyle veya ortak bir veri kümesi üzerine kurulu çalışmalarla
doğrudan karşılaştırılabilir olmaktan çıkarır. İkinci, daha yakın
tarihli çalışma grubu CICIoT2023'ü~\cite{ref7} kullanır; bu, ARP-spoofing
ve genel IoT saldırı tespiti için hızla fiili bir referans noktası hâline
gelmiş, kamuya açık, 33-saldırılı, 105-cihazlı büyük bir IoT kıyaslama
kümesidir~\cite{ref7,ref8,ref9,ref10,ref11,ref12}; bu çalışma ikinci gruba
aittir."""

p(cp(iia1))
p()

p(r"\subsection{Baskın Model Aileleri ve Verimlilik/Dağıtım Boşluğu}")

iib1 = r"""Her iki çalışma grubu genelinde, ağaç-tabanlı topluluklar ve
gradyan-artırma yöntemleri baskın modelleme
tercihidir~\cite{ref1,ref3,ref8,ref9,ref10,ref12}; derin mimariler
(MLP, CNN, LSTM) ikincil, genellikle daha zayıf başarımlı bir
karşılaştırma noktası olarak görünür~\cite{ref1,ref3,ref6} --- bu
çalışmanın kendi altı-aileli karşılaştırmasının da (Bölüm~\ref{sec:results}D)
yalnızca atıf göstermek yerine yeniden ürettiği bir örüntü. Ancak, bu
literatürdeki raporlanan başarım tutarlı biçimde toplu bir doğruluk veya
F1 skoru olarak ifade edilir; \textbf{Tablo~\ref{tab:related}'de incelenen
çalışmalardan hiçbiri model boyutu, eğitim süresi veya çıkarım
gecikmesi/verimini raporlamaz} ve hiçbiri sayıların hangi donanımda
ölçüldüğünü belirtmez. Bir modelin pratik dağıtılabilirliği --- bir kenar
(edge) cihazının bellek bütçesine mi yoksa bir ağın hat-hızı gecikme
gereksinimine mi uyduğu --- bu nedenle, incelenen çalışmaların birçoğu
açıkça IoT ve kenar-benzeri ortamları hedeflemesine
rağmen~\cite{ref2,ref7,ref10,ref11}, bu literatür genelinde ele alınmadan
kalmıştır."""

p(cp(iib1))
p()

p(r"\subsection{Veri Kümeleri, Doğrulama Protokolü ve Sızıntı Boşluğu}")

iic1 = r"""Tablo~\ref{tab:related}'in Bölme/ÇD ve Sızıntı Kontrolü sütunları ikinci
bir örüntüyü görünür kılar: çapraz doğrulama, en yakın on çalışmadan
yalnızca ikisi tarafından raporlanır (\cite{ref8}, \cite{ref12}) ve
yalnızca biri (\cite{ref10}) CICIoT2023'teki satır-düzeyi yinelemeyi
açıkça niceler --- tam, 45-milyon-satırlık dosyanın \%53.34'ünün
yinelenen satırlardan oluştuğunu bularak; bu çalışma bu rakamı
kaynağına kadar izler ve Bölüm~\ref{sec:discussion}B'de kendi,
farklı kapsamlı ölçümüyle, niteliksiz bir karşılaştırılabilirlik
varsaymak yerine uzlaştırır. Kapoor ve Narayanan~\cite{ref14}, makine
öğrenmesi tabanlı bilimde tekrar eden sekiz alan-genel sızıntı örüntüsünü
bağımsız olarak kataloglar; bunlardan biri de ``veri kümelerinde
yinelenenler'' --- kaldırılmamış yinelenen satırlardan kaynaklanan
eğitim/test örtüşmesi bunun doğrudan bir örneğidir. Karşılaştırılan on
çalışmadan hiçbiri, yinelemenin salt kozmetik bir veri-kalitesi
notundan çok sızıntıya dönüştüğü tam nokta olan, eğitim/doğrulama/test'e
bölünmeden \textit{önce} yinelenenleri kaldırdığını raporlamaz."""

p(cp(iic1))
p()

p(r"\subsection{Dengesizlik İşleme ve Değerlendirme Uygulaması}")

iid1 = r"""Sınıf-dengesizliği stratejisi hiç raporlandığında, müdahalesiz
alternatife karşı kontrollü bir karşılaştırma olmadan uygulanır; Asry ve
ark.~\cite{ref12} kısmi bir istisnadır, kendi ortamları için ``veri
artırma gerekli değildir'' bulgusunu bağımsız olarak raporlar --- bu
çalışmanın da farklı bir veri kümesi popülasyonu için, kontrollü üç
yönlü bir karşılaştırma altında (müdahalesiz vs.\ sınıf ağırlıklandırması
vs.\ SMOTE~\cite{ref15}; Bölüm~\ref{sec:results}C) bağımsız olarak
ulaştığı bir sonuç. Değerlendirme tarafında, Dem\v{s}ar~\cite{ref13},
Wilcoxon/Friedman sıra testlerini sınıflandırıcıları \textit{birden
fazla} kıyaslama veri kümesi genelinde karşılaştırmanın standart aracı
olarak kurmuştur --- CICIoT2023 literatürü ve bu çalışma boyunca
kullanılan tek-büyük-test-bölümü tasarımından farklı bir deneysel ortam
--- burada bunun yerine o ortama uygun eşleştirilmiş bir bootstrap güven
aralığı~\cite{ref16} uygun araçtır (Bölüm~\ref{sec:method}G). Davis ve
Goadrich~\cite{ref17} ve Saito ve Rehmsmeier~\cite{ref18}, sınıf
dengesizliği altında kesinlik-duyarlılık eğrilerinin neden ROC
eğrilerinden daha bilgilendirici olduğunu bağımsız olarak kurar --- burada
PR-AUC'nin tercih edilen destekleyici ölçüt olarak raporlanmasının temeli
olarak benimsenmiştir (Bölüm~\ref{sec:method}G) --- \cite{ref18} ayrıca
dengesiz veri üzerindeki çalışmaların çoğunluğunun yine de daha az
bilgilendirici ROC ölçütüne varsayılan olarak yöneldiğini belgeler; bu
örüntü, PR-AUC veya sınıf-başına duyarlılığın Tablo~\ref{tab:related}
genelinde ne kadar tutarsız raporlandığında da görülebilir."""

p(cp(iid1))
p()

p(r"\subsection{Açıklanabilirlik: Tek-Yöntemli Raporlama ve Kararlılık Boşluğu}")

iie1 = r"""SHAP~\cite{ref21} ve LIME~\cite{ref22}, bu çalışmada karşılaştırılan iki
açıklanabilirlik yöntemidir (matematiksel temeller Bölüm~\ref{sec:method}H'de).
En yakın on çalışmadan dördü bir tür açıklama raporlar
(\cite{ref2} kendi dedektörüne eklenmiş tek bir XAI yöntemi,
\cite{ref8} ve \cite{ref12} yalnızca SHAP, \cite{ref10} kural
çıkarımı), ve hiçbiri birbirine karşı karşılaştırılan iki bağımsız
sonradan-açıklama (post-hoc) yöntemi raporlamaz. Gaspar ve ark.~\cite{ref24} ve Hermosilla
ve ark.~\cite{ref25} --- ARP-spoofing-CICIoT2023 kapsamının dışında ama
genel soruyla doğrudan ilgili --- SHAP ve LIME'ı saldırı tespitine
birlikte uygular (sırasıyla bir IoT çok katmanlı algılayıcısı ve
UNSW-NB15 üzerinde XGBoost/TabNet için) ve iki yöntemi birbirini
tamamlayıcı olarak sunar; ancak ikisi de Visani ve ark.~\cite{ref23}
tarafından özellikle LIME için tanıtılan türden nicel bir
çalıştırmadan-çalıştırmaya kararlılık kontrolü raporlamaz, bu nedenle
yayımlanmış metinlerinden kendi SHAP--LIME uyuşması veya uyuşmazlığının
LIME'ın kendi kararsızlığıyla karıştırılıp karıştırılmadığı belirlenemez
--- bu çalışmanın tasarımının (Bölüm~\ref{sec:method}H, \ref{sec:results}G)
çözmek üzere kurulduğu bir ayrım --- ve Mohale ve Obagbuwa'nın sistematik
derlemesinin~\cite{ref26} nitel düzeyde bağımsız olarak doğruladığı bir
ayrım: LIME'ın ``birden fazla veri kümesi veya daha büyük sistemler
genelinde uygulandığında tutarsızlıklar'' eğilimini belgelenmiş bir
sınırlılık olarak tanımlar, ancak bunu niceleyen veya ortaya çıkan
uyuşmazlığı kontrollü bir örneklem altında bağımsız bir açıklayıcıya
karşı karşılaştıran bir çalışmaya atıf yapmadan."""

p(cp(iie1))
p()

p(r"\subsection{Tekrarlanabilirlik ve Bu Çalışmanın Konumlandırılması}")

iif1 = r"""En yakın on çalışmadan hiçbiri bir tohum manifestosu, bir bölme
belirtimi veya karşılaştırılan her modelde eşit-bütçeli bir
hiperparametre araması yayımlamaz ve hiçbiri kendi hiperparametre
aramasının sonucunun bağımsız arama tohumları genelinde kararlı olup
olmadığını sınamaz. Cawley ve Talbot'un hakemli sonucu~\cite{ref20} ---
bir model-seçim ölçütündeki yüksek \textit{varyansın} tek başına seçimde
aşırı uyuma yol açmaya yeterli olduğu --- bu çalışmanın kendi
eşit-bütçeli aramasındaki (Bölüm~\ref{sec:results}D, \ref{sec:discussion}A)
planlanmamış bir bulguyu temellendirir: adillik-denetimli eşit bir
\textit{bütçe} bir yanlılık kaynağını kontrol eder, ancak bu riski tek
başına ortadan kaldırmaz; bu çalışmanın protokolünün, bu doğrudan
kontrol olarak aynı aramanın ikinci, bağımsız-tohumlu bir tekrarını
(Bölüm~\ref{sec:method}F) eklemesinin tam olarak nedeni budur."""

p(cp(iif1))
p()

iif2 = r"""\textbf{Tablo~\ref{tab:related}, bu çalışmayı yukarıda belirlenen en yakın
on çalışmaya karşı konumlandırır} (tüm kaynakça genelinde daha geniş,
$\sim$30-kaynaklı bir derleme yukarıdaki örüntü iddialarını
temellendirmiştir; Tablo~\ref{tab:related}'in kendisi yalnızca görev,
veri kümesi veya yöntem bakımından doğrudan karşılaştırılabilir alt
kümeyi listeler). Metodolojisi açıkça erişilebilir metinden doğrulanabilen
dördünden (\cite{ref8}, \cite{ref10}, \cite{ref11}, \cite{ref12}), örüntü
tutarlıdır: güçlü nokta tahminleri, tutarsız raporlanan sızıntı kontrolü,
çoğu durumda çapraz doğrulama yok, raporlandığında tek-konfigürasyonlu
hiperparametre ayarlaması ve en fazla bir açıklanabilirlik yöntemi.
Tablodaki kalan çalışmalar, birçok boyutta hiç puanlanabilecek kadar
metodolojik ayrıntı raporlamaz --- bu durumun kendisi, yalnızca bu
çalışmanın aramasının bir yapaylığı değil, bu alt alanda sınırlı
metodolojik şeffaflığın bir kanıtıdır. \textbf{Boşluk beyanı:} son
çalışmalar CICIoT2023-türevli ARP-spoofing görevlerinde güçlü tespit
başarımı elde etmektedir, ancak literatür, bu başarımın
eğitim/doğrulama/test bölünmesinden \textit{önce} uygulanan yapısal
sızıntı önlemesine dayanıp dayanmadığına, eşit-bütçeli bir hiperparametre
aramasının sonucunun bağımsız arama tohumları genelinde kararlı olup
olmadığına ve kazanan bir modelin açıklamasının hem bağımsız bir
açıklayıcı hem de bağımsız bir model tarafından doğrulanıp
doğrulanmadığına dair sınırlı kanıt sunmaktadır. Ön-bölme tekilleştirmeyi,
tohum-tekrarlı eşit-bütçeli aramayı ve çapraz-model açıklanabilirlik
uyuşmasını tek bir açıklanmış protokol altında birlikte değerlendiren bir
CICIoT2023 veya ARP-spoofing çalışması belirleyemedik; bu çalışmanın
hedeflediği bileşim tam olarak budur."""

p(cp(iif2))
p()

p(r"""\begin{table*}[!tbp]
\centering
\caption{En Yakın İlgili Çalışmalara Göre Konumlandırma}
\label{tab:related}
\scriptsize
\renewcommand{\arraystretch}{1.3}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}>{\raggedright\arraybackslash}p{1.9cm}>{\raggedright\arraybackslash}p{0.3cm}>{\raggedright\arraybackslash}p{2.3cm}>{\raggedright\arraybackslash}p{2.6cm}>{\raggedright\arraybackslash}p{2.3cm}>{\raggedright\arraybackslash}p{1.3cm}>{\raggedright\arraybackslash}p{2.6cm}>{\raggedright\arraybackslash}p{1.8cm}@{}}
\toprule
Çalışma & Yıl & Dergi (Ç, doğr.) & Veri kümesi \slash{} Görev & Bölme\slash{}ÇD, Sızıntı & Dengesizlik & Model, XAI & Ölçütler \\
\midrule
Majumder ve ark.~\cite{ref1} & '25 & \textit{Knowl.\ Inf.\ Syst.}, Ç2 (ikincil) & Özel yakalama; ARP (ikili) & yok & yok & KNN\slash{}DT\slash{}RF\slash{}ANN\slash{}DNN\slash{}CNN; yok & F1$\approx$0.99 \\[3pt]
Alani ve ark.~\cite{ref2} & '23 & \textit{Internet of Things}, Ç doğr.\ değil & IoT-ID, SDN-IoT; ARP (ikili) & yok & yok & MLP; tek XAI & Doğr.=0.9998 \\[3pt]
Neto ve ark.~\cite{ref7} & '23 & \textit{Sensors}, Ç2 (Instr.) & CICIoT2023 (kaynak); 33-sald. & 80\slash{}20 rasg.; yok & yok & RF, DNN; yok & F1=0.965\slash{}0.940 \\[3pt]
Chen ve ark.~\cite{ref8} & '24 & \textit{Sci.\ Rep.}, Ç1 & NSL-KDD + CICIoT2023; çok-sınıflı & 3-katlı; kısmi & yok & LGBM\slash{}XGB\slash{}Cat; yalnızca SHAP & F1=0.998 \\[3pt]
Houichi ve ark.~\cite{ref9} & '25 & \textit{IET Smart Cities}, Ç1 & CICIoT2023; sald.\ tespiti & yok & yok & RF\slash{}DT\slash{}KNN\slash{}AdaBoost; yok & F1=0.778$^\dagger$ \\[3pt]
Adewole ve ark.~\cite{ref10} & '25 & \textit{Sensors}, Ç2 (Instr.) & CICIoT2023 (tam); kural-tab. & ÇD yok; \textbf{evet (\%53.34)} & kısmi & RF\slash{}Ada\slash{}XGB\slash{}LGBM\slash{}Cat; kurallar & F1=0.986 \\[3pt]
Abd Elaziz ve ark.~\cite{ref11} & '25 & \textit{Front.\ Big Data}, Ç tam doğr.\ değil & CICIoT2023 + diğerleri; federe & r/y; hayır & kısmi & Tab Transformer; yok & F1=0.997 \\[3pt]
Asry ve ark.~\cite{ref12} & '25 & \textit{PLOS ONE}, Ç2(JCR)\slash{}Ç1(Scim.) & UNSW + CICIDS19 + CICIoT2023; azınlık & 3-katlı; hayır & evet (karş.) & XGB\slash{}LGBM top.; yalnızca SHAP & F1=0.936 \\[3pt]
Mvah ve ark.~\cite{ref4} & '24 & \textit{Int.\ J.\ Inf.\ Secur.}, Ç2 & yok (ML değil); ARP savunması & yok & yok & oyun-teorik; yok & yok \\[3pt]
Soltani ve ark.~\cite{ref6} & '26 & \textit{Neural Comput.\ Appl.}, Ç1 & Karışık, belirsiz; ARP (ikili) & r/y & r/y & CRO-ÖS + MLP; yok & r/y \\[3pt]
\textbf{Bu çalışma} & '26 & --- & \textbf{CICIoT2023, bölme-öncesi-tekilleştirilmiş; ARP (ikili), 6-model denetimi} & \textbf{5-k.\ ÇD + 3-k.\ arama $\times$ 2 tohum; evet, bölme-öncesi, \%0, doğrulanmış} & \textbf{3-yönlü, formüllü} & \textbf{LGBM\slash{}XGB\slash{}Cat\slash{}RF (aranmış) + MLP\slash{}LR (kontrol); SHAP (2 model) + LIME + kararlılık} & \textbf{F1=0.9190 [0.9170,0.9209]; 8.03\,MB; 7.1\,ms\slash{}1k} \\
\bottomrule
\end{tabular}
\vspace{2pt}

{\scriptsize yok: çalışmanın tasarımına uygulanabilir değil. r/y: açıkça
erişilebilir metinde raporlanmamış. $^\dagger$\cite{ref9}'un F1=0.778
değeri özel olarak zararsız sınıf için raporlanmıştır, genel veya
saldırı-sınıfı bir rakam değildir; burada bütünlük için verilmiştir ama
bu çalışmanın genel (saldırı-sınıfı) F1 değeriyle doğrudan
karşılaştırılabilir değildir. \textbf{Doğrulama notu:} yukarıdaki dergi
çeyreklikleri (quartile), bu çalışmanın yazarlarının yazım sırasında o
erişime sahip olmaması nedeniyle canlı bir Web of Science/JCR terminal
oturumuna karşı değil, Scimago ve ikincil JCR-yansıtan kaynaklara karşı
(wos-journal.info) çapraz kontrol edilmiştir; ``doğr.\ değil'' veya
benzer işaretli girdiler buna göre değerlendirilmeli ve burada yanlış bir
kesinlikle sunulmak yerine açıkça belirtilmiştir. Model boyutu,
gecikme/verim, donanım ve tekrarlanabilirlik sütunları, yer kısıtı
nedeniyle bu yoğunlaştırılmış tablodan çıkarılmıştır; karşılaştırılan on
çalışmadan hiçbiri bunları raporlamaz (Bölüm~\ref{sec:related}B), bu
çalışmanın kendi değerleri Bölüm~\ref{sec:results}'te raporlanmıştır.}
\end{table*}
""")

p(r"\FloatBarrier")

# ----------------------------------------------------------- BÖLÜM III
p(r"\section{Yöntem}\label{sec:method}")

iiiintro = r"""Bu bölüm, Şekil~\ref{fig:f1}'de özetlenen tam deneysel protokolü
belgeler: veri kümesi hazırlığı, tekilleştirme ve eğitim/doğrulama/test
bölmesi (Bölüm~\ref{sec:method}A), veri kalitesi ve sızıntı doğrulaması
(Bölüm~\ref{sec:method}B), keşifsel analiz (Bölüm~\ref{sec:method}C),
öznitelik mühendisliği (Bölüm~\ref{sec:method}D), ve sınıf-dengeleme,
ölçekleme ve eşik seçimi (Bölüm~\ref{sec:method}E); karşılaştırılan altı
model ailesi ve bunların eşit-bütçeli hiperparametre araması
(Bölüm~\ref{sec:method}F); değerlendirme protokolü ve nihai-konfigürasyon
karar kuralı (Bölüm~\ref{sec:method}G); ve kazanan modeli yorumlamak
için kullanılan açıklanabilirlik yöntemleri (Bölüm~\ref{sec:method}H)."""

p(cp(iiiintro))
p()

p(r"""\begin{figure*}[!tbp]
\centering
\begin{tikzpicture}[
  x=1mm, y=1mm,
  font=\scriptsize,
  >=stealth,
  proc/.style   = {rectangle, draw=black!75, fill=white, rounded corners=1.2pt,
                   text width=#1, minimum height=9mm, align=center,
                   inner sep=1.5pt, line width=.4pt},
  proc/.default = 19mm,
  data/.style   = {cylinder, shape border rotate=90, aspect=0.14, draw=black!75,
                   fill=cData, text width=14mm, minimum height=8mm, align=center,
                   inner sep=1.4pt, line width=.4pt},
  panel/.style  = {rectangle, draw=cDecL, fill=cDec, rounded corners=1.5pt,
                   text width=#1, align=left, inner sep=2.6pt, line width=.4pt},
  panel/.default= 30mm,
  test/.style   = {rectangle, draw=cLine!70, fill=cTest, rounded corners=1.2pt,
                   text width=#1, minimum height=9mm, align=center,
                   inner sep=1.5pt, line width=.4pt},
  test/.default = 26mm,
  lbl/.style    = {font=\scriptsize\bfseries, text=black!60, align=right,
                   text width=17mm, anchor=east},
  note/.style   = {font=\tiny\itshape, text=black!55, align=center, inner sep=.8pt},
  ar/.style     = {->, line width=.45pt, draw=black!75},
  arT/.style    = {->, line width=.6pt, draw=cLine, dashed,
                   dash pattern=on 2pt off 1.5pt},
]

%======================= AŞAMA 1 : VERİ HAZIRLIĞI =====================
\node[data]        (raw)   at ( 12.5,  0) {Ham\\\mbox{CICIoT2023}\\CSV dosyaları};
\node[proc]        (merge) at ( 35.5,  0) {Birleştirme \&\\sağlama toplamı};
\node[proc]        (filt)  at ( 58.5,  0) {Filtre: zararsız\\$+$ MITM-\\ArpSpoofing};
\node[proc]        (miss)  at ( 81.5,  0) {Eksik-değer\\temizliği};
\node[proc]        (dedup) at (104.5,  0) {\textbf{Bölme-öncesi}\\\textbf{tekilleştirme}\\{\tiny 39 özn.+etiket}};
\node[proc]        (split) at (127.5,  0) {Katmanlı\\70/15/15\\{\tiny tohum 42}};
\node[proc]        (verif) at (150.5,  0) {Sızıntı doğr.\\\textbf{\%0 örtüşme}\\{\tiny iddia edilir}};

\foreach \a/\b in {raw/merge, merge/filt, filt/miss, miss/dedup, dedup/split, split/verif}
  \draw[ar] (\a) -- (\b);

\node[note] at ( 12.5, -7.6) {45,019,243 satır};
\node[note] at ( 81.5, -7.6) {679 satır çıkarıldı};
\node[note] at (104.5, -7.6) {29,412 satır (\%2.19)};
\node[note] at (150.5, -7.6) {$\neq 0$ ise durur};

%======================= AŞAMA 2 : BÖLÜMLER ===========================
\node[data] (train) at ( 24, -20) {Eğitim\\921,446};
\node[data] (val)   at ( 81.5,-20) {Doğrulama\\197,453};
\node[data] (test)  at (140, -20) {Test\\197,453};

\draw[line width=.45pt,draw=black!75] (127.5,-4.5) -- (127.5,-13);
\draw[line width=.45pt,draw=black!75] ( 24,  -13) -- (140,-13);
\foreach \n in {train,val,test} \draw[ar] (\n.north) ++(0,3) -- (\n.north);

%======================= AŞAMA 3 : MODEL SEÇİMİ ======================
\node[proc=26mm] (fams)   at ( 24, -34) {Altı model ailesi\\{\tiny LR, RF, XGBoost, LightGBM, CatBoost, MLP}};
\node[proc=26mm] (cv5)    at ( 24, -46) {Eğitimde 5-katlamalı ÇD\\{\tiny sıralama kontrolü}};
\node[proc=26mm] (tpe)    at ( 24, -59) {\textbf{Eşit-bütçeli TPE}\\{\tiny 40 deneme $\times$ 3-katlama,}\\{\tiny özdeş katlamalar, tohum 42}};
\node[proc=26mm] (seed43) at ( 24, -74) {Arama-tohumu tekrarı\\{\tiny tohum 43 -- sağlamlık}};

\node[panel=40mm] (vdec) at ( 81.5,-42)
   {\textbf{Doğrulama-güdümlü kararlar}\\[1pt]
    $\bullet$~Ölçekleme: yok\,/\,std.\,/\,\textbf{robust}\\
    $\bullet$~Dengesizlik: \textbf{yok}\,/\,ağırlık\,/\,SMOTE\\
    $\bullet$~Öznitelik tarama $+$ ablasyon\\
    $\bullet$~Eşik: F1-optimal (PR)};
\node[panel=40mm] (rule) at ( 81.5,-68)
   {\textbf{Nihai-konfigürasyon kuralı}\\[1pt]
    yalnızca-doğrulama eşleştirilmiş bootstrap:\\
    arama-bulunmuş vs.\ elle-seçilmiş\\
    $\Rightarrow$ her konfig \textbf{donar}};

\draw[ar] (train.south) -- (fams.north);
\draw[ar] (fams)   -- (cv5);
\draw[ar] (cv5)    -- (tpe);
\draw[ar] (tpe)    -- (seed43);
\draw[ar] (val.south)  -- (vdec.north);
\draw[ar] (vdec)   -- (rule);
\draw[ar] (seed43.east) -- (48,-74) -- (48,-68) -- (rule.west);

%======================= AŞAMA 4 : TEST (bir kez açılır) ===================
\node[test] (once) at (140,-68) {\textbf{Tek dondurulmuş değ.}\\{\tiny test seçim için bir kez açılır}};
\node[test] (boot) at (140,-80) {Eşleştirilmiş bootstrap\\{\tiny 1.000 yeniden örneklem $\to$ \%95 GA}};
\node[test] (tvar) at (140,-96) {Eğitim-tohumu varyansı\\{\tiny 20 yeniden eğitim, konfig sabit}};

\draw[arT] (test.south) -- (once.north);
\draw[ar]  (once) -- (boot);
\draw[ar]  (boot) -- (tvar);
\draw[ar]  (rule.east) -- node[note,above,midway]{konfig. dondu} (once.west);

%======================= AŞAMA 5 : AÇIKLANABİLİRLİK =======================
\node[proc=22mm] (shap)   at ( 14, -107) {TreeSHAP\\{\tiny kazanan model}};
\node[proc=22mm] (lime)   at ( 41, -107) {LIME $+$ 20-tohum\\{\tiny kararlılık (Jaccard)}};
\node[proc=26mm] (xmod)   at ( 70, -107) {\textbf{Çapraz-model SHAP}\\{\tiny ikinci-sıradaki; $\tau$, Jaccard}};
\node[proc=26mm] (err)    at (101, -107) {Hata-örüntüsü analizi\\{\tiny Cliff's $\delta$, Wasserstein-1}};
\node[proc=22mm,fill=cData] (final) at (130,-107) {\textbf{Nihai raporlanan}\\\textbf{model}};

\foreach \a/\b in {shap/lime, lime/xmod, xmod/err, err/final} \draw[ar] (\a) -- (\b);

\draw[ar] (rule.south) -- (81.5,-95) -- (14,-95) -- (shap.north);
\draw[ar] (tvar.east) -- (158,-96) -- (158,-114) -- (130,-114) -- (final.south);

%======================= AŞAMA ETİKETLERİ ===================================
\node[lbl] at (0,   0) {Veri\\hazırlığı};
\node[lbl] at (0, -20) {Bölümler};
\node[lbl] at (0, -55) {Model\\seçimi};
\node[lbl] at (0, -107) {Açıklana-\\bilirlik};

\end{tikzpicture}
\caption{""" + cp("Yöntem akış şeması: veri temininden açıklanabilirliğe. Silindirler saklanan veri bölümlerini; kehribar paneller yalnızca doğrulama bölümü üzerinde alınan kararları; yeşil şerit, yalnızca her model ailesinin konfigürasyonu donduktan sonra girilen test bölümünün kullanımını gösterir; kesikli mavi ok test bölümünün model seçimi için açıldığı tek noktayı işaretler; yeşil şeridin altında gösterilen kazanan modelin 20 eğitim-tohumu yeniden eğitimi, bu aynı, zaten açılmış test bölümü üzerinde, o tek dondurulmuş konfigürasyon altında değerlendirilir, ikinci bir seçime-ilişkin açılış değildir.") + r"""}
\label{fig:f1}
\end{figure*}
""")

p(r"\FloatBarrier")

p(r"\subsection{Veri Kümesi ve Hazırlığı}")

iiia1 = r"""Bu çalışma, Şekil~\ref{fig:f1}'de özetlenen protokolü izler ve
CICIoT2023~\cite{ref7}'ü kullanır; bu, kamuya açık CICIoT2023 CSV
dosyalarının bir alt kümesinden burada bir araya getirilen, 33 saldırı
türü ile zararsız trafik genelinde 45,019,243 akış-düzeyi kayıttan
oluşan büyük ölçekli bir IoT ağ-trafiği kıyaslama kümesidir; her kayıt
39 sayısal akış özniteliğiyle (paket sayıları, protokol bayrakları,
gelişler-arası-süre istatistikleri ve yük-boyutu istatistikleri) artı
bir çok-sınıflı ve bir ikili etiketle tanımlanır; bunlar, bu çalışma
için birleştirilen, kamuya açık olarak yayımlanmış belirli CICIoT2023
CSV dosyalarında bulunan tüm öznitelik sütunlarıdır --- bu çalışmanın
kendi birleştirme ve filtreleme kodu hiçbir öznitelik sütunu
düşürmemiştir, yalnızca satırlar düşürülmüştür (Bölüm~\ref{sec:method}A--B) --- ancak
literatürdeki diğer yayımlanmış CICIoT2023 varyantları veya
dağıtımları farklı bir toplam öznitelik sayısı listeleyebilir. Bu çalışma dikkatini
tek bir saldırı ailesine, MITM-ArpSpoofing'e, zararsız trafikle birlikte
sınırlar; herhangi bir modelleme adımından önce ikili bir alt küme
olarak çıkarılır (Şekil~\ref{fig:f1}). 39 öznitelik sütunundan herhangi
birinde --- yalnızca etiket sütununda değil --- eksik değeri olan kayıtlar,
bu alt küme içinden, tekilleştirmeden ve eğitim/doğrulama/test
bölmesinden önce tespit edilip çıkarılmıştır; bunun gerekçesi, yalnızca
etiket sütunuyla sınırlı daha kaba bir taramanın, aksi halde işlem
hattına sessizce doldurulmuş NaN'lar olarak girecek eksik öznitelik
değerli satırları kaçıracak olmasıdır. Alt küme daha sonra (hemen
aşağıda açıklandığı gibi) tekilleştirilmiş ve aşağıda açıklandığı
şekilde eğitim, doğrulama ve test bölümlerine ayrılmıştır. Eğitim bölümü, Bölüm~\ref{sec:method}F'de
açıklanan beş-katlamalı çapraz doğrulama için yeterli istatistiksel güç
sağlayacak büyüklüktedir; doğrulama bölümü bu işlem hattındaki her
ayarlanabilir kararı (ölçekleyici seçimi, sınıf-dengeleme seçimi, karar
eşiği, hiperparametre araması) destekler; test bölümü, kazanan modelin
hiperparametreleri, eşiği ve öznitelik kümesi dahil olmak üzere tüm
modelleme hattı donduktan sonra değerlendirme için ayrılmıştır
(Bölüm~\ref{sec:method}G) ve her modelin dondurulmuş konfigürasyonunun tek bir
nihai değerlendirmesi için, model seçimi amacıyla bir kez açılmaktadır;
kazanan modelin kendi yeniden-eğitim varyansını ölçmek için kullanılan
20 ek eğitim-tohumu yeniden eğitimi (Bölüm~\ref{sec:method}G) bu aynı,
zaten açılmış test bölümü üzerinde, o tek dondurulmuş konfigürasyon
altında değerlendirilir; yeni bir seçim kararı için ikinci bir açılış
değildir."""

p(cp(iiia1))
p()

iiia2 = r"""\textbf{Tekilleştirme bölmeden önce gelir.}
Tekilleştirme bölmeden önce uygulanır, çünkü örtüşmeyi satırlar bölümlere atandıktan
\textit{sonra} ölçen herhangi bir prosedür yalnızca sızıntıyı açığa
çıkarabilir, önleyemez:
bayt-özdeş bir satır, yalnızca bölmenin şansı nedeniyle yine de iki
farklı bölüme düşebilir. Bu nedenle tekilleştirme, herhangi bir
bölmeden \textit{önce}, tam ikili alt küme üzerinde uygulanır.
``Yinelenen'', 39 öznitelik sütununun \textit{ve} etiketin tümünde özdeş
olan iki satır olarak kesin biçimde tanımlanır --- modelleme amaçları
için aynı olayın tekrar gözlemlenmesi --- bu, özniteliklerin özdeş ama
etiketin \textit{farklı} olduğu iki satırdan kasıtlı olarak ayrılır; bu,
ayrı bir veri-kalitesi olgusudur (etiket belirsizliği,
Bölüm~\ref{sec:results}A'da nicelenir), veri kümesinin kendi indirgenemez
sınıf-ayrışım tavanını yansıtır, yinelenen-satır yapaylığını değil, bu
nedenle ölçülür ve raporlanır ama kaldırılmaz. Tekilleştirme, her satır
için 39 öznitelik sütunu artı etiket üzerinde vektörleştirilmiş bir özet
(hash) olarak uygulanır, ilk oluşumu tutar ve sonraki her tam eşleşmeyi
düşürür. Yalnızca bu adımdan sonra, tekilleştirilmiş popülasyon, sabit
bir rastgele tohumla katmanlı bir 70/15/15 bölmeyle eğitim, doğrulama ve
test bölümlerine ayrılır (Bölüm~\ref{sec:results}A her aşamadaki tam
satır sayılarını raporlar)."""

p(cp(iiia2))
p()

p(r"\subsection{Veri Kalitesi ve Sızıntı Kontrolleri}")

iiib1 = r"""Tekilleştirme artık bölmeden önce geldiğinden (Bölüm~\ref{sec:method}A),
herhangi iki bölüm arasındaki satır-düzeyi örtüşme yalnızca ölçülmüş
olmaktan çok, kuruluş gereği \textbf{yapısal olarak imkânsızdır}: 39
öznitelik değerinin ve etiketin tümünü paylaşan hiçbir iki satır
tekilleştirilmiş popülasyona hayatta kalamaz, bu nedenle böyle bir çift
asla iki bölüme bölünemez. Bu iddia inanca dayanmaz --- bölmeden sonra,
üç bölümün her birindeki her satır için 39 öznitelik sütununu artı
etiketi özetleyerek ve üçü arasındaki ikili küme kesişimlerini
(eğitim--doğrulama, eğitim--test, doğrulama--test) hesaplayarak doğrudan
doğrulanır; Bölüm~\ref{sec:results}A, işlem hattının devam etmeden önce
sıfıra eşit olması gerektiğini ilan ettiği (sıfır olmayan bir sonuç,
sessizce devam etmek yerine yürütmeyi durdurur) elde edilen kesişim
boyutlarını raporlar. Aynı yalnızca-öznitelik özetleme prosedürü
(etiket hariç) ayrı ayrı (i) tekilleştirilmiş popülasyonun her sınıfı
içinde, etiketleri farklı olduğu için hayatta kalan zararsız-içi ile
saldırı-içi yinelemeyi ayırt etmek için; (ii) iki sınıf arasında,
Bölüm~\ref{sec:method}A'da tanıtılan etiket-belirsizliği olgusunu
nicelemek için; ve (iii) tam 45,0 milyon satırlık külliyat genelinde,
üst-düzey saldırı kategorisine göre kırılımlı olarak, aynı veri kümesi
üzerindeki önceki çalışmaya karşı~\cite{ref10} herhangi bir
yineleme-oranı tutarsızlığının ölçüm yöntemindeki bir farktan çok
saldırı-kategorisi bileşimindeki farklarla açıklanıp açıklanmadığını
test etmek için uygulanmıştır."""

iiib2 = r"""Bu güvence tam olarak, tam-yinelenen, satır-düzeyi sızıntıyla
sınırlıdır. CICIoT2023'ün satırları akış-başına özetlerdir; aynı
yakalama oturumundan veya aynı cihazdan gelen ardışık akışlar,
bayt-özdeş olmadan yüksek korelasyonlu olabilir ve bir oturum veya
cihaz tanımlayıcısı olmadan uygulanan katmanlı bir 70/15/15 bölme,
bu tür neredeyse-özdeş ama özdeş-olmayan akışları yine de farklı
bölümlere atayabilir. Burada kullanılan kamuya açık CSV dağıtımı
satır düzeyinde bir oturum veya cihaz tanımlayıcısı taşımadığından,
bu çalışmada gruplandırılmış (oturum veya cihaz duyarlı) bir bölme
oluşturulamamış veya doğrulanamamıştır; yukarıdaki sıfır-örtüşme
güvencesi bu nedenle yalnızca tek, tam olarak ölçülebilir bir sızıntı
kanalını dışlar ve bölümler-arası korelasyonun hiçbir biçiminin
bulunmadığı iddiası olarak okunmamalıdır."""

p(cp(iiib1))
p()
p(cp(iiib2))
p()

p(r"\subsection{Keşifsel Analiz}")

iiic1 = r"""39 özniteliğin her biri, marjinal dağılımı, sabit-değer oranı ve diğer
her öznitelikle ikili Spearman korelasyonu açısından profillenmiştir.
Bir özniteliğin iki sınıf arasındaki ayırt edici sinyali, üç bağımsız,
birbirini tamamlayan istatistikle --- Cliff's delta, tek-öznitelik ROC-AUC
ve etiketle karşılıklı bilgi (mutual information) --- keşfedilmiştir;
çünkü bir $k$-en-yakın-komşu karşılıklı-bilgi kestiricisinin düşük-kardinaliteli
veya neredeyse-sabit değişkenlerde kararsız olduğu bilinmektedir, bu
nedenle herhangi birinin tek başına değil, farklı yönde yanlı üç
istatistik arasındaki uzlaşmanın kendisi, bu keşifsel, önceden-ilan
öncesi aşamada hangi özniteliklerin daha yakından incelenmeyi hak
ettiğine yön vermiştir; bu üç istatistik bir keşif ve profilleme
aracıdır, resmî kabul ölçütünün kendisi değildir --- mühendislik
öznitelik adayları için o ölçüt, Bölüm~\ref{sec:method}D'de tanımlanan
ayrı, dört-eşikli önceden-ilan edilmiş taramadır. Aşağıdaki üç istatistiğin tümü yalnızca
eğitim bölümü üzerinde hesaplanır (asla doğrulama veya test üzerinde
değil), bu makaledeki her diğer keşifsel veya öznitelik-seçim kararıyla
tutarlı biçimde."""

iiic2 = r"""\textbf{Cliff's delta}, sıra-tabanlı, dağılımdan-bağımsız bir etki
büyüklüğüdür, iki sınıftaki ($a$: zararsız, $b$: saldırı, boyutlar
$n_a$, $n_b$) bir özniteliğin değerleri arasındaki Mann--Whitney $U$
istatistiğinden hesaplanır:
$$\hat{\delta} = \frac{2U}{n_a n_b} - 1 \in [-1, 1], \eqno{(i)}$$
$|\hat\delta|$ geleneksel olarak ihmal edilebilir ($<0.147$), küçük
($<0.33$), orta ($<0.474$) veya büyük ($\geq 0.474$) olarak
yorumlanır~\cite{ref31,ref32}. Ortalama veya medyanlardaki bir farktan
farklı olarak, $\hat\delta$ kuyruklarla sınırlı bir dağılımsal kaymaya
duyarlıdır; bu, yalnızca medyana dayalı bir karşılaştırmanın kaçırdığı
sinyali neden geri kazandığını açıklar (Bölüm~\ref{sec:results}G).

\textbf{Wasserstein-1 uzaklığı} (toprak-taşıma / earth mover's distance),
iki tek-boyutlu ampirik dağılım $F_a, F_b$ arasında şudur:
$$W_1(F_a, F_b) = \int_{-\infty}^{\infty} |F_a(x) - F_b(x)|\, dx, \eqno{(ii)}$$
hata-örüntüsü analizinde (Bölüm~\ref{sec:results}G), aynı dağılımsal
kaymanın ikinci, farklı ölçekli bir etki-büyüklüğü ölçüsü olarak Cliff's
delta ile birlikte kullanılır.

\textbf{Karşılıklı bilgi} (mutual information), bir öznitelik $X$ ile
ikili etiket $Y$ arasında,
$$I(X;Y) = \sum_{y \in \{0,1\}} \int p(x,y) \log\frac{p(x,y)}{p(x)p(y)}\, dx, \eqno{(iii)}$$
bir $k$-en-yakın-komşu entropi kestiricisiyle ($k=3$)~\cite{ref33}
kestirilir; sürekli öznitelikleri kutulara ayırmayı gerektirmediği için
seçilmiştir, bedeli yukarıda belirtilen neredeyse-sabit değişkenlerdeki
kararsızlıktır."""

for para in (iiic1, iiic2):
    p(cp(para))
    p()

p(r"\subsection{Öznitelik Mühendisliği}")

iiid1 = r"""Aday mühendislik öznitelikleri, ARP-spoofing davranışına dair alan
hipotezlerinden (akış-boyutu varyasyon katsayısı, akış-başına bir
taban çizgisine göre TTL sapması, ARP trafiğinin eşzamanlı DHCP
etkinliğinden yalıtılması, ve benzerleri) önerilmiştir --- altı adayın
tam listesi Bölüm~\ref{sec:results}B'de adlarıyla verilmiştir --- ve herhangi bir model
kurulmadan önce dört önceden ilan edilmiş eşiğe karşı taranmıştır: ikili
etikete karşı en az 0.15 mutlak Cliff's delta, en az 0.01 karşılıklı
bilgi, halihazırda var olan herhangi bir öznitelikle 0.95'in altında
maksimum mutlak Spearman korelasyonu (mevcut özniteliklerin
neredeyse-kopyalarını dışlamak için) ve 0.90'ın altında bir sabit-değer
oranı. Bu ön-testi geçen adaylar, yalnızca tek-değişkenli ön-testin
gücüne dayanarak kabul edilmek yerine, sabit-hiperparametreli bir
LightGBM modeline marjinal katkıları açısından kontrollü bir ablasyonla
(taban 39-özniteliklik kümeye tek tek ve topluca eklenerek, diğer tüm
işlem hattı seçimleri sabit tutularak) değerlendirilmiştir."""

p(cp(iiid1))
p()

p(r"\subsection{Dengeleme, Ölçekleme ve Eşik Seçimi}")

iiie1 = r"""İki ölçekleyici --- z-skor standartlaştırması, $z=(x-\mu)/\sigma$, ve
gürbüz (robust) ölçekleme, $z=(x-\text{medyan})/\text{IQR}$ --- ölçeğe
duyarlı bir model (lojistik regresyon) üzerinde karşılaştırılmış ve
ayrıca, bir kontrol olarak ölçeğe duyarsız bir model (LightGBM)
üzerindeki etkileri kontrol edilmiştir. Gürbüz ölçekleme, birkaç
özniteliğin Bölüm~\ref{sec:method}C'de belgelenen aşırı uç değerlerle
ağır kuyruklu olması ve medyan\slash IQR çiftinin \%25'e varan bir kırılma
noktasına (breakdown point) karşılık ortalama\slash standart-sapma çiftinin
\%0 olması gerekçesiyle tercih edilmiştir. Üç sınıf-dengesizliği
stratejisi --- müdahalesiz, ters-frekans sınıf ağırlıklandırması
($w_c = N/(K \cdot N_c)$, $K$ sınıf, $N_c$: $c$ sınıfının örnek sayısı)
ve SMOTE aşırı örnekleme (doğrusal enterpolasyonla üretilen sentetik
bir azınlık-sınıf örneği, $x_{\text{yeni}} = x_i + u \cdot (x_{k\text{NN}} -
x_i)$, $u \sim \text{Uniform}(0,1)$, bir azınlık örneği $x_i$ ile onun
$k$ en yakın azınlık-sınıf komşusundan biri arasında) --- sabit bir
LightGBM konfigürasyonu üzerinde karşılaştırılmış, karar tüm sonraki
karşılaştırılan model aileleri genelinde model başına ayarlanmak yerine
tek tip olarak uygulanmıştır. SMOTE, bu makaledeki her karşılaştırmada
ve sonrasında raporlanan her sonuçta, yalnızca eğitim bölümü üzerinde
uygulanmış; doğrulama veya test bölümlerine hiçbir zaman uygulanmamış
veya onları etkilememiştir. Her modelin öngörülen olasılığına
uygulanan ikili karar eşiği, model başına, doğrulama bölümünün
kesinlik-duyarlılık eğrisinde F1'i en üst düzeye çıkaran değer olarak
seçilmiştir --- asla test bölümü üzerinde değil."""

p(cp(iiie1))
p()

p(r"\subsection{Karşılaştırılan Modeller ve Matematiksel Temelleri}")

iiif1 = r"""Altı model ailesi özdeş bir ön işleme hattı altında karşılaştırılmıştır:
lojistik regresyon, random forest, üç gradyan-artırma uygulaması
(XGBoost, LightGBM, CatBoost) ve bir çok katmanlı algılayıcı (üç gizli
katman, 64, 32 ve 16 birim). Kasıtlı olarak zayıf, doğrusal-sınır bir
kontrol olarak dahil edilen lojistik regresyon dışında hepsi karar
fonksiyonlarının toplamsal veya ortalamalı topluluklarıdır:
$$P(y{=}1\mid x) = \sigma(w^\top x + b), \qquad \sigma(z)=\frac{1}{1+e^{-z}}, \eqno{(1)}$$
log-loss $L(y,p) = -[y\log p + (1-y)\log(1-p)]$'nin en aza indirilmesiyle
uydurulur (fit edilir)."""

p(cp(iiif1))
p()

p(r"\subsubsection{Gradyan Artırma (Gradient Boosting)}")

iiif2 = r"""Üç artırma ailesinin tümü,
her ardışık ağacı $h_m$, mevcut topluluğun tahminlerine göre kaybın
negatif gradyanına uydurarak toplamsal bir model $F_M(x) = \sum_{m=1}^M
\gamma_m h_m(x)$ kurar. XGBoost~\cite{ref27} tarafından ve, değişikliklerle,
LightGBM~\cite{ref28} ve CatBoost~\cite{ref29} tarafından kullanılan
ikinci-derece (Newton) formülasyonunda, adım $t$'deki kayıp, ikinci
dereceye kadar Taylor açılımıyla yaklaşıklanır:
$$\mathcal{L}^{(t)} \approx \sum_i \left[g_i f_t(x_i) + \tfrac12 h_i f_t(x_i)^2\right] + \Omega(f_t), \eqno{(2)}$$
burada $g_i,h_i$, mevcut tahminde kaybın birinci ve ikinci türevleridir
ve $\Omega$, ağaç karmaşıklığı üzerinde açık bir düzenlileştirme
(regularization) terimidir. Sabit bir ağaç yapısı için, $j$ yaprağının
kaybı en aza indiren ağırlığı kapalı biçimde şudur:
$$w_j^{*} = -\frac{G_j}{H_j+\lambda}, \eqno{(3)}$$
($G_j,H_j$: $j$ yaprağına yönlendirilen örneklerin toplam gradyan/Hessian
değerleri) ve aday bir bölünmenin kazancı şudur:
$$\text{Kazanç} = \tfrac12\!\left[\tfrac{G_L^2}{H_L+\lambda} + \tfrac{G_R^2}{H_R+\lambda} - \tfrac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right] - \gamma. \eqno{(4)}$$
XGBoost, ağaçları derinlik-öncelikli büyütür ve bu kazancı, bu veri
kümesinin ölçeğinde işlenebilirlik için her özniteliğin histogram-kutulu
bir yaklaşıklaması üzerinden değerlendirir. LightGBM bunun yerine
yaprak-öncelikli büyür --- her adımda, derinlikten bağımsız olarak en
büyük kazancı veren tek bir yaprağı bölerek --- eşit bir yaprak bütçesi
için derinlik-öncelikli büyümeden daha düşük bir eğitim kaybına ulaşan
bir strateji; buna gradyan-tabanlı tek-taraflı örnekleme (yüksek-gradyanlı,
zayıf uydurulmuş örneklerin tümünü tutarken iyi-uydurulmuş olanları
alt-örnekleme) ve dışlayıcı öznitelik demetleme (seyrek, nadiren
birlikte-görülen öznitelikleri birleştirme) eğitim-süresi verimliliği
için eşlik eder; yaprak-öncelikli büyüme bir yaprak-sayısı üst sınırı
olmadan kontrolsüz olduğundan, \texttt{num\_leaves}, \texttt{max\_depth}'e
ek olarak LightGBM'in birincil kapasite parametresidir. CatBoost bunun
yerine eğitim örneklerini rastgele bir permütasyonla sıralar ve her
örneğin gradyanını, yalnızca o permütasyonda ondan önce gelen örnekler
üzerinde uydurulmuş bir modeli kullanarak kestirir (``sıralı artırma''
/ ordered boosting), bir örneğin kendi etiketinin onun için hesaplanan
gradyanı etkilemesinden doğan hedef-sızıntısı (target-leakage) yanlılığını
ortadan kaldırmak için; ağaçları ayrıca simetrik (oblivious) olacak
şekilde kısıtlanmıştır --- belirli bir derinlikteki her düğüm aynı
bölünme kuralını uygular --- bu, temsil esnekliğini daha hızlı çıkarımla
takas eder."""

iiif3 = r"""\textbf{Random forest}~\cite{ref30}, her biri eğitim verisinin bir bootstrap
yeniden örneklemi üzerinde ve her bölünmede rastgele bir öznitelik alt
kümesi dikkate alınarak uydurulan $B$ ağacın ortalamasını alır. Eşit
varyanslı $\sigma^2$ ve ikili korelasyonu $\rho$ olan $B$ ağaç için,
topluluğun ortalama tahmininin varyansı şudur:
$$\text{Var}(\bar f) = \rho\sigma^2 + \frac{1-\rho}{B}\sigma^2 \eqno{(5)}$$
: ortalamalama, $B$ büyüdükçe ikinci terimi sıfıra doğru sürükler,
ancak tamamen ağaçlar-arası korelasyonla belirlenen birinci terim,
ortalamalamanın tek başına kaldıramayacağı bir tabandır --- bölünme-başına
öznitelik alt-örneklemesinin rolü tam olarak $\rho$'yu azaltmaktır."""

for para in (iiif2, iiif3):
    p(cp(para))
    p()

p(r"\subsubsection{Hiperparametre Araması}")

iiif4 = r"""Dört ağaç-topluluğu ailesi için, 40
bağımsız hiperparametre konfigürasyonundan oluşan sabit bir bütçe,
ağaç-yapılı Parzen kestiricisiyle (Optuna'nın \texttt{TPESampler}'ı,
\texttt{random\_state=42} ile tohumlanmış), özdeş bir üç-katlamalı çapraz
doğrulama protokolü altında aranmıştır --- bir kez üretilen ve her model
ailesinin her konfigürasyonu için yeniden kullanılan aynı üç katlama, böylece
hiçbir modelin araması diğerinden daha elverişli bir katlama atamasından
yararlanmaz. Random Forest, yalnızca maliyet gerekçesiyle aramadan
dışlanmak yerine, üç artırma ailesiyle aynı bütçe üzerinde bu aramaya
dahil edilmiştir; böylece nihai bir dezavantaj, adil biçimde aranmış bir
konfigürasyona dayanır. Lojistik regresyon ve MLP maliyetten farklı bir
nedenle bu aramanın parçası değildir: aramanın amacı, kazanan model için
gerçekçi her \textit{adaya} kendi en iyi konfigürasyonu için eşit derecede
adil bir şans vermektir ve Bölüm~\ref{sec:results}D'nin
tek-konfigürasyonlu sonuçları, ikisinin de dört ağaç topluluğunun
yeterince altında kaldığını (lojistik regresyon F1'de yaklaşık 0.39
kadar, 0.5279'a karşı 0.9157, MLP daha küçük ama yine de belirleyici bir
farkla) zaten göstermektedir; bu nedenle olası hiçbir hiperparametre
yeniden-ayarlaması sıralamayı değiştirmeyecektir; ikisi de bu çalışma
boyunca sabit-konfigürasyonlu \textit{kontroller} --- kasıtlı olarak zayıf
bir doğrusal sınır ve kasıtlı olarak ayarlanmamış doğrusal-olmayan bir
alternatif --- olarak, ağaç topluluklarının avantajının ölçüldüğü,
aramanın adil olmak üzere tasarlandığı yarışmacılar olarak değil, karşı
kıyaslama noktaları olarak tutulmuştur. Her ailenin arama uzayı, ailenin
mimarisinin izin verdiği ölçüde aynı kavramsal eksenleri --- topluluk
boyutu, öğrenme-hızı/ağaç-derinliği kapasite kontrolü, ağaç-başına satır
ve sütun alt-örneklemesi ve düzenlileştirme --- kapsayacak şekilde
kurulmuştur; sabit tutulan her parametre açıkça gerekçelendirilmiş ve
dengelenemeyen tek mimari asimetri (LightGBM'in yaprak-sayısı
parametresinin diğer ailelerin varsayılan büyüme stratejileri altında
doğrudan bir karşılığı yoktur) gizlenmek yerine belirtilmiştir
(Tablo~\ref{tab:hpsearch}, Bölüm~\ref{sec:results}D; taranan parametre başına
tam aralıklar ve dağılımlar Tablo~\ref{tab:searchspace}'te, Ek~\ref{app:hp}'te
verilmiştir). 40-deneme rakamının kendisi mutlak anlamda optimal ya da yeterli bir bütçe
olarak iddia edilmemektedir --- bu çalışmanın yaptığı iddia daha dardır:
bütçe, dört ağaç-topluluğu ailesinin tümüne özdeş ve bağımsız biçimde
uygulanmıştır, böylece hiçbir ailenin sıralaması diğerinden daha büyük bir
aramadan avantaj sağlamaz. Büyüklüğü, aramayı yürütmek için kullanılan
örnekleyicinin varsayılan davranışıyla tutarlıdır --- ondan türetilmiş
olmasa da: Optuna'nın \texttt{TPESampler}'ı~\cite{ref34}, ağaç-yapılı Parzen
kestiricisi, arama uzayının daha yüksek başarımlı bölgelerine doğru
sonraki denemeleri yönlendirmeye başlamadan önce, ilk
\texttt{n\_startup\_trials}\,=\,10 denemesini bilgisiz rastgele
örneklemeyle çeker; böylece bu çalışmanın 40-denemelik bütçesi altında,
aile başına 40 denemenin 30'u rastgele değil model-güdümlüdür."""

p(cp(iiif4))
p()

p(r"\subsubsection{Arama-Tohumu Sağlamlığı}")

iiif4b = r"""TPE gibi Bayesçi-tarzda bir arama,
kendisi rastgele (stochastic) bir prosedürdür: örnekleyicisinin kendi
rastgele tohumu, arama uzayının hangi bölgesinin önce keşfedileceğini
etkiler ve uzayın bir kısmını ziyaret edilmemiş bırakacak kadar sonlu
bir arama bütçesinde, bu ilke olarak hangi konfigürasyonun en iyi
bulunduğunu değiştirebilir. Bu çalışmanın eşit-bütçeli-arama
sonuçlarının belirli bir örnekleyici tohumunun bir yapaylığı olup
olmadığını sınamak için, tam 40-denemeli, üç-katlamalı arama, dört
ağaç-topluluğu ailesinin tümü için, aynı eğitim bölümü ve aynı önceden
hesaplanmış katlama ataması üzerinde, bağımsız bir örnekleyici tohumuyla
(\texttt{tohum=43}, birincil \texttt{tohum=42}'ye karşı) ikinci kez
yeniden çalıştırılmıştır; Bölüm~\ref{sec:results}E, her ailenin
en-iyi-bulunan çapraz-doğrulama F1'ini her iki tohum altında yan yana
raporlar (Tablo~\ref{tab:seedrobust})."""

p(cp(iiif4b))
p()

p(r"\subsection{Değerlendirme Protokolü ve Ölçütler}")

iiig0 = r"""Bu çalışma boyunca MITM-ArpSpoofing pozitif sınıf olarak ele
alınır: bu makalede raporlanan her kesinlik (precision), duyarlılık
(recall), F1 ve PR-AUC değeri bu sınıfa göre hesaplanmıştır, ve yanında
raporlanan yanlış-pozitif oranı (FPR) zararsız sınıf (negatif sınıf)
üzerinden tanımlanmıştır."""

p(cp(iiig0))
p()

iiig1 = r"""Kesinlik (precision), duyarlılık (recall) ve bunların harmonik
ortalaması
$F_1 = 2\cdot\text{Kesinlik}\cdot\text{Duyarlılık}/(\text{Kesinlik}+\text{Duyarlılık})$,
doğruluk (accuracy) yerine birincil ölçüt olarak kullanılmıştır, çünkü
doğruluk bu veri kümesindeki sınıf dengesizliği altında bilgilendirici
değildir --- saldırı sınıfını hiç öngörmeyen bir sınıflandırıcı bile
yapısı gereği yüksek bir doğruluk skoruna ulaşır, bu doğrudan
Bölüm~\ref{sec:results}A'da saf bir taban çizgisine karşı nicelenmiştir.
ROC-AUC ve kesinlik-duyarlılık AUC'si (PR-AUC), destekleyici ölçütler
olarak yanında raporlanır --- seçim ölçütü olarak değil; bu çalışma
boyunca seçim ölçütleri F1 ile birlikte eğitim süresi ve model boyutu
ikincil ölçütleridir (Bölüm~\ref{sec:results}E), ikisi de bu makalenin
sonundaki Tekrarlanabilirlik ve Araştırma Dosyaları bölümünde açıklanan
donanım ve sabitlenmiş yazılım-sürümü ortamında ölçülmüştür. PR-AUC, ROC-AUC'ye tercih
edilerek raporlanır, çünkü ROC-AUC'nin aksine paydasında dengesizlik
altında bir sınıflandırıcının kesinlik başarısızlıklarını
gizleyebilecek büyük-negatif-sınıf terimi yoktur~\cite{ref17,ref18}."""

iiig1b = r"""Her model ailesi için, test
bölümü üzerinde değerlendirilen tam olarak tek bir konfigürasyon nihai
hâle gelir. Elle-seçilmiş altı-model karşılaştırmasında (Bölüm~\ref{sec:results}D)
öncü aday, elle-seçilmiş konfigürasyonu, kendi eşit-bütçeli
arama-bulunmuş konfigürasyonuna (Bölüm~\ref{sec:method}F) karşı, aşağıdaki
eşleştirilmiş bootstrap prosedürüyle, yalnızca \textit{doğrulama} bölümüne
uygulanarak karşılaştırılır --- bu karşılaştırma için test bölümü
açılmaz. Ortaya çıkan (arama-bulunmuş eksi elle-seçilmiş) F1 farkının
\%95 güven aralığı sıfırı dışlıyor ve arama-bulunmuş konfigürasyonu
destekliyorsa, arama-bulunmuş konfigürasyon o aile için nihai olarak
benimsenir; aksi hâlde elle-seçilmiş konfigürasyon korunur. Öncü aday
olmayan üç ağaç-topluluğu ailesi, bir doğrulama-bootstrap karşılaştırması
olmadan, kendi eşit-bütçeli arama-bulunmuş konfigürasyonunu doğrudan
benimser --- her ağaç topluluğunun yalnızca öncünün değil kendi adil
biçimde aranmış konfigürasyonu altında değerlendirildiği önceki protokol
sürümünün metodolojisiyle tutarlı biçimde. Eşit-bütçeli aramanın (Bölüm~\ref{sec:method}F)
dışında tutulan lojistik regresyon ve MLP, sabit-konfigürasyonlu
kontroller olarak elle-seçilmiş konfigürasyonlarını boyunca korur. Yalnızca
her ailenin nihai konfigürasyonu bu prosedürle sabitlendikten sonra test
bölümü --- model seçimi için bir kez --- Bölüm~\ref{sec:results}E'de raporlanan
tek dondurulmuş-konfigürasyon değerlendirmesi için açılır (aşağıda
açıklanan Eğitim-Tohumu Varyansı kontrolü de bu aynı açılış üzerinde
değerlendirilir, ikinci bir açılış değildir)."""

iiig2 = r"""İki tamamlayıcı belirsizlik-niceleme prosedürü kullanılır, her biri
farklı bir soruyu yanıtlar. Eğitim bölümü üzerinde beş-katlamalı çapraz
doğrulama (sınıf-katmanlı, karıştırılmış, \texttt{random\_state=42}),
modelin farklı veri örnekleri üzerinde \textit{eğitilmesinden} kaynaklanan
varyansı ölçer. Bu, tek başına, \textit{sabit, zaten-eğitilmiş} bir modelin
\textit{sabit} bir test bölümü üzerindeki başarım tahmininin belirsizliğini
nicelemez --- büyüklüğü $n$ olan test bölümünün kendisi, olası trafik
yakalamalarından oluşan daha büyük bir popülasyondan tek bir örnektir ve
eşit derecede geçerli farklı bir örneklem biraz farklı bir nokta tahmini
verirdi. Bu ikinci soru, eşleştirilmiş bir bootstrap prosedürüyle~\cite{ref16}
ele alınır: $b=1,\dots,1000$ yinelemesi için, $\{1,\dots,n\}$'den yerine
koyarak boyutu $n$ olan bir indeks dizisi çekilir ve karşılaştırılan her
modelin önceden hesaplanmış tahminlerine özdeş biçimde uygulanır (her
yinelemede modeller arasında özdeş indeksler, böylece modeller ikili
olarak karşılaştırıldığında paylaşılan örnekleme gürültüsü iptal olur);
her yinelemenin tüm modeller genelinde yeniden örneklenmiş ölçüt değeri,
2.5. ve 97.5. yüzdelik dilimleri hem model başına hem de her ikili fark
için \%95 güven aralığı oluşturan ampirik bir dağılım verir. Bu tasarım,
tek bir büyük, sabit test bölümünün birçok yeniden örneklemesini,
birden çok bağımsız veri kümesi genelinde birçok hipotez testinin
yerine koyduğundan, burada klasik çok-veri-kümeli istatistiksel
karşılaştırma çerçevesi~\cite{ref13} yerine uygulanır; bu çerçeve, bu
çalışmada kullanılan tek-büyük-test-bölümü ortamından farklı bir
deneysel tasarımı hedefler --- model değerlendirme ve seçim uygulamasına
dair daha geniş bir derlemenin de açıkça çizdiği bir ayrım; bir doğrulama
bölümünün birçok seçim kararı genelinde yeniden kullanılmasının, hesaba
katılmazsa nihai başarım tahminini kendi başına yanlılaştırabileceği
yakından ilişkili riskle birlikte --- bu çalışmanın karar kuralının
(Bölüm~\ref{sec:method}G) ve model-seçimi-için-bir-kez-açılan test bölümünün
(Bölüm~\ref{sec:method}A) korunmak üzere tasarlandığı tam olarak bu
kaygı~\cite{ref19}."""

p(cp(iiig1))
p()

p(r"\subsubsection{Nihai-Konfigürasyon Karar Kuralı}")
p(cp(iiig1b))
p()

p(cp(iiig2))
p()

p(r"\subsubsection{Eğitim-Tohumu Varyansı}")

iiig2b = r"""Yukarıdaki iki prosedürden hiçbiri
üçüncü bir belirsizlik kaynağını nicelemez: \textit{sabit} bir veri
kümesi ve \textit{sabit} bir hiperparametre konfigürasyonu verildiğinde,
bir ağaç topluluğunun kendi iç rastgeleliği (satırların bootstrap yeniden
örneklemesi, bölünme-başına öznitelik alt-örneklemesi ve, gradyan artırma
için, nihai konfigürasyonunda etkinleştirilmiş herhangi bir rastgele
satır/sütun örneklemesi) yine de bir eğitim çalıştırmasından diğerine
tam olarak uydurulmuş modelini --- ve dolayısıyla test-kümesi skorunu ---
değiştirir. Bunu doğrudan ölçmek için, kazanan modelin nihai
konfigürasyonu, veri bölmesi ve hiperparametreler sabit tutularak ve
yalnızca modelin kendi rastgele tohumu değiştirilerek 20 kez daha
yeniden eğitilir ve her seferinde aynı sabit karar eşiği altında test
bölümü üzerinde değerlendirilir; ortaya çıkan test F1'inin ortalaması ve
standart sapması (Bölüm~\ref{sec:results}E), kazanan modeli en yakın
rakibinden ayıran marjla karşılaştırılır, bu marjın olağan
eğitim-tohumu gürültüsüne göre büyük olup olmadığını değerlendirmek için.
Bu analiz, \textit{zaten dondurulmuş} bir konfigürasyonu yalnızca kendi
varyansını ölçmek amacıyla yeniden değerlendirdiğinden --- yeni bir seçim
kararı vermez ve konfigürasyonları karşılaştırmaz --- test bölümünü
herhangi bir karara-ilişkin kullanıma yeniden açmaz ve yukarıda
açıklanan tek dondurulmuş-konfigürasyon değerlendirmesinin yerine değil,
ondan sonra çalıştırılır."""

p(cp(iiig2b))
p()

p(r"\subsection{Açıklanabilirlik Yöntemleri}")

iiih1 = r"""Kazanan model, birbirinden matematiksel olarak bağımsız olmaları
nedeniyle seçilen iki yöntemle açıklanır; böylece aralarındaki uyuşma,
ikisinden birinin yönteme özgü bir yapaylık olmadığına dair kanıttır.
SHAP~\cite{ref21}, her özniteliğe $j$ bir Shapley değeri atar:
$$\phi_j = \sum_{S \subseteq F\setminus\{j\}} \frac{|S|!\,(|F|-|S|-1)!}{|F|!}\left[f_x(S\cup\{j\}) - f_x(S)\right] \eqno{(6)}$$
--- kalan özniteliklerin her olası sıralaması genelinde ortalama marjinal
katkısı --- yerel doğruluğu (açıklama modelin çıktısına tam olarak
toplanır), eksikliği (bulunmayan bir öznitelik sıfır katkı alır) ve
tutarlılığı (bir özniteliğin katkısı, modele marjinal katkısı azalmadıkça
azalamaz) sağlayan tek tahsistir. Ağaç toplulukları için, TreeSHAP bu
değerleri, ağaç yapısını doğrudan kullanarak, üstel yerine polinom
zamanda tam olarak hesaplar. LIME~\cite{ref22} bunun yerine yerel bir
vekil (surrogate) model uydurur:
$$\xi(x) = \arg\min_{g \in G} \mathcal{L}(f,g,\pi_x) + \Omega(g), \eqno{(7)}$$
burada $g$, bir yakınlık çekirdeği $\pi_x$ ile ağırlıklandırılmış, $x$'in
rastgele bozulmalarına (perturbations) uydurulmuş basit (doğrusal) bir
modeldir ve $\Omega$, vekil karmaşıklığını cezalandırır. LIME'ın
bozulma-örneklemesi rastgele (stochastic) olduğundan, örnek-başına
açıklaması tohuma bağımlıdır; bu, açıklayıcıyı (aşağıda açıklanan
doğrulama örnekleminden alınan) sabit 30-örneklik bir alt küme üzerinde
20 farklı tohum altında yeniden çalıştırarak ve her
örneğin ilk-5 atfedilen özniteliğinin tohum çiftleri genelinde ortalama
ikili Jaccard örtüşmesini ($J(A,B)=|A\cap B|/|A\cup B|$) ölçerek doğrudan
nicelenir --- \cite{ref23} geleneğinde bir kararlılık indeksi. Her iki
yöntem de, yöntem başına farklı boyutlu örneklemler yerine, aynı, tek,
katmanlı $n=1{,}000$ doğrulama örneklemi üzerinde (doğrulama bölümünün
kendi \%79.6/20.4 zararsız/saldırı dengesiyle orantılı biçimde
katmanlanmış) çalıştırılır; böylece sıralamaları
arasındaki herhangi bir ayrışma, her yönteme gösterilen verideki bir
farka atfedilemez. LIME yalnızca örnek-başına (yerel) açıklamalar
ürettiğinden, bu çalışmada raporlanan toplu LIME öznitelik sıralaması,
örneklenen örnekler genelinde örnek-başına vekil-model katsayılarının
bir ortalamasıdır --- SHAP'ın tutarlılık aksiyomuna benzer bir toplama
garantisi olmayan bir yaklaşıklama, ima edilmek yerine açıkça belirtilen
bir sınırlılık."""

p(cp(iiih1))
p()

p(r"\subsubsection{Çapraz-Model Açıklanabilirlik}")

iiih2 = r"""Yukarıdaki SHAP-karşı-LIME
karşılaştırması modeli sabit tutar ve açıklayıcıyı değiştirir, bu nedenle
ikisi arasındaki uyuşma yönteme-özgü bir yapaylığa karşı kanıttır ama
\textit{modele}-özgü bir yapaylığa karşı değildir: bir öznitelik
sıralaması yine de verideki altta yatan sinyalin bir özelliğinden çok,
belirli kazanan modelin bir tuhaflığı olabilir. Bunu ele almak için,
SHAP ayrıca, özdeş protokol ve özdeş katmanlı doğrulama örneklemi
altında, ikinci-sırada model (Bölüm~\ref{sec:results}E) için de
hesaplanır --- farklı bir aileden, bağımsız olarak eğitilmiş ikinci bir
model. İki modelin SHAP sıralamaları arasındaki uyuşma, bu makale
boyunca sıra karşılaştırması için kullanılan aynı iki istatistikle,
Kendall $\tau$ (tam 39-özniteliklik sıralama üzerinde) ve ilk-10 Jaccard
örtüşmesiyle, ölçülür; böylece ``en önemli öznitelikler kararlıdır''
bulgusu tek bir mimariye değil veriye atfedilebilir (Bölüm~\ref{sec:results}G)."""

p(cp(iiih2))
p()

# ------------------------------------------------------------ BÖLÜM IV
p(r"\section{Bulgular}\label{sec:results}")
p(r"\subsection{Veri Hazırlığı Bulguları}")

iva1 = r"""Ham dosya (kayıtlı bir SHA-256 sağlama toplamına, \texttt{0306261f...272ec10},
karşı doğrulanmış 45,019,243 satır; yayımlanan depodaki
\texttt{data/raw/CIC2023\_FULL\_MERGED.csv.sha256} dosyasında saklanır),
ikili alt kümeye (zararsız ve MITM-ArpSpoofing trafiği;
Şekil~\ref{fig:f1}) süzülmüştür; bu küme içinde 39 öznitelik sütunundan en
az birinde eksik değeri olan 679 satır bulunmuştur; bunlar çıkarılmış ve
1,345,764 satırlık bir tekilleştirme-öncesi ikili alt küme verilmiştir.
Tekilleştirme (Bölüm~\ref{sec:method}A), 29,412 tam-yinelenen satırı
(\%2.19; bunların 25,407'si saldırı satırı, 4,005'i zararsız --- aşağıda
belgelenen yinelemedeki keskin sınıf asimetrisiyle tutarlı) çıkarmış,
1,316,352 satır bırakmıştır; bunlar daha sonra 70/15/15 oranında
921,446 eğitim, 197,453 doğrulama ve 197,453 test satırına bölünmüştür
(her bölümde \%79.56 zararsız / \%20.44 saldırı, Şekil~\ref{fig:f2}).
\textbf{Bölümler-arası doğrulama sıfır kalan örtüşmeyi doğrular}: her
bölümdeki her satır için 39 özniteliği artı etiketi özetleyip ortaya
çıkan üç kümeyi ikili olarak kesiştirmek, eğitim--doğrulama = 0 satır,
eğitim--test = 0 satır, doğrulama--test = 0 satır verir. Tam-yinelenen-satır
bölümler-arası örtüşme burada yapısal olarak imkânsızdır (Bölüm~\ref{sec:method}B), çünkü
bölme zaten-tekilleştirilmiş bir popülasyon üzerinde yapılmaktadır.
Ayrı olarak, ve tasarım gereği kaldırılmadan, 1,060 satırın (tekilleştirilmiş
popülasyonun \%0.08'i) 39 özniteliği karşı sınıfın bir satırıyla özdeştir
--- Bölüm~\ref{sec:method}A'da açıklanan etiket-belirsizliği tavanı. Bu
rakam tekilleştirilmiş popülasyondaki kalan örnekleri sayar; tam
yinelenenler zaten kaldırılmıştır."""

iva2 = r"""Tam 45,0 milyon satırlık külliyatın kategori-düzeyinde bir kırılımı ---
ham külliyatın kendisinin bir özelliği ve bu nedenle bu çalışmanın kendi
bölme protokolünden etkilenmeyen --- \%65.18 yinelemeyi DDoS trafiğine ve
\%48.71'i DoS trafiğine atfeder; bu iki taşkın-türü kategori külliyatın
satırlarının \%89'unu birlikte oluşturur, bu çalışmada kullanılan
MITM-ArpSpoofing sınıfı için \%8.98'e ve zararsız trafik için \%0.47'ye
karşı; bu, aynı ham veri kümesi için başka bir yerde raporlanan önemli
ölçüde daha yüksek \%53.34'lük bir yineleme oranını~\cite{ref10} uzlaştırır,
o toplu rakam neredeyse tamamen bu çalışmanın ikili alt kümesinin yapı
gereği dışladığı taşkın-türü kategorilerden kaynaklanmaktadır. ARP
spoofing'in kendi ham-dosya yineleme oranı (\%8.98), başka bir
taşkın-olmayan kategoriyle, Mirai botnet trafiğiyle (\%8.58), aynı
büyüklük mertebesindedir --- bu veri kümesinde yineleme oranının,
ölçüm yöntemindeki herhangi bir tutarsızlıktan çok her saldırının
altta yatan ağ davranışını (hacimsel bir taşkın, yapı gereği neredeyse
özdeş paketleri tekrarlar; hedefli bir sahtekârlık öyle yapmaz) izlediğinin
bir kanıtı (Bölüm~\ref{sec:discussion}B). Bu ham-dosya, yalnızca-öznitelik
rakamı (\%8.98), bu çalışmanın kendi öznitelik-\textit{ve}-etiket,
bölme-öncesi tekilleştirme oranından (ikili alt kümede \%2.19, yukarıda)
farklı bir niceliktir: ham-dosya rakamı herhangi bir alt küme
oluşturulmadan önce kategori başına hesaplanır ve yalnızca-öznitelik
eşleşmelerini sayar (etiketi yok sayarak), \%2.19'luk rakam ise zaten
filtrelenmiş ikili alt küme üzerinde tam öznitelik-\textit{ve}-etiket
eşleşmelerini sayar --- ikisi de gerçek, doğru hesaplanmış istatistiklerdir,
farklı soruları yanıtlarlar, bir tutarsızlık değil."""

for para in (iva1, iva2):
    p(cp(para))
    p()

fig_narrow("fig:f2", "fig02_class_distribution.pdf",
    cp("Eğitim, doğrulama ve test bölümleri genelinde sınıf dağılımı (zararsız/saldırı)."))

p(r"\subsection{Öznitelik Mühendisliği Bulguları}")

ivb1 = r"""Altı aday mühendislik özniteliğinden
ikisi önceden ilan edilmiş taramayı geçmiştir (\texttt{ttl\_deviation}:
Cliff's delta = 0.1810, MI = 0.0717, \texttt{Time\_To\_Live}'a karşı
$\max|\rho|$ = 0.641, sabit-oran = 0.0818; \texttt{size\_range\_ratio}:
delta = 0.1911, MI = 0.1553, \texttt{Variance}'a karşı $\max|\rho|$ =
0.635, sabit-oran = 0.0631). Diğer dördü reddedilmiştir:
\texttt{arp\_isolation\_score}, 0.000'lık bir Cliff's delta için;
\texttt{arp\_without\_dhcp} (delta = 0.0518) ve
\texttt{size\_cv} (delta = 0.1125), 0.15'lik etki-büyüklüğü eşiğinin
altında kalarak; ve \texttt{header\_to\_size\_ratio}, etki-büyüklüğü
eşiğini geçmesine rağmen mevcut bir öznitelikle korelasyon tavanını aşarak
(delta = 0.2456, ama \texttt{AVG}'ye karşı $\max|\rho|$ = 0.9518).
Tek-değişkenli taramayı geçen iki
öznitelik, sabit, geçici bir LightGBM konfigürasyonu altında
39-özniteliklik taban kümeye eklendiğinde doğrulama ablasyon F1'inde
+0.0006'lık bir değişim üretmiştir (0.9136 taban vs.\ 0.9142
genişletilmiş); bu, resmi bir yeniden-örnekleme testi olmadan
gürültüden açıkça ayırt edilemez olarak yargılanmıştır, bu nedenle iki
öznitelik eklenmemiş ve tüm sonraki sonuçlar özgün 39-özniteliklik
kümeyi kullanmıştır. Bu +0.0006, daha sonra kazanan modelin kendi
eğitim-tohumu standart sapmasının 2.81 katı olduğu gösterilen +0.0008
test-bölümü marjıyla (Bölüm~\ref{sec:results}E) ölçek olarak doğrudan
karşılaştırılamaz: o karşılaştırma, kazanan modelin dondurulmuş
\textit{nihai} konfigürasyonu altında test bölümü üzerinde ölçülür ve
bu konfigürasyonun eğitim-tohumu standart sapması (0.00028) doğrudan
ölçülmüştür; bu ablasyon kontrolü için kullanılan geçici,
dondurulmamış konfigürasyon için karşılık gelen bir tohum-varyansı
ölçümü yoktur, dolayısıyla burada aynı gürültü tabanı öne
sürülemez. Ablasyon kararı ayrıca yönü itibarıyla muhafazakârdır ---
bir bulgu raporlamak yerine bir öznitelik eklememek --- bu nedenle
buradaki bir hata bu çalışmanın iddialarını abartmak yerine
küçümser, marj karşılaştırmasının aksine, ki o karşılaştırmanın
kendisi raporlanan bir bulgudur.
Şekil~\ref{fig:f3}, bağlam için, etiketle tek-değişkenli Spearman
korelasyonuna göre en ayırt edici \textit{özgün} özniteliklerin
sınıf-bazlı dağılımlarını ve ikili korelasyon yapısını göstermektedir ---
üçüncü, tarama-aşaması bir sıralama, şunların hepsinden ayrı: (i) bu
alt bölümü açan ROC-AUC/Cliff's-delta/karşılıklı-bilgi sıralaması,
aynı 39 özgün öznitelik üzerinde ama Spearman korelasyonundan farklı üç
istatistikle hesaplanmış; (ii) yukarıda altı mühendislik-aday
özniteliği için kullanılan Cliff's-delta etki büyüklükleri ve bunların
önceden ilan edilmiş eşikleri; ve (iii) Bölüm~\ref{sec:results}G'de raporlanan,
kazanan modelin SHAP-tabanlı önem sıralaması. Dört sıralamanın tümü
meşru, farklı amaçlara hizmet eden öznitelik-önem bakış açılarıdır ve
birebir uyuşmaları beklenmez."""

ivb0 = r"""\textit{Bu alt bölümdeki her skor, tekilleştirilmiş, bölünmüş protokolün
(Bölüm~\ref{sec:method}A) eğitim veya doğrulama bölümü üzerinde
ölçülmüştür.} Bölüm~\ref{sec:method}C'de açıklanan tek-değişkenli tarama, 39 özgün
özniteliğin tümüne uygulandığında, üç istatistiğinden ikisinde yakından
uyuşur: yön-bağımsız ROC-AUC'ye göre en güçlü dört tekil öznitelik ---
\texttt{IAT} (0.6987), \texttt{Rate} (0.6941), \texttt{Protocol\_Type} (0.5948) ve
\texttt{Time\_To\_Live} (0.5892) --- mutlak Cliff's delta'ya göre de aynı
sırayla (sırasıyla 0.3974, 0.3882, 0.1895, 0.1784) sıralanır. Karşılıklı
bilgi (mutual information) kısmen farklı bir tablo çizer:
\texttt{Time\_To\_Live} (0.1161) ve \texttt{Protocol\_Type} (0.1129),
\texttt{IAT} (0.0579) ve \texttt{Rate} (0.0547)'nin önüne geçer; Bölüm~\ref{sec:method}C'nin
$k$-en-yakın-komşu MI kestiricisinin kendi kararsızlığına bağladığı türden
bir uyuşmazlıktır bu, gerçek bir sıralama tersine dönmesi değil. Hiçbir
tekil özniteliğin ROC-AUC'si 0.70'i geçmez, bu da bu çalışmanın daha
geniş bulgusuyla (Bölüm~\ref{sec:discussion}B) tutarlıdır: hiçbir öznitelik bu
görevi tek başına çözmez."""

p(cp(ivb0))
p()

p(cp(ivb1))
p()

p(r"\begin{figure*}[!tbp]")
p(r"\centering")
p(r"\includegraphics[width=0.85\textwidth]{fig03a_feature_distributions.pdf}")
p(r"\vspace{4pt}")
p(r"\includegraphics[width=0.4\textwidth]{fig03b_correlation_heatmap.pdf}")
p(r"\caption{" + cp("(a) Etiketle tek-değişkenli Spearman korelasyonuna göre en ayırt edici sekiz özniteliğin sınıf-bazlı dağılımı (1.--99. yüzdelik dilim aralığı); (b) aynı sıralamaya göre en iyi 15 özniteliğin Spearman korelasyon ısı haritası. Paneller sol-üst köşelerinde (a)/(b) olarak etiketlenmiştir; panel (a)'nın üstünde gösterilen Zararsız\\slash{}ARP Spoofing lejantı, panelin sekiz alt-grafiğinin tümüne uygulanır. İki öznitelik (\\texttt{Telnet}, \\texttt{SMTP}), eğitim bölümünde sabittir, bu nedenle etiketle korelasyonları tanımsızdır; sıfır korelasyonlu sayılmak yerine her iki sıralamadan da çıkarılmıştır.") + "}")
p(r"\label{fig:f3}")
p(r"\end{figure*}")
p()

p(r"\subsection{Ön İşleme Kararlarının Karşılaştırılması}")

ivc1 = r"""\textit{Bu alt bölümdeki her skor doğrulama bölümü üzerinde ölçülmüştür;
test bölümüne hiçbir ön işleme kararı için başvurulmamıştır.} Lojistik
regresyonun F1'i ölçeklenmemişken 0.3279, standart ölçekleme altında
0.4901 ve gürbüz ölçekleme altında 0.4907'dir --- üçü de scikit-learn'ün
varsayılan hiperparametreleriyle ($C=1$) ve varsayılan 0.5 eşiğiyle
ölçülmüştür, çünkü bu karşılaştırmanın amacı yalnızca ölçeklemenin
etkisini yalıtmaktır; bu skorlar dolayısıyla bu makalenin başka
yerlerindeki lojistik regresyon F1'iyle (örn., Bölüm~\ref{sec:results}D),
ayarlanmış elle-seçilmiş konfigürasyonu ve kendi F1-optimal eşiğini
kullanan) karşılaştırılabilir değildir. LightGBM'in F1'i ölçekleyiciler
arasında 0.0001'den az değişmiştir (0.9136 ölçeklenmemiş vs.\ 0.9136
gürbüz-ölçekli), ölçekten-bağımsız bir bölünme kuralının beklenen
davranışı. Gürbüz ölçekleme tüm modeller için tutulmuştur. Yalnızca bu
karşılaştırma için kullanılan sabit bir LightGBM konfigürasyonu altında
--- Bölüm~\ref{sec:results}D'den itibaren raporlanan ayarlanmış
konfigürasyon değil --- üç dengesizlik stratejisi F1 = 0.9136
(müdahalesiz), 0.9009 (sınıf ağırlıklandırması --- yanlış-pozitif oranını
üçten fazla katlayarak satın alınan 0.035'lik bir duyarlılık kazancı,
0.0080 $\rightarrow$ 0.0258) ve 0.9125 (SMOTE) üretmiştir; müdahalesiz
seçenek tutulmuştur. F1-optimal karar eşiği (0.4638) daha sonra aynı
doğrulama bölümü üzerinde, aynı geçici konfigürasyon altında seçilmiş,
F1'i varsayılan 0.5'e göre marjinal olarak iyileştirmiştir (0.9141'e
karşı 0.9136). Bu eşik ve konfigürasyon, bu alt bölümdeki
ölçekleme/dengesizlik/eşik-metodolojisi karşılaştırmasına özgüdür; bu
makaledeki her sonraki elle-seçilmiş-konfigürasyon sonucu
(Bölüm~\ref{sec:results}D'den itibaren) bunun yerine LightGBM'in kendi
ayarlanmış elle-seçilmiş konfigürasyonunu ve kendi ayrı ayrı seçilmiş
eşiğini kullanır; bu, farklı temel konfigürasyon hesaba katılmadan
yukarıdaki 0.4638 değeriyle doğrudan karşılaştırılabilir değildir. Aynı
doğrulama bölümü üzerinde değerlendirilen saf bir çoğunluk-sınıfı taban
çizgisi, her saldırıyı kaçırırken (F1 = 0.0000) \%79.56 doğruluğa ulaşır;
bu, yalnızca doğruluğun bu görev için uygun olmayan bir birincil ölçüt
olduğunu doğrular."""

p(cp(ivc1))
p()

p(r"\subsection{Model Karşılaştırması}")

ivd1 = r"""\textit{Aksi belirtilmedikçe, bu alt bölümdeki her skor doğrulama bölümü
üzerinde ölçülmüştür; test bölümüne Bölüm~\ref{sec:results}E'ye kadar
başvurulmaz.} Model başına tek bir elle-seçilmiş konfigürasyon altında,
doğrulama bölümü üzerinde değerlendirildiğinde, altı aile şu sırayla
sıralanmıştır: LightGBM (0.9157) $>$ XGBoost (0.9135) $>$ Random Forest
(0.9115) $>$ CatBoost (0.9095) $>$ MLP (0.9001) $>$ Lojistik Regresyon
(0.5279); beş-katlamalı çapraz doğrulama (eğitim bölümü üzerinde
hesaplanır, burada yalnızca \textit{sıralamayı} kontrol etmek için
kullanılır, yukarıdaki doğrulama skorlarını yeniden kestirmek için değil)
aynı sıralamayı doğrulamıştır (LightGBM 0.9148 $\pm$ 0.0023, ağaç
toplulukları arasında en düşük katlamadan-katlamaya varyans ---
Şekil~\ref{fig:f4})."""

ivd_hpo = r"""Eşit-bütçeli bir hiperparametre araması (model başına 40 Optuna TPE
denemesi, özdeş üç-katlamalı çapraz doğrulama bölmeleri, örnekleyici
tohumu 42; Bölüm~\ref{sec:method}F), dört ağaç topluluğu arasında
elle-seçilmiş sıralamanın yalnızca ilk ikisini doğrulamıştır ---
LightGBM önde (ÇD F1 = 0.9164, doğrulama F1 = 0.9180), ardından XGBoost
(0.9160 / 0.9177) --- ama alttaki ikiliyi yer değiştirmiştir: CatBoost
(0.9137 / 0.9152) artık Random Forest'ı (0.9058 / 0.9071) geride
bırakmaktadır, bu da elle-seçilmiş sıradaki (Random Forest'ın 0.9115 ile
CatBoost'un 0.9095'inin üzerinde olduğu) durumu tersine çevirir
(Tablo~\ref{tab:hpsearch}).
İlk-10-Aralık sütunu, her modelin kendi 40-denemelik araması içindeki en
iyi ve onuncu-en-iyi denemenin çapraz-doğrulama F1'i arasındaki farkı
raporlar; bu, sıralamanın ne kadarının arama gürültüsünü mü yoksa
gerçek bir kapasite farkını mı yansıttığına dair bir vekildir: LightGBM'in
aralığı en dardır (0.0005) ve Random Forest'ınki en geniştir (0.0193,
LightGBM'inkinin kabaca 39 katı ve diğer iki artırma ailesininkinin
13--24 katı); bu, LightGBM'in yaprak-öncelikli büyüme stratejisi ve daha düşük
ağaç-başına maliyetin, sabit bir 40-denemelik bütçe içinde güçlü
konfigürasyonlara daha tutarlı biçimde yakınsamasına izin vermesiyle
tutarlıdır; Random Forest'ın torbalanmış (bagged), derinlik-sınırlı
ağaçları ise uzayın değerinin daha fazlasını bu bütçe içinde çözümsüz
bırakır. Arama süresi, aramanın kendisinin herhangi bir özelliğinden çok
konfigürasyon-başına eğitim maliyetiyle ölçeklenmiştir (LightGBM'in 40
deneme için toplam 736.9~sn'sine karşı Random Forest'ın 9,279.2~sn'si,
Random Forest'ın kendi model-başına eğitim süresinin LightGBM'inkinin
kabaca 19 katı olmasının doğrudan bir sonucu --- Tablo~\ref{tab:hpsearch}'ün
Eğitim-süresi sütunu). Lojistik regresyon ve MLP, Bölüm~\ref{sec:method}F'de
verilen nedenle bu aramanın parçası değildi (ikisi de arama yarışmacısı
değil sabit-konfigürasyonlu kontrol olarak tutuldu); bu alt bölümün
açılış paragrafındaki tek elle-seçilmiş-konfigürasyon skorları
(sırasıyla 0.5279 ve 0.9001) değişmeden taşınmıştır."""

p(cp(ivd1))
p()

fig_wide("fig:f4", "fig04_cv_boxplot.pdf",
    cp("Beş-katlamalı çapraz doğrulama F1 dağılımı, altı model; her kutu, model başına 5 katlama değerini özetler. Modeller, soldan sağa kendi beş-katlamalı ÇD medyan F1'ine göre (azalan) sıralanmıştır, bu da Random Forest'ı CatBoost'un önüne yerleştirir; bu, Tablo~\\ref{tab:finaltest}'in test-F1 sıralamasından (Bölüm~\\ref{sec:results}E) farklıdır, orada CatBoost, Random Forest'ın önündedir ve bu makaledeki her diğer şekil ve tablo o sabit test-F1 sırasını kullanır."))

p(cp(ivd_hpo))
p()

p(r"""\begin{table*}[!tbp]
\centering
\caption{Eşit-Bütçeli Hiperparametre Araması (40 Deneme, 3-Katlamalı ÇD, Özdeş Katlamalar, Tohum=42)}
\label{tab:hpsearch}
\footnotesize
\begin{tabular}{@{}lcccccccc@{}}
\toprule
Model & Aranan / sabit parametre & ÇD F1 & Doğrulama F1 & İlk-10 aralık & Eğitim süresi & Model boyutu & Arama süresi \\
\midrule
LightGBM & 9 / 2 & 0.9164 & 0.9180 & 0.0005 & 9.37~sn & 8.026~MB & 736.9~sn \\
XGBoost & 8 / 3 & 0.9160 & 0.9177 & 0.0008 & 15.16~sn & 7.142~MB & 904.6~sn \\
CatBoost & 8 / 3 & 0.9137 & 0.9152 & 0.0015 & 44.61~sn & 5.239~MB & 2,084.4~sn \\
Random Forest & 8 / 2 & 0.9058 & 0.9071 & 0.0193 & 178.84~sn & 18.966~MB & 9,279.2~sn \\
\bottomrule
\end{tabular}
\vspace{2pt}

{\footnotesize ``Sabit,'' arama tohumunun kendisi hariç tüm denemeler
boyunca sabit tutulan her constructor argümanını sayar
(Tablo~\ref{tab:searchspace}, Ek~\ref{app:hp}, her birini adıyla listeler).
Eğitim süresi burada, aramanın kendisi sırasında
kullanılan daha küçük 3-katlamalı ÇD eğitim alt kümesi üzerinde tek bir
fit'tir; Tablo~\ref{tab:finaltest}'te raporlanan nihai modelin tam-eğitim-bölümü
süresiyle aynı değildir ve ikisi doğrudan karşılaştırılamaz --- göreli
hız sıralaması modeller arasında değişebilir (örn. LightGBM burada
XGBoost'tan hızlıdır, ama tam eğitim bölümü altında marjinal olarak
daha yavaştır; Bölüm~\ref{sec:results}E).}
\end{table*}
""")

ivd4 = r"""LightGBM'in yaprak-sayısı parametresinin (\texttt{num\_leaves}) diğer üç
ailenin varsayılan büyüme stratejileri altında doğrudan bir karşılığı
yoktur ve dengelenemeyen tek mimari asimetridir arama-uzayı boyutunda
(Bölüm~\ref{sec:method}F); sabit tutulan her diğer parametre, model
kapasitesi üzerinde hiçbir etkisi olmayan bir tekrarlanabilirlik veya
hesaplama-işlenebilirlik ayarıdır (rastgele tohum, ağaç yöntemi,
ayrıntı düzeyi)."""

p(cp(ivd4))
p()

fig_wide("fig:fconv", "fig_convergence.pdf",
    cp("En-iyi-bulunan çapraz-doğrulama F1'i (eşit-bütçeli arama) deneme indeksinin bir fonksiyonu olarak, dört ağaç-topluluğu ailesinin tümü; her eğri, o ailenin kendi 40-denemelik dizisinin $\\max_{k \\le t}$'sidir. Deneme indekslemesi 0-tabanlıdır, yani $t=0$ ilk denemeyi belirtir; metindeki ``ilk deneme'' ifadesi buna göre bu eksenin en soldaki noktasını belirtir."))

ivd5 = r"""LightGBM'in en-iyi-bulunan çapraz-doğrulama F1'i, daha ilk denemede
(0.9159) kendi nihai en-iyisinin (0.9164) 0.001'i içindedir; XGBoost ve
CatBoost, kendi nihai en-iyilerinin (sırasıyla 0.9160 ve 0.9137) aynı
0.001 marjı içine girmeden önce belirgin biçimde daha uzun sürer ---
sırasıyla deneme 16 ve deneme 30; Random Forest'ın en-iyi-bulunanı ise
kendi nihai en-iyisine (0.9058) ancak deneme 13'te ulaşır, bu da
Tablo~\ref{tab:hpsearch}'de zaten raporlanan belirgin biçimde daha geniş
ilk-10-deneme aralığıyla tutarlıdır. Bu şekilden bir arama
\textit{doygunluğu} iddiası --- daha uzun bir bütçenin hiçbir aile için
daha iyi bir konfigürasyon bulamayacağı --- ne yapılmakta ne de
desteklenmektedir; Tablo~\ref{tab:hpsearch}'in İlk-10-aralık sütunu bu
soruyu yanıtlamak üzere tasarlanmamıştır ve bu çalışma, bunu doğrudan
sınamak için arama bütçesini genişletmemektedir."""

p(cp(ivd5))
p()

p(r"\FloatBarrier")

p(r"\subsection{Seçimin Doğrulanması}")

ive1 = r"""Bölüm~\ref{sec:method}G'nin karar kuralı altında, LightGBM ---
elle-seçilmiş altı-model karşılaştırmasındaki (Bölüm~\ref{sec:results}D,
doğrulama F1 = 0.9157) öncü aday --- kendi eşit-bütçeli arama-bulunmuş
konfigürasyonuna (doğrulama F1 = 0.9180) karşı, yalnızca-doğrulama bir
eşleştirilmiş bootstrap (1.000 yeniden örneklem) ile karşılaştırılmıştır:
fark (arama-bulunmuş eksi elle-seçilmiş) +0.0024, \%95 GA [+0.0015,
+0.0033] idi --- 1.000 bootstrap yeniden örneklemi genelindeki eşleştirilmiş
farkın ortalaması, yukarıdaki iki nokta-tahmini F1 skoru arasındaki fark
değil (0.9180 $-$ 0.9157 = 0.0023); Tablo~\ref{tab:pairdiff}'te olduğu gibi, iki
nicelik yakındır ama kuruluş gereği sayısal olarak özdeş değildir ---
sıfırı dışlıyor ve arama-bulunmuş konfigürasyonu
destekliyordu, bu nedenle LightGBM'in nihai konfigürasyonu olarak
benimsenmiştir. XGBoost, CatBoost ve Random Forest --- öncü aday
olmayan üç ağaç-topluluğu ailesi --- her biri kendi eşit-bütçeli
arama-bulunmuş konfigürasyonunu doğrudan benimsemiştir
(Bölüm~\ref{sec:method}G); lojistik regresyon ve MLP,
sabit-konfigürasyonlu kontroller olarak elle-seçilmiş konfigürasyonlarını
korumuştur (Bölüm~\ref{sec:method}F)."""

ive2 = r"""Yukarıdaki kararla her ailenin nihai konfigürasyonu sabitlendikten
sonra, test bölümü, her ailenin dondurulmuş konfigürasyonunun bu
çalışmanın tek test-bölümü değerlendirmesi için, model seçimi amacıyla
bir kez açılmıştır (Bölüm~\ref{sec:method}A) (aşağıdaki Eğitim-Tohumu
Varyansı kontrolü de bu aynı açılış üzerinde değerlendirilir, ikinci
bir açılış değildir): altı nihai
konfigürasyonun her biri, tam eğitim bölümü üzerinde eğitilmiş ve kendi
seçilmiş eşiğinde, \%95 güven aralıkları sağlayan eşleştirilmiş bir
bootstrap (1.000 yeniden örneklem, modeller arasında özdeş yeniden
örneklenmiş indeksler) ile bir kez değerlendirilmiştir ---
Tablo~\ref{tab:finaltest}. LightGBM en yüksek nokta-tahmini test F1'ine
ulaşmıştır (0.9190, \%95 GA [0.9170, 0.9209]), XGBoost'un (0.9182,
[0.9161, 0.9202]), CatBoost'un (0.9165, [0.9145, 0.9185]) ve Random
Forest'ın (0.9098, [0.9076, 0.9119]) hemen önünde; MLP (0.9011, [0.8989,
0.9034]) ve lojistik regresyon (0.5320, [0.5276, 0.5362]), bu çalışmadaki
her önceki karşılaştırmayla tutarlı geniş bir farkla geride kalmıştır. Her
modelin nihai konfigürasyonunun tam parametre değerleri
Tablo~\ref{tab:finalconfigs}'te, Ek~\ref{app:hp}'te verilmiştir."""

ive3 = r"""LightGBM'e karşı eşleştirilmiş bootstrap farkları (Tablo~\ref{tab:pairdiff})
marjın --- \%95 GA sıfırı dışlıyor --- Random Forest'a (+0.0092, [+0.0079,
+0.0103]), CatBoost'a (+0.0025, [+0.0015, +0.0035]), MLP'ye (+0.0179,
[+0.0165, +0.0193]) ve lojistik regresyona (+0.3870, [+0.3826, +0.3917])
karşı istatistiksel olarak anlamlı olduğunu, ancak XGBoost'a karşı
\textbf{olmadığını} (+0.0008, \%95 GA [$-$0.0001, +0.0016]) gösterir: aralık
sıfırı içerir, bu nedenle LightGBM'in nokta-tahmini üstünlüğü özellikle
XGBoost'a karşı bu test bölümünde örnekleme gürültüsünden ayırt
edilemez. İkincil seçim ölçütleri de (Bölüm~\ref{sec:method}G) bu berabere
durumunu LightGBM lehine çözmez: kendi ilgili nihai konfigürasyonları
altında, XGBoost daha hızlı eğitilmiş (22.51~sn'ye
karşı 22.71~sn, ihmal edilebilir bir fark, \%1'in altında) ve daha küçük
bir model üretmiştir (7.142~MB'a karşı 8.026~MB, göreli olarak yaklaşık
\%11'lik bir fark, F1 farkına oranla belirgin biçimde daha büyük); ancak
her iki model de aynı dağıtım-boyutu sınıfında kalmaktadır, bu nedenle
bu durum XGBoost için net bir ikincil-ölçüt avantajına denk gelmez.
LightGBM,
bu çalışmanın birincil seçim ölçütüyle tutarlı biçimde, F1
nokta-tahmini gerekçesiyle kazanan model olarak raporlanır ve bu
makalenin geri kalanında böyle kullanılmaya devam eder
(Bölüm~\ref{sec:results}F, \ref{sec:results}G, \ref{sec:discussion}A) ---
ancak hem birincil hem de ikincil ölçütlerde XGBoost ile istatistiksel
berabere durumu aşağıda
eğitim-tohumu varyansı altında ve Bölüm~\ref{sec:discussion}A'da yeniden
ele alınır."""

ive3b = r"""Üçüncü bir pratik ölçüt, çıkarım gecikmesi,
Tablo~\ref{tab:finaltest}'te bütünlük için raporlanır ama kasıtlı olarak
seçim gerekçesinin bir parçası değildir: LightGBM (1.000 satır başına 7.1~ms) genel olarak en
hızlı model değildir, ağaç toplulukları arasında XGBoost'un (5.4~ms) ve
CatBoost'un (6.9~ms) ve hem MLP'nin (2.4~ms) hem de lojistik
regresyonun (1.1~ms) kesin olarak gerisinde kalır."""

p(cp(ive1))
p()

fig_narrow("fig:f5", "fig05_threshold_curve.pdf",
    cp("Karar eşiğinin bir fonksiyonu olarak F1 (doğrulama bölümü), LightGBM'in nihai (arama-bulunmuş) konfigürasyonu; seçilen eşik (0.4307) işaretlenmiştir."))

p(r"\FloatBarrier")

for para in (ive2, ive3, ive3b):
    p(cp(para))
    p()

p(r"""\begin{table*}[!tbp]
\centering
\begin{threeparttable}
\caption{Nihai Test Değerlendirmesi (\%95 Eşleştirilmiş-Bootstrap GA, $n=197{,}453$; Her Ağaç Topluluğu Kendi Nihai Konfigürasyonu Altında)}
\label{tab:finaltest}
\tiny
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lcccccccccc@{}}
\toprule
Model & Eşik & F1 (\%95 GA) & Kes. & Duy. & PR-AUC & ROC-AUC & YPO & Eğitim & Boyut & Gec. \\
\midrule
LightGBM & 0.4307 & 0.9190 [0.9170, 0.9209] & 0.9588 & 0.8825 & 0.9621 & 0.9794 & 0.0098 & 22.71\,sn & 8.026\,MB & 7.1\,ms \\
XGBoost & 0.4571 & 0.9182 [0.9161, 0.9202] & 0.9596 & 0.8802 & 0.9614 & 0.9789 & 0.0095 & 22.51\,sn & 7.142\,MB & 5.4\,ms \\
CatBoost & 0.4391 & 0.9165 [0.9145, 0.9185] & 0.9593 & 0.8773 & 0.9597 & 0.9777 & 0.0096 & 58.43\,sn & 5.239\,MB & 6.9\,ms \\
Random Forest & 0.3914 & 0.9098 [0.9076, 0.9119] & 0.9556 & 0.8682 & 0.9530 & 0.9731 & 0.0104 & 177.50\,sn & 18.966\,MB & 59.4\,ms \\
MLP & 0.4598 & 0.9011 [0.8989, 0.9034] & 0.9454 & 0.8608 & 0.9488 & 0.9712 & 0.0128 & 203.48\,sn & 0.128\,MB & 2.4\,ms \\
Lojistik Reg. & 0.3696 & 0.5320 [0.5276, 0.5362] & 0.6050 & 0.4747 & 0.5951 & 0.7971 & 0.0796 & 139.92\,sn & 0.002\,MB & 1.1\,ms \\
\bottomrule
\end{tabular}
\begin{tablenotes}
\footnotesize
\item[$\bullet$] MITM-ArpSpoofing pozitif sınıftır: F1, Kes., Duy. ve PR-AUC bu sınıf için hesaplanmıştır, ve YPO zararsız (negatif) sınıf üzerinden tanımlanmıştır (Bölüm~\ref{sec:method}G).
\item[$\bullet$] Her eşik, o modelin kendi nihai konfigürasyonu altında doğrulama bölümü üzerinde seçilen F1-optimal değerdir (Bölüm~\ref{sec:results}E): LightGBM'in eşiği kendi arama-bulunmuş konfigürasyonundan gelir (yukarıdaki karara göre benimsenmiş), diğer üç ağaç topluluğunun eşikleri doğrudan kendi arama-bulunmuş konfigürasyonundan gelir (Tablo~\ref{tab:hpsearch}), MLP ve lojistik regresyon ise elle-seçilmiş konfigürasyonları altında seçilen eşikleri korur (Bölüm~\ref{sec:results}D). Hiçbiri test bölümü üzerinde yeniden seçilmemiş veya ayarlanmamıştır; hiçbiri, ön işleme kararlarını karşılaştırmak için yalnızca kullanılan geçici konfigürasyon için Bölüm~\ref{sec:results}C'de raporlanan tek gösterge eşikle (0.4638) doğrudan karşılaştırılabilir değildir.
\item[$\bullet$] Gecikme, 1.000 test satırı başına ölçülmüştür. Eğitim ve Gec.\ değerleri, bu makalenin sonundaki Tekrarlanabilirlik ve Araştırma Dosyaları bölümünde açıklanan donanım ve sabitlenmiş yazılım-sürümü ortamına özgüdür; donanımdan bağımsız kıyaslamalar olarak amaçlanmamıştır.
\item[$\bullet$] Lojistik regresyon ve MLP, arama adayları değil sabit-konfigürasyonlu kontrollerdir (Bölüm~\ref{sec:method}F): ikisi de tek bir elle-seçilmiş konfigürasyon altında zaten her ağaç topluluğunun belirleyici bir farkla gerisinde kalır, bu da ikisi için de özel bir aramayı sıralama için bilgilendirici olmaktan çıkarır; ikisi de burada aynı elle-seçilmiş konfigürasyon altında değerlendirilmiştir.
\item[$\bullet$] Bu tablodaki her değer --- F1, kesinlik, duyarlılık, PR-AUC, ROC-AUC ve YPO benzer biçimde --- \%95 GA için kullanılan aynı 1.000 eşleştirilmiş bootstrap yeniden örnekleminin ortalamasıdır, tam, yeniden örneklenmemiş test bölümü üzerinde tek bir hesaplama değil; ikisi yakındır ama dört ondalık basamakta her zaman özdeş değildir.
\end{tablenotes}
\end{threeparttable}
\end{table*}
""")

p(r"\FloatBarrier")

p(r"\subsubsection{Eğitim-Tohumu Varyansı}")

ive6 = r"""LightGBM'in nihai konfigürasyonu,
yalnızca modelin kendi iç rastgele tohumu değiştirilerek, veri bölmesi
ve hiperparametreler sabit tutularak 20 kez daha yeniden eğitilmiş ve
sabit eşiği (0.4307) altında her seferinde test bölümü üzerinde
değerlendirilmiştir. Test F1'i dar bir aralıkta, 0.9187'den 0.9198'e
kadar değişmiştir (ortalama 0.9190, tam hassasiyette std 0.00028,
yuvarlanmış 0.0003) --- LightGBM'i en yakın
rakibi XGBoost'tan (0.0008) ayıran marjdan çok daha dar bir dağılım:
marj, eğitim-tohumu standart sapmasının 2.81 katıdır (yuvarlanmamış
değerlerden hesaplanmıştır; yukarıdaki iki yuvarlanmış rakam --- 0.0008
ve 0.0003 --- aynı nedenle tam olarak 2.81'e bölünmez). Bu, yukarıdaki
eşleştirilmiş-bootstrap sonucuna göre (aynı marjı test-örnekleme
belirsizliği altında istatistiksel olarak sıfırdan ayırt edilemez bulan)
farklı ve çelişkili olmayan bir bulgudur: eğitim-tohumu varyansı ve
test-örnekleme varyansı farklı soruları yanıtlar ve bu analizin katkısı,
gözlemlenen marj için belirli bir açıklamayı --- LightGBM'in kendi
eğitim-çalıştırmadan-çalıştırmaya rastgeleliğinin bir yapaylığı olduğunu
--- bunun bu belirli test bölümünün gerçek, genellenebilir bir
model-ailesi avantağını mı yoksa elverişli bir çekilişi mi yansıttığı
ayrı sorusunu çözmeden elemektir. İkisi de aynı anda doğrudur: marj,
LightGBM'in kendi eğitim çalıştırmaları genelinde eğitim gürültüsü
olmayacak kadar tutarlıdır ve yine de, bu test bölümünün büyüklüğüne
göre, özellikle XGBoost'a karşı eşleştirilmiş-bootstrap anlamlılık
çubuğunu geçmeyecek kadar küçüktür."""

p(cp(ive6))
p()

fig_narrow("fig:f13", "fig13_seed_variance.pdf",
    cp("LightGBM'in nihai konfigürasyonunun 20 eğitim-tohumu yeniden çalıştırması genelinde test F1'i, kendi tohum-ortalamasına ve ikinci-sıradaki modelin (XGBoost) tohum=42 test F1'ine karşı."))

p(r"\FloatBarrier")

fig_wide("fig:f6", "fig06_model_comparison_bootstrap.pdf",
    cp("(a) Test F1 ve PR-AUC, altı model, \\%95 bootstrap güven aralıklarıyla (1.000 eşleştirilmiş yeniden örneklem, $n=197{,}453$ test satırı); (b) yalnızca F1, dört ağaç-topluluğu modeli, dar eksen."))

p(r"""\begin{table}[htbp]
\centering
\begin{threeparttable}
\caption{Eşleştirilmiş Bootstrap F1 Farkları, LightGBM (Nihai Konfig.) vs.\ Her Rakip, Test Bölümü}
\label{tab:pairdiff}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}>{\raggedright\arraybackslash}p{2.0cm}>{\raggedright\arraybackslash}p{2.3cm}>{\raggedright\arraybackslash}p{0.85cm}>{\raggedright\arraybackslash}p{1.65cm}@{}}
\toprule
Rakip & Konfig. & Fark & \%95 GA \\
\midrule
XGBoost & kendi arama-bulunmuş (Tablo~\ref{tab:hpsearch}) & +0.0008 & [$-$0.0001, +0.0016] \\
CatBoost & kendi arama-bulunmuş (Tablo~\ref{tab:hpsearch}) & +0.0025 & [+0.0015, +0.0035] \\
Random Forest & kendi arama-bulunmuş (Tablo~\ref{tab:hpsearch}) & +0.0092 & [+0.0079, +0.0103] \\
MLP & elle-seçilmiş kontrol & +0.0179 & [+0.0165, +0.0193] \\
Lojistik Reg. & elle-seçilmiş kontrol & +0.3870 & [+0.3826, +0.3917] \\
\bottomrule
\end{tabular}
\begin{tablenotes}
\footnotesize
\item[$\bullet$] Bölüm~\ref{sec:method}G'de açıklanan 1.000 bootstrap yeniden
örneklemi genelindeki eşleştirilmiş farkın ortalaması, iki modelin
Tablo~\ref{tab:finaltest}'teki tek nokta-tahmini F1 skorları arasındaki
fark değil; iki nicelik yakındır ama kuruluş gereği sayısal olarak
özdeş değildir. Bu beş ikili fark genelinde çoklu-karşılaştırma
düzeltmesi (örn., Bonferroni) uygulanmamıştır: beş karşılaştırmanın tümü, birçok
aday eşleştirme arasında arama yapmanın ürünü olmaktan çok, tek,
sıralama tarafından belirlenen bir referans modele (LightGBM) karşı
önceden belirlenmiştir ve bir testler ailesine dahil olması değil,
her karşılaştırmanın kendi bootstrap güven aralığı boyunca raporlanan
ve yorumlanan şeydir.
\end{tablenotes}
\end{threeparttable}
\end{table}
""")

p(r"\FloatBarrier")

p(r"\subsubsection{Arama-Tohumu Sağlamlığı}")

ive7 = r"""Tam eşit-bütçeli, 40-denemeli, 3-katlamalı
arama, dört ağaç-topluluğu ailesinin tümü için, aynı eğitim bölümü ve
önceden hesaplanmış katlama ataması üzerinde, ikinci bir bağımsız TPE
örnekleyici tohumuyla (tohum=43) bağımsız olarak yeniden çalıştırılmıştır
(Bölüm~\ref{sec:method}F). En-iyi-bulunan çapraz-doğrulama F1'i, her
model için iki tohum genelinde en fazla 0.0005 kaymaktadır
(Tablo~\ref{tab:seedrobust}) ve --- kritik olarak --- dört ailenin
sıralaması her iki tohum altında da özdeştir (LightGBM $>$ XGBoost $>$
CatBoost $>$ Random Forest)."""

p(cp(ive7))
p()

p(r"""\begin{table}[htbp]
\centering
\caption{Arama-Tohumu Sağlamlığı: Tohum=42 vs.\ Tohum=43}
\label{tab:seedrobust}
\scriptsize
\setlength{\tabcolsep}{2pt}
\begin{tabular}{@{}lcccccc@{}}
\toprule
Model & \makecell{ÇD F1\\(42)} & \makecell{ÇD F1\\(43)} & $\Delta$ & \makecell{Doğr.\ F1\\(42)} & \makecell{Doğr.\ F1\\(43)} & $\Delta$ \\
\midrule
LightGBM & 0.9164 & 0.9162 & $-$0.0002 & 0.9180 & 0.9179 & $-$0.0001 \\
XGBoost & 0.9160 & 0.9155 & $-$0.0005 & 0.9177 & 0.9178 & +0.0001 \\
CatBoost & 0.9137 & 0.9138 & +0.0001 & 0.9152 & 0.9148 & $-$0.0004 \\
Random Forest & 0.9058 & 0.9063 & +0.0005 & 0.9071 & 0.9074 & +0.0003 \\
\bottomrule
\end{tabular}
\end{table}
""")

p(r"\FloatBarrier")

fig_narrow("fig:f14", "fig14_hpo_robustness.pdf",
    cp("En iyi çapraz-doğrulama F1'i (eşit-bütçeli arama), dört ağaç-topluluğu ailesinin tümü, tohum=42 vs.\\ tohum=43."))

p(r"\FloatBarrier")

ive8 = r"""Bu, bu çalışmanın eşit-bütçeli-arama sonuçlarının belirli bir
örnekleyici tohumunun bir yapaylığı olmadığına (Şekil~\ref{fig:f14}),
Bölüm~\ref{sec:related}F'nin İlgili Çalışmalar tartışmasının en yakın on
çalışmanın hepsinde eksik olduğunu belirttiği kontrole, bir varsayımdan
çok doğrudan, ölçülmüş kanıt sağlar. Random Forest'ın kendi
en-iyi-bulunan ÇD F1'i, XGBoost'unkiyle ($-$0.0005) eşit büyüklükte,
dört ailenin en büyük mutlak kaymasını göstermektedir (+0.0005), tek bir
arama içindeki zaten belgelenmiş daha
geniş ilk-10-deneme aralığıyla (Bölüm~\ref{sec:results}D, \ref{sec:discussion}A)
tutarlı biçimde --- ama büyüklük olarak çok daha küçük; bu ailenin en
büyük tohumlar-arası kayması bile, her iki tohum altında da onu üç
artırma ailesinden ayıran farktan bir büyüklük mertebesi daha küçük
kalmaktadır."""

p(cp(ive8))
p()

p(r"\FloatBarrier")

fig_wide("fig:f7", "fig07_confusion_matrices.pdf",
    cp("Test-bölümü karışıklık matrisleri, en yüksek F1'li üç model; her hücre ham satır sayısını ve, parantez içinde, satır-normalize edilmiş yüzdeyi (o satırın gerçek sınıfının payı) gösterir. Bu sayılar, tam, yeniden örneklenmemiş test bölümü üzerinde tek bir geçiştir, oysa Tablo~\\ref{tab:finaltest}'in kesinlik/duyarlılık/YPO değerleri, \\%95 GA için kullanılan 1.000 eşleştirilmiş bootstrap yeniden örnekleminin ortalamalarıdır; ikisi arasında 4. ondalık basamakta küçük farklar (örn., bu şekildeki sayılardan türetilen bir duyarlılık ya da YPO değeri ile Tablo~\\ref{tab:finaltest}'teki karşılığı arasında) bu nedenle beklenir."))

fig_wide("fig:f8", "fig08_pr_roc_curves.pdf",
    cp("(a) Kesinlik-duyarlılık ve (b) ROC eğrileri, altı model, test bölümü."))

p(r"\FloatBarrier")

p(r"\subsection{Hiperparametre Konfigürasyonuna Duyarlılık}")

ivf1 = r"""\textit{Bu alt bölümdeki her skor, Bölüm~\ref{sec:method}H ile tutarlı
biçimde doğrulama bölümü üzerinde ölçülmüştür; test bölümü bu makalede
hiçbir yerde açıklanabilirlik veya hata-örüntüsü analizi için
kullanılmamıştır.} Bölüm~\ref{sec:results}E'deki elle-seçilmiş ile
arama-bulunmuş LightGBM konfigürasyonları arasındaki karar, planlanmamış
bir duyarlılık kontrolü üretmiştir: aynı model ailesi, iki maddi olarak
farklı, bağımsız türetilmiş hiperparametre kümesi, her ikisi altında da
yeniden çalıştırılan her sonraki açıklanabilirlik ve hata analiziyle.
SHAP'ın ilk-5 öznitelik sıralaması iki konfigürasyon genelinde büyük
ölçüde kararlıdır: ilk dört öznitelik (\texttt{Max}, \texttt{Min},
\texttt{IAT}, \texttt{Time\_To\_Live}) her ikisi altında da özdeştir,
yalnızca beşincisi farklıdır (elle-seçilmiş konfigürasyon altında
\texttt{AVG}, arama-bulunmuş konfigürasyon altında \texttt{HTTPS}); tam
39-özniteliklik sıralama genelinde, Kendall $\tau$ = 0.7652 ve ilk-10
Jaccard = 0.6667. LIME'ın sıralaması, iki konfigürasyon genelinde
SHAP'ınkinden daha kararlıdır (Kendall $\tau$ = 0.8516) --- bu, aşağıda
raporlanan LIME'ın çok daha düşük 20-tohumlu kararlılığıyla çelişmez,
çünkü iki istatistik farklı şeyleri ölçer: bu $\tau$, yaklaşık iki
düzine seyrek, neredeyse-sabit protokol-bayrağı özniteliğinin
konfigürasyondan \textit{ve} tohumdan bağımsız olarak esasen aynı düşük
sıralarda kalıp korelasyona hakim olduğu tam 39-özniteliklik sıralama
üzerinden hesaplanırken, tohum-kararlılığı rakamı yalnızca örnek başına
oynak ilk-5 kümesini yalıtır; LIME'ın bilinen yerel-pertürbasyon
duyarlılığının en çok etki edebileceği yer burasıdır. LIME'ın kendi
20-tohumlu kararlılık ölçümü, nihai konfigürasyon altında 0.3743 $\pm$
0.0817, elle-seçilmiş olan altında 0.3658 $\pm$ 0.0428 verir --- ortalamada
yakın, ancak nihai konfigürasyonun kendi kararlılığı belirgin biçimde
daha geniş bir yayılıma sahiptir (standart sapma neredeyse iki katı).
Hata-analizi etki büyüklükleri (Cliff's delta, yanlış/gerçek-pozitif/negatif
grup çifti başına, her iki konfigürasyonun ilk-5 listesinde ortak olan
dört SHAP özniteliği için --- \texttt{Max}, \texttt{Min}, \texttt{IAT}, \texttt{Time\_To\_Live};
beşinci ilk-5 konumu burada karşılaştırılmaz çünkü her konfigürasyonda
farklı bir öznitelikle doludur, elle-seçilmişte \texttt{AVG}, arama-bulunmuşta
\texttt{HTTPS}; Bölüm~\ref{sec:results}G), iki
konfigürasyon genelinde en fazla 0.1098 kaymaktadır (\texttt{IAT},
yanlış-pozitif-vs-gerçek-negatif grup çifti); bu kayma, on altı grup-çifti
karşılaştırmasından (4 öznitelik $\times$ 4 grup çifti)
üçünde nitel yorumu (ihmal edilebilir\slash küçük\slash orta\slash büyük) değiştirecek
kadar büyüktür --- \texttt{IAT}'nin ve \texttt{Time\_To\_Live}'ın
yanlış-pozitif-vs-gerçek-negatif çiftleri ortadan küçüğe kayar ve
\texttt{IAT}'nin yanlış-pozitif-vs-gerçek-pozitif çifti ihmal
edilebilirden küçüğe kayar --- bu nedenle hata örüntüsü burada tam olarak
konfigürasyondan-bağımsız olarak raporlanmaz. Birlikte, bu sonuçlar, bu çalışmanın
temel açıklanabilirlik bulgularının (Bölüm~\ref{sec:results}G) tek,
keyfi olarak seçilmiş bir hiperparametre konfigürasyonundan çok model
ailesinin ve verinin bir özelliği olarak ele alınmasını desteklerken,
hata-örüntüsü \textit{etki-büyüklüğü büyüklüklerinin} --- genel yönlerinin
veya öznitelik sıralamasının değil --- belirli konfigürasyona bir miktar
duyarlılık gösterdiğini belirtir."""

p(cp(ivf1))
p()

p(r"\subsection{Kazanan Modelin Açıklanabilirlik Analizi}")

ivg1 = r"""\textit{Bu alt bölümdeki her skor, Bölüm~\ref{sec:method}H'de açıklanan
aynı, tek, katmanlı $n=1{,}000$ doğrulama örneği örneklemi üzerinde ölçülmüştür; test
bölümü bu makalede hiçbir yerde açıklanabilirlik analizi için
kullanılmamıştır. Aşağıda raporlanan her Kendall $\tau$, her yöntemin
ürettiği tam 39-özniteliklik sıralama üzerinde hesaplanır, kısaltılmış
bir ilk-$k$ liste üzerinde değil; yanında alıntılanan ``ilk-10''
rakamları ayrı, ek bir örtüşme istatistiğidir (ilk-$k$ alt kümesi
üzerinde Jaccard), $\tau$'nun kendisinin hesaplandığı küme değil.} Nihai
(arama-bulunmuş) konfigürasyon altında SHAP'ın en önemli öznitelikleri
\texttt{Max}, \texttt{Min}, \texttt{IAT}, \texttt{Time\_To\_Live} ve
\texttt{HTTPS}'tir (Şekil~\ref{fig:f9}), modelin kendi kazanç-tabanlı
sıralamasıyla orta-ila-güçlü düzeyde örtüşerek (Kendall $\tau$ = 0.7247;
Şekil~\ref{fig:f10} bu özniteliklerin ilk ikisi için bağımlılık
grafiklerini gösterir). SHAP ve LIME keskin biçimde uyuşmaz: sıralamaları arasındaki
Kendall $\tau$ değeri $-$0.0094'tür ($p$ = 0.9325) ve her iki ilk-10
listesi genelindeki yirmi öznitelik yuvasından yalnızca ikisi paylaşılır
--- \texttt{Min} ve \texttt{Max} (Jaccard = 0.11; Şekil~\ref{fig:f11a}).
Tablo~\ref{tab:top15}, her iki yöntemin tam ilk-15 sıralamasını yan yana
listeler. İlk-15 Jaccard örtüşmesi 0.11'dir (27 birleşik öznitelik
yuvasından 3'ü paylaşılır: \texttt{Max}, \texttt{Min}, \texttt{SSH}), ilk-10
istatistiğiyle aynı nitel sonuç -- iki açıklayıcı arasında zayıf
sıra-uyuşması; ilk-10 rakamıyla özdeş yuvarlanmış değer, sıralamanın
genel bir özelliği değil, ilgili sayımların bir rastlantısıdır.
LIME'ın kendi en üst sıralı özniteliği \texttt{SSH}, SHAP'ın
sıralamasında her iki konfigürasyonda da belirgin biçimde daha
aşağıdadır (elle-seçilmiş konfigürasyonda 9., arama-bulunmuş
konfigürasyonda 11.) --- LIME'ın küçük bir yerel komşulukta bozulan
seyrek, neredeyse-sabit özniteliklere karşı bilinen duyarlılığıyla
tutarlı (\texttt{SSH}, satırların küçük bir azınlığında sıfırdan
farklıdır). SHAP ile paylaşılan üç öznitelik dışında, LIME'ın kalan
ilk-15 yuvaları (sıra 4--15; Tablo~\ref{tab:top15}) tamamen seyrek,
neredeyse-ikili protokol ve TCP-bayrağı gösterge özniteliklerinden
oluşur (\texttt{ece\_flag\_number}, \texttt{cwr\_flag\_number},
\texttt{DHCP}, \texttt{rst\_count}, \texttt{IGMP},
\texttt{rst\_flag\_number}, \texttt{ICMP}, \texttt{fin\_count},
\texttt{fin\_flag\_number}, \texttt{syn\_flag\_number},
\texttt{syn\_count}, \texttt{IRC}), yukarıda \texttt{SSH} için tartışılan
seyrek, neredeyse-sabit değişkenlere karşı LIME'ın bilinen
duyarlılığıyla tutarlı. LIME'ın kendi 20-tohumlu kararlılık
ölçümü 0.3743 $\pm$ 0.0817 verir (Şekil~\ref{fig:f11b}), kararlı bir
açıklayıcının göstereceği neredeyse-tam kendiliğinden-uyuşmanın çok
altında."""

ivg2 = r"""\textbf{Çapraz-model SHAP karşılaştırması.} SHAP, ikinci-sıradaki
model olan XGBoost için de, özdeş doğrulama örneklemi ve öznitelik-sıralama
yöntemi üzerinde ayrıca hesaplanmıştır (Bölüm~\ref{sec:method}H). LightGBM'in
ve XGBoost'un SHAP sıralamaları arasındaki uyuşma güçlüdür: Kendall $\tau$
= 0.8920 ($p < 0.0001$), ilk-10 Jaccard = 0.6667 (Şekil~\ref{fig:f12}) ---
her iki modelin kendi sıralamasında LIME ile uyuşmasından belirgin
biçimde daha yüksek. Bu, Bölüm~\ref{sec:results}F'de LightGBM'in kendi
elle-seçilmiş-vs-arama-bulunmuş karşılaştırması için raporlanan
çapraz-konfigürasyon ilk-10 Jaccard'ıyla sayısal olarak aynı yuvarlanmış
değerdir; iki adet 10-öznitelikli ilk-10 kümesiyle, 12-özniteliklik bir
birleşim üzerinden 8 paylaşılan öznitelik, 0.6667'ye yuvarlanan tek tam
sayı sayımıdır, bu nedenle bu özdeş rakam her karşılaştırmadaki belirli
sayımların bir rastlantısıdır, iki karşılaştırmanın --- biri aynı model
ailesinin iki konfigürasyonu genelinde, diğeri bağımsız olarak
eğitilmiş, mimari olarak farklı iki model genelinde --- daha derin bir
ilişki paylaştığının kanıtı değildir. Bu, bu çalışmanın açıklanabilirlik bulguları için
iki farklı açıklamayı ayırt eder: bağımsız olarak eğitilmiş, mimari
olarak farklı iki ağaç topluluğu (farklı büyüme stratejisi, farklı
düzenlileştirme, farklı nihai hiperparametreler) yüksek derecede benzer
bir öznitelik-önem sıralamasında birleştiğinden, bu makale boyunca
raporlanan SHAP-türetilmiş bulgular, tek bir uydurulmuş LightGBM modelinin
bir tuhaflığından çok \textit{verinin} (ARP spoofing trafiğini zararsız
trafikten gerçekte hangi özniteliklerin ayırdığı) bir özelliğine daha
iyi atfedilir."""

ivg3 = r"""Dört gerçek/yanlış-pozitif/negatif grup genelinde ilk-5 SHAP özniteliği
için hesaplanan Cliff's delta ve Wasserstein-1 uzaklığı, yalnızca grup
medyanlarının karşılaştırılmasının kaçıracağı örüntüleri ortaya
çıkarmaktadır. \texttt{Min}'in medyanı dört grubun tümünde sayısal
olarak özdeştir (66.0), bu hiçbir ayırt edici sinyal olmadığını
düşündürür; buna karşın yanlış-pozitif ve gerçek-negatif gruplar
arasındaki Cliff's delta yine de 0.1687'dir (küçük etki), çünkü fark
dağılımın merkezinde değil kuyruklarında yaşamaktadır. \texttt{IAT}, bu
analizdeki en güçlü tek etkiyi gösterir: kaçırılan saldırılar (yanlış
negatifler) ile doğru tespit edilen saldırılar (gerçek pozitifler)
arasında 0.5731'lik (büyük) bir Cliff's delta --- yanlış negatifler bu
öznitelikte ``tipik'' tespit edilen saldırıya benzemez.
\texttt{Time\_To\_Live} bir sınır-akış örüntüsü gösterir: yanlış negatifler TTL'de gerçek
negatiflere (delta = 0.0027, ihmal edilebilir), gerçek pozitiflere
benzediklerinden (delta = 0.2136, küçük) çok daha fazla benzer ve yanlış
pozitifler gerçek pozitiflere (delta = $-$0.0823, ihmal edilebilir),
gerçek negatiflere benzediklerinden (delta = $-$0.3299, küçük) çok daha
fazla benzer --- yanlış sınıflandırılmış akışlar bu öznitelikte
\textit{karşıt} sınıfa benzer, bir
``sınır-akış'' imzası."""

ivg4 = r"""\texttt{Time\_To\_Live}'ın buradaki konumu --- SHAP önemine göre
dördüncü ve bu alt bölümün en açık sınır-akış imzasının arkasındaki
öznitelik --- Bölüm~\ref{sec:results}B'deki ablasyon sonucunu geriye
dönük olarak açıklar. Mühendislik özniteliği \texttt{ttl\_deviation}
(TTL'nin akış-başına beklenen değerinden bir sapması), tek-değişkenli
taramayı geçmiş ama 39-özniteliklik taban kümeye eklendiğinde ölçülebilir
bir kazanç üretmemiştir. Bir ağaç topluluğu, verinin desteklediği
eşiklerde, \texttt{Time\_To\_Live}'ın kendisi üzerinde doğrudan ve
tekrar tekrar bölünür; aynı sinyalden elle-mühendislik yapılmış bir
sapma, modelin zaten kendi başına kuramayacağı bir bölünme sınırı
sunmaz. İki sonuç, iki ilgisiz bulgudan çok tek bir açıklamayla
tutarlıdır: TTL bu modelde zaten güçlü sinyal taşımaktadır ve bu sinyali
farklı bir işlevsel biçimde yeniden ifade etmek, bir ağaç topluluğunun
zaten çıkarmadığı bilgi eklemez."""

p(cp(ivg1))
p()

lime_top10_tr = ["SSH", "Min", "Max", r"ece\_flag\_number", r"cwr\_flag\_number",
                 "DHCP", r"rst\_count", "IGMP", r"rst\_flag\_number", "ICMP"]
lime_11_15_tr = [r"fin\_count", r"fin\_flag\_number", r"syn\_flag\_number",
                 r"syn\_count", "IRC"]
shap_top15_tr = ["Max", "Min", "IAT", r"Time\_To\_Live", "HTTPS", "HTTP",
                 "Tot sum", "AVG", r"psh\_flag\_number", "Std", "SSH",
                 r"Header\_Length", "Rate", "ARP", "Tot size"]
lime_top15_tr = lime_top10_tr + lime_11_15_tr
shared_tr = {"Max", "Min", "SSH"}

p(r"""\begin{table}[htbp]
\centering
\caption{SHAP ve LIME İlk-15 Öznitelik Sıralamaları, Kazanan Model (LightGBM, Nihai Konfigürasyon), Doğrulama Örneklemi}
\label{tab:top15}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}clll@{}}
\toprule
Sıra & SHAP & LIME & Ortak \\
\midrule""")
for i in range(15):
    shap_feat = shap_top15_tr[i]
    lime_feat = lime_top15_tr[i]
    mark = r"$\bullet$" if (shap_feat.replace("\\_","_") in shared_tr or lime_feat.replace("\\_","_") in shared_tr) else ""
    p(f"{i+1} & \\texttt{{{shap_feat}}} & \\texttt{{{lime_feat}}} & {mark} \\\\")
p(r"""\bottomrule
\end{tabular}
\vspace{2pt}

{\footnotesize Bir $\bullet$, SHAP ve/veya LIME hücresinin her iki
ilk-15 listesinde de görünen 3 öznitelikten (\texttt{Max}, \texttt{Min},
\texttt{SSH}; 27 birleşik yuvadan 3'ü, Jaccard = 0.11) biri olduğu bir
satırı işaretler; her ortak öznitelik her sütunda farklı bir sırada
göründüğünden, tek bir ortak öznitelik iki farklı satırda $\bullet$
üretebilir (bir kez SHAP sütununda göründüğü satırda, bir kez LIME
sütununda göründüğü satırda), bu yüzden işaretli satır sayısı ortak
öznitelik sayısını aşar. Sıralar her sütun içinde bağımsız olarak
sıralanmıştır. SHAP
sıraları TreeSHAP ortalama $|\phi|$'dir; LIME sıraları aynı katmanlı
doğrulama örneklemi üzerinde ortalama örnek-başına vekil katsayı
büyüklüğüdür (Bölüm~\ref{sec:method}H).}
\end{table}
""")

p(r"\FloatBarrier")

fig_wide("fig:f9", "fig09_shap_summary.pdf",
    cp("SHAP özet grafiği, kazanan model (LightGBM, nihai konfigürasyon), en önemli 15 öznitelik, doğrulama bölümü."))

fig_wide("fig:f10", "fig10_shap_dependence.pdf",
    cp("SHAP bağımlılık grafikleri, en önemli iki öznitelik."))

p(r"\begin{figure*}[!tbp]")
p(r"\centering")
p(r"\includegraphics[width=0.92\textwidth]{fig11a_bump_chart.pdf}")
p(r"\caption{" + cp("SHAP-vs-LIME sıralama karşılaştırması (bump chart), LightGBM --- her iki yöntemin sıralamasının ilk-10 birleşimi; ilgili ilk-15 sıralamalar Tablo~\\ref{tab:top15}'te listelenmiştir.") + "}")
p(r"\label{fig:f11a}")
p(r"\end{figure*}")
p()

p(r"\begin{figure}[htbp]")
p(r"\centering")
p(r"\includegraphics[width=0.85\columnwidth]{fig11b_stability.pdf}")
p(r"\caption{" + cp("LIME'ın kendi ilk-5 öznitelik kümesinin 20 bağımsız tohum genelinde, örnek başına, kararlılığı; $n=1{,}000$ doğrulama örnekleminden (Bölüm~\\ref{sec:method}H) alınan, sabit 30 örnekten oluşan bir alt küme için. Dikey çizgi ortalamayı işaretler (0.3743).") + "}")
p(r"\label{fig:f11b}")
p(r"\end{figure}")
p()

p(r"\FloatBarrier")

p(cp(ivg2))
p()

fig_narrow("fig:f12", "fig12_cross_model_shap.pdf",
    cp("Çapraz-model SHAP sıralama karşılaştırması (bump chart), LightGBM vs.\\ ikinci-sıradaki model, XGBoost --- her iki modelin sıralamasının ilk-10 birleşimi."))

p(r"\FloatBarrier")

for para in (ivg3, ivg4):
    p(cp(para))
    p()

p(r"\FloatBarrier")

# ------------------------------------------------------------- BÖLÜM V
p(r"\section{Tartışma}\label{sec:discussion}")
p(r"\subsection{Kazanan Model Neden Kazanıyor}")

va1 = r"""LightGBM'in en yakın rakibi XGBoost'a karşı marjı, mutlak terimlerde
küçüktür (+0.0008 F1) ve eşleştirilmiş-bootstrap test-örnekleme
prosedürü altında sıfırdan istatistiksel olarak ayırt edilemez (\%95 GA
[$-$0.0001, +0.0016]; Bölüm~\ref{sec:results}E) --- yine de
eğitim-tohumu-varyansı kontrolü (Bölüm~\ref{sec:results}E), aynı marjın
LightGBM'in kendi eğitim-çalıştırmadan-çalıştırmaya standart sapmasının
(tam hassasiyette 0.00028, yuvarlanmış 0.0003) 2.81 katı olduğunu
gösterir; bu, belirli bir alternatif
açıklamayı (marjın LightGBM'in eğitim rastgeleliğinin bir yapaylığı
olduğunu) eler, ama bunun bu belirli test bölümünün ötesine genellediğini
kurmaz. Bu çalışmada model
seçimi ek olarak açık bir ikincil-ölçüt avantajına dayandırılamaz:
XGBoost, kendi ilgili nihai konfigürasyonları altında (Bölüm~\ref{sec:results}E),
LightGBM'den daha hızlı eğitilir (ihmal edilebilir bir fark, \%1'in
altında) ve daha küçük bir model üretir (yaklaşık \%11 daha küçük,
ancak ikisi de aynı dağıtım-boyutu sınıfında kalır). LightGBM, bu çalışmanın birincil, önceden
belirlenmiş seçim ölçütüyle tutarlı biçimde, yalnızca F1 nokta-tahmini
gerekçesiyle kazanan model olarak raporlanır."""

va2 = r"""Daha sağlam ve daha ilginç bulgu, hangi belirli artırma uygulamasının
kazandığı değil, ağaç-topluluğu \textit{mimari ailesinin} neden hiç
kazandığıdır. Bu çalışma boyunca kasıtlı olarak zayıf, doğrusal-sınır bir
kontrol olarak dahil edilen lojistik regresyon (Bölüm~\ref{sec:method}F),
yalnızca 0.5320'lik bir test F1'ine ulaşır, kazanan modelin 0.9190'ının
\%58'inden azı; dört ağaç topluluğunun her biri birbirinin 0.0092 F1
içinde kümelenir (0.9098--0.9190), herhangi birini lojistik regresyondan
ayıran $\geq$0.37'lik farktan bir büyüklük mertebesinden de daha dar, ve MLP'nin
0.9011'inin de rahatça önünde --- ağaç-yapılı olmayan ikinci, doğrusal
olmayan bir mimari, her ağaç topluluğunun en az 0.0087 F1 gerisinde
kalan. Bu örüntü --- ``herhangi bir ağaç topluluğu'' ile kasıtlı olarak
zayıf doğrusal kontrol arasındaki neredeyse-tam ayrışma, ağaç-yapılı
olmayan doğrusal-olmayan bir modele daha küçük ama yine de belirleyici
bir fark ve ağaç toplulukları arasındaki nispeten küçük farklar --- bu
çalışmadaki, kazanan mimarinin avantajının doğrusal-olmayan,
eşik-tabanlı karar sınırlarını özellikle eksen-hizalı bölünmelerle
modelleme kapasitesinden (TTL ve gelişler-arası-süre gibi, saldırı
etiketiyle ilişkisi tek bir doğrusal ayırıcıyla iyi
yaklaşıklanamayan ağ-trafiği özniteliklerine doğal bir uyum)
kaynaklandığına dair en açık kanıttır, genel olarak doğrusal-olmama
veya herhangi bir artırma algoritmasının belirli uygulama seçimlerinden
değil."""

va3 = r"""Eşit-bütçeli aramanın kendisinden planlanmamış bir bulgu, bu çalışmanın
kendi İlgili Çalışmalar tartışmasında (Bölüm~\ref{sec:related}F) öne
sürülen ama doğrudan gözlemlenmemiş bir riski göstermektedir: Cawley ve
Talbot'un, bir model-seçim ölçütündeki yüksek \textit{varyansın} tek
başına seçimde aşırı uyuma yol açmaya yeterli olduğu sonucu~\cite{ref20}.
Random Forest'ın eşit-bütçeli arama altındaki ilk-10-deneme aralığı
(0.0193; Tablo~\ref{tab:hpsearch}), üç artırma ailesinin aralıklarından
(0.0005--0.0015) bir büyüklük mertebesi daha geniştir --- Random
Forest'ın çapraz-doğrulama F1'inin, rakipleriyle aynı sabit 40-denemelik
bütçe içinde gerçek genelleme başarımının önemli ölçüde daha gürültülü
bir sinyali olduğunun kanıtı. Adillik-denetimli eşit bir \textit{bütçe},
bir seçim-yanlılığı kaynağını (arama çabası) kontrol eder, ama bunu tek
başına kontrol etmez: daha yüksek varyanslı bir ölçütün en-iyi-gözlemlenen
değerinin, gerçekten üstün bir konfigürasyondan çok elverişli gürültü
tarafından yukarı sürüklenmesi, aramanın kendisinin adil yürütülüp
yürütülmediğinden bağımsız olarak, daha olasıdır. Bu, Random Forest'ın
eşit-bütçeli arama altında ve nihai test bölümünde ağaç toplulukları
arasındaki son-sıradaki konumu için makul bir katkıda bulunan
açıklama olarak sunulmaktadır (Bölüm~\ref{sec:results}D--E); tek
elle-seçilmiş konfigürasyon altında ve beş-katlamalı çapraz doğrulama
altında Random Forest, CatBoost'u geride bırakmaktadır
(Bölüm~\ref{sec:results}D), dolayısıyla bu, Random Forest'ın her
protokolde bu göreve doğası gereği daha az uygun olduğu iddiası değildir
--- yalnızca dört ağaç topluluğu arasında arama bütçesine en duyarlı olanı
olduğu anlamına gelir; daha geniş veya farklı yapılandırılmış bir arama
bütçesi bu farkı daraltabilir."""

va4 = r"""Son olarak, bu çalışmanın açıklanabilirlik sonuçları, kazanan modelin
karar mekanizmasının, tek bir keyfi olarak uydurulmuş modelin değil,
model ailesinin ve altta yatan verinin bir özelliği olarak ele
alınmasını desteklemektedir. SHAP'ın ilk-5 öznitelik sıralaması,
LightGBM'in elle-seçilmiş ve arama-bulunmuş konfigürasyonları genelinde
maddi olarak kararlıdır (Kendall $\tau$ = 0.7652, ilk-10 Jaccard = 0.6667;
Bölüm~\ref{sec:results}F) ve SHAP sıralamaları LightGBM ile en yakın rakibi XGBoost arasında
güçlü biçimde uyuşmaktadır (Kendall $\tau$ = 0.8920, ilk-10 Jaccard =
0.6667; Bölüm~\ref{sec:results}G), bağımsız olarak eğitilmiş, mimari
olarak farklı iki ağaç topluluğu. SHAP ve LIME birbiriyle keskin biçimde
uyuşmaz (Kendall $\tau$ = $-$0.0094; Bölüm~\ref{sec:results}G), ama bu
uyuşmazlığın artık \textit{açıklama yönteminin} bir özelliği olduğu
gösterilmiştir, kararsız veya keyfi olarak seçilmiş bir modelin değil:
aynı modele uygulanan iki farklı açıklayıcı uyuşmaz, iki farklı modele
uygulanan aynı açıklayıcı ise uyuşur. Bu ayrım bu
çalışmanın raporlanan öznitelik-önem bulgularının ARP-spoofing trafiğinin
kendisindeki gerçek yapıyı yansıttığına dair en güçlü kanıtıdır."""

for para in (va1, va2, va3, va4):
    p(cp(para))
    p()

p(r"\subsection{Literatürle Karşılaştırma ve Konumlandırma}")

vb1 = r"""Bölüm~\ref{sec:related}'de incelenen birkaç çalışma, CICIoT2023-türevli
görevlerde 90'ların üst sınırında veya \%99'un üzerinde ikili F1
raporlar --- bu çalışmanın 0.9190'ından belirgin biçimde daha yüksek.
Bağlamsız sunulduğunda, bu fark bir zayıflık olarak okunur. Onu
üreten şeye karşı okunduğunda, fark büyük ölçüde bu çalışmanın yaptığı
ve karşılaştırılan literatürün çoğunun yaptığını raporlamadığı
metodolojik seçimlerin bir yan ürünüdür."""

vb2 = r"""Hiçbir tek öznitelik bu görevi tek başına çözmeye yaklaşmaz: eğitim
bölümü üzerinde ikili etikete karşı 39 özniteliğin tümünün
tek-değişkenli bir taraması, her özniteliğin yönden-bağımsız ROC-AUC'sini
tek başına kullanarak, en fazla 0.699 bulur (gelişler-arası-süre,
\texttt{IAT}) --- saldırı zararsız trafikten önemsiz biçimde ayrılabilir
olsaydı baskın bir tek özniteliğin göstereceği neredeyse-1.0 AUC'nin çok
gerisinde. Raporlanan yinelenen-satır
oranı ölçülmüştür, varsayılmamıştır ve \cite{ref10} ile görünürdeki
çelişkisi incelemeyle çözülür: bu çalışmanın kendi ikili alt kümesi için
kullanılan aynı öznitelik-özetleme yöntemiyle 45,0 milyon satırlık
külliyatın saldırı kategorisine göre tam bir yeniden taraması, külliyatın
satırlarının \%89'unu birlikte oluşturan iki taşkın-türü kategoriye \%65.18 ve
\%48.71 yineleme atfeder, burada incelenen saldırı sınıfı için
\%8.98'e karşı --- \cite{ref10}'daki toplu rakam neredeyse tamamen bu
çalışmanın ikili alt kümesinin yapı gereği dışladığı kategorilerden
kaynaklanmaktadır ve hem toplu rakam hem de kategori kırılımı, karşılaştırma
denetlenebilir olsun diye raporlanmıştır (Bölüm~\ref{sec:results}A). Bir
etiket-belirsizliği sinyali --- tekilleştirilmiş popülasyonun \%0.08'i,
özdeş özniteliklere ama karşıt etiketlere sahip
(Bölüm~\ref{sec:results}A) --- ölçülmüş ve
raporlanmıştır; ne kadar iyi seçilmiş olursa olsun hiçbir sınıflandırıcının
bu satırları doğru ayırması beklenemez.
Bu çalışmanın test bölümü model seçimi için bir kez
açılır (Bölüm~\ref{sec:method}A, \ref{sec:results}E): öncü-aday-vs-arama-bulunmuş
kararı tamamen doğrulama bölümü üzerinde verilir ve her modelin nihai
konfigürasyonu, test bölümüne hiç dokunulmadan önce sabitlenir.
Hiperparametre araması, yalnızca maliyet gerekçesinin aramanın kendisinden
dışlayacağı model (Random Forest) dahil, karşılaştırılan her ağaç-topluluğu
ailesi genelinde eşit-bütçelidir ve kendi sonucunun belirli bir tohumun bir yapaylığı olup olmadığını
kontrol etmek için ikinci bir bağımsız örnekleyici tohumuyla bağımsız
olarak tekrarlanır (Bölüm~\ref{sec:method}F, \ref{sec:results}E).
Bölüm~\ref{sec:related}F'nin derlemesi, en yakın on çalışmadan hiçbirinin
karşılaştırılan modeller genelinde eşit-bütçeli bir arama yürütmediğini,
bir tohum manifestosu yayımlamadığını veya arama-tohumu sağlamlığını
sınamadığını bulur; çoğu model başına tek bir sabit konfigürasyon
uydurur."""

vb3 = r"""Bunların hiçbiri karşılaştırılan çalışmaların yanlış olduğu iddiası
olarak sunulmamaktadır --- çoğu durumda yayımlanmış metinleri, bunu bir
yönde ya da diğerinde belirlemeye yetecek metodolojik ayrıntı içermez,
bu Bölüm~\ref{sec:related}'in nicelediği boşluğun kendisidir. Bu çalışmanın
F1'inin neden daha düşük ama daha savunulabilir bir sayı olarak
okunması gerektiğinin gerekçesi olarak sunulmaktadır: daha zor,
büyütülmemiş bir problem üzerinde, tam-yinelenen sızıntının yalnızca
denetlenmek yerine yapı gereği önlendiği, test bölümünün model seçimi
için bir kez açıldığı, aramanın eşit bütçe altında yürütülüp
tohum-sağlamlığı için kontrol edildiği bir protokol altında elde
edilmiştir, kalan indirgenemez belirsizliği doğrudan ölçülüp
raporlanan veri üzerinde."""

for para in (vb1, vb2, vb3):
    p(cp(para))
    p()

p(r"\subsection{Sınırlılıklar}")

vc1 = r"""Bu çalışma, zararsız trafiğe karşı tek bir saldırı ailesiyle
(MITM-ArpSpoofing) sınırlıdır; altı karşılaştırılan model ve kazanan
açıklama, CICIoT2023'ün diğer 32 saldırı türü üzerinde ne eğitilmiş ne
de test edilmiştir ve bu ikili görevin ötesinde genelleme hakkında hiçbir
iddia yapılmaz. Eşit-bütçeli hiperparametre araması, sabit bir 40-denemelik,
3-katlamalı-çapraz-doğrulama bütçesi altında dört ağaç-topluluğu ailesini
kapsar; daha büyük bir bütçe veya farklı bir katlama sayısı hâlâ bulunan
belirli konfigürasyonları kaydırabilir. İki-mühendislik-öznitelikli
ablasyon kontrolü (Bölüm~\ref{sec:results}B) eşleştirilmiş-bootstrap
uygulanmamıştır, bu nedenle +0.0006'lık kazancı, Bölüm~\ref{sec:results}E'deki
model-seçim marjı gibi resmî olarak ölçülmüş, sıfırdan istatistiksel
olarak ayırt edilemez bir katkı olarak değil, ``önceden-ilan edilmiş
bir karar eşiğinin altında kalan, gayriresmî bir kontrol altındaki''
katkı olarak raporlanır. Bölüm~\ref{sec:results}F'nin
duyarlılık analizi, kazanan modelin öznitelik \textit{sıralamasının} ve
açıklanabilirlik bulgularının, elle-seçilmiş ve arama-bulunmuş
konfigürasyonları genelinde büyük ölçüde kararlı olduğunu bulmuştur, ama
hata-örüntüsü etki büyüklükleri tam olarak konfigürasyondan-bağımsız
değildir --- en büyük kayma (0.1098), on altı grup-çifti karşılaştırmasından
(ortak dört ilk-5 SHAP özniteliği $\times$ 4 grup çifti) üçünde nitel
yorumu değiştirecek kadar büyüktü --- bu nedenle bu sağlamlık
iddiası, yalnızca sıralama-düzeyi uyuşmadan varsayılmak yerine kısmi,
tam olmayan olarak raporlanmıştır. Bölüm~\ref{sec:method}F'nin
ikinci-tohumlu yeniden çalıştırması (Bölüm~\ref{sec:results}E, Tablo~\ref{tab:seedrobust}),
aramanın kendi sonucunun örnekleyicinin tohumuna duyarlı olup olmadığını,
yalnızca ilan etmek yerine doğrudan kontrol eder. LIME'ın toplu öznitelik
sıralaması, SHAP'ın aksiyomlarına benzer bir toplama garantisi olmayan,
örnek-başına yerel vekil katsayılarının bir ortalamasıdır
(Bölüm~\ref{sec:method}H); bu çalışmanın kararlılık ölçümü LIME'ın
\textit{kendiliğinden}-uyuşmasını niceler, ama hangi açıklayıcının
modelin ``gerçek'' mekanizmasına daha yakın olduğunu tek başına
belirlemez, bu, yalnızca-atfetme (attribution-only) bir analizin
kapsamı dışında bir sorudur ve çapraz-model SHAP kontrolü
(Bölüm~\ref{sec:method}H, \ref{sec:results}G) iki modelin açıklamaları
arasındaki uyuşmayı kurar, herhangi bir açıklama ile yalnızca-atfetme
tabanlı hiçbir yöntemin kuramayacağı bir temel-gerçek nedensel mekanizma
arasındaki uyuşmayı değil. Bölüm~\ref{sec:related}'in altında yatan
literatür taraması, canlı bir Web of Science Core Collection oturumu
yerine genel web araması ve CrossRef\slash{}yayıncı-sayfası doğrulaması
kullanmıştır (Bölüm~\ref{sec:related}'in doğrulama notu); ikincil
kaynaklardan alınan dergi çeyreklik bilgisi canlı bir JCR aramasıyla tam
olarak eşleşmeyebilir ve derleme, Tablo~\ref{tab:related}'teki on-çalışmalı
karşılaştırma matrisinden daha geniş olsa da, kapsamlı olduğu
varsayılamaz. Tam yinelenen satırlar bölmeden \textit{önce}
kaldırılır (Bölüm~\ref{sec:method}A) ve sıfır kalan bölümler-arası örtüşme
doğrulanır (Bölüm~\ref{sec:results}A); Bölüm~\ref{sec:method}B'nin
belirttiği gibi bu güvence yalnızca tam-yinelenen satırları kapsar,
oturum- veya cihaz-korelasyonlu, özdeş-olmayan akışları kapsamaz, çünkü
yayımlanan CSV dağıtımı, gruplandırılmış bir bölmenin oluşturulmasına
veya doğrulanmasına izin verecek satır-düzeyi bir oturum veya cihaz
tanımlayıcısı taşımaz --- raporlanan test-bölümü F1'i buna göre, o
sızıntı sınıfından zaten arındırılmış bir sonuç değil, oturum- veya
cihaz-gruplandırılmış bir bölmenin göstereceği değerin bir üst sınırı
olarak okunmalıdır. Ayrı, daha küçük etiket-belirsiz
satırlar olgusu (özdeş öznitelikler, farklı etiketler;
Bölüm~\ref{sec:results}A) bir sızıntı yapaylığı değil bir veri-kalitesi
tavanıdır ve tasarım gereği korunur. Model seçimi için kullanılan
belirsizlik aralıkları (beş-katlamalı çapraz doğrulama ve eşleştirilmiş
bootstrap), veri-örnekleme ve test-örnekleme varyansını yakalar ama tek
başlarına sabit bir veri kümesinden eğitim rastgeleliğini yakalamaz;
kazanan konfigürasyonun doğrudan,
20-tohumlu bir eğitim-varyansı kontrolü eklenmiştir
(Bölüm~\ref{sec:method}G, \ref{sec:results}E), ancak kontrol yalnızca
kazanan modelin kendi nihai konfigürasyonuna uygulanır, karşılaştırılan
her modele değil. Eşleştirilmiş bootstrap prosedürünün kendisi, test
bölümünü yeniden örneklerken hâlâ satır-düzeyi bağımsızlığı varsayar; tam
yinelenen satırlar bölmeden önce kaldırıldığından, bu varsayım
yakından karşılanır, ama kalan
etiket-belirsiz satırlar (Bölüm~\ref{sec:results}A) onun tam olarak
karşılanmadığı anlamına gelir ve raporlanan güven aralıkları bu nedenle
tamamen bağımsız satırlar altında olacağından marjinal olarak daha dar
kalabilir."""

p(cp(vc1))
p()

# ------------------------------------------------------------- BÖLÜM VI
p(r"\section{Sonuç ve Gelecek Çalışmalar}\label{sec:conclusion}")

vi1 = r"""Bu çalışma, ``hangi model en iyi'' sorusundan daha dar bir soruyu
yanıtlamaya çıktı: denetimli, açıklanmış bir protokol verildiğinde ---
tam-yinelenen eğitim-test sızıntısını yalnızca ölçülmüş olmaktan çok yapısal olarak
imkânsız kılan bölme-öncesi tekilleştirme, gerçekçi her rakip genelinde
ve tohum-sağlamlığı kontrol edilmiş eşit-bütçeli bir hiperparametre
araması, çapraz doğrulamadan yeniden kullanılmak yerine değerlendirme
tasarımına uygun bir eşleştirilmiş bootstrap güven aralığı, eğitim-tohumu
varyansının doğrudan bir ölçümü ve hem birbirlerine hem de iki bağımsız
model genelinde çapraz kontrol edilen iki bağımsız açıklanabilirlik
yöntemi --- CICIoT2023 üzerinde ARP spoofing tespiti üzerine bir
model-seçim kararı hakkında dürüstçe ne iddia edilebilir?"""

vi2 = r"""Kalibre edilmiş cevap şudur: LightGBM, kendi eşit-bütçeli
arama-bulunmuş konfigürasyonu altında, karşılaştırılan altı model
ailesi arasında en yüksek test-bölümü F1'ine ulaşır (0.9190, \%95 GA
[0.9170, 0.9209]), bölme öncesinde satırların \%2.19'unun tam-yinelenen
olarak çıkarıldığı, ardından sıfır doğrulanmış bölümler-arası örtüşme
bırakan bir popülasyon üzerinde.
LightGBM'in en yakın rakibi XGBoost'a karşı marjı küçüktür (+0.0008) ve
eşleştirilmiş bir bootstrap altında sıfırdan istatistiksel olarak ayırt
edilemez; ikincil ölçütler
(eğitim süresi, model boyutu) burada LightGBM'i ek olarak desteklemez,
bu nedenle bu çalışmanın seçimi yalnızca F1 nokta tahminine dayanır, bu
açıkça belirtilmiştir. İki
bağımsız kontrol, her belirsizlik kaynağını ortadan kaldırmadan belirli
bir alternatif açıklamayı eler: bir eğitim-tohumu-varyansı ölçümü, marjın
LightGBM'in kendi eğitim-çalıştırmadan-çalıştırmaya gürültüsünün 2.81
katı olduğunu gösterir (eğitim rastgeleliğinin bir yapaylığı değil) ve
tam eşit-bütçeli aramanın ikinci-tohumlu bir yeniden çalıştırması, en
fazla 0.0005'lik en-iyi-ÇD-F1 kaymalarıyla özdeş bir model sıralaması
üretir (aramanın kendi rastgeleliğinin bir yapaylığı değil) --- adillik-denetimli
eşit bir arama \textit{bütçesi} yine de bu çalışmanın bulmak üzere yola
çıkmadığı bir seçim-yanlılığı riskini ortaya çıkarırken: Random Forest'ın
çapraz-doğrulama ölçütü, aynı bütçe altında artırma ailelerininkinden bir
büyüklük mertebesi daha gürültülüdür, aramanın kendisinin adil yürütülüp
yürütülmediğinden bağımsız olarak, model seçiminde aşırı uyum için
belgelenmiş yeterli bir koşul. Kazanan modelin açıklaması iki
kontrolle doğrulanır: SHAP
öznitelik sıralaması, aynı modelin iki bağımsız uydurulmuş hiperparametre
konfigürasyonu genelinde maddi olarak kararlıdır ve aynı sıralama, bağımsız eğitilmiş bir rakip
modelin kendi SHAP sıralamasıyla güçlü biçimde uyuşur (Kendall $\tau$ =
0.8920), bu çalışmanın öznitelik-önem bulgularının tek bir uydurulmuş
modelden çok veriyi yansıttığının kanıtı. Gelecek çalışmalar, bu
denetimli protokolü CICIoT2023'ün diğer 32 saldırı türüne
genişletebilir, burada iki artırma çerçevesi için gözlemlenen
çapraz-model açıklanabilirlik uyuşmasının mimari olarak daha uzak model
ailelerine uzayıp uzamadığını sınayabilir ve daha büyük veya farklı
yapılandırılmış bir hiperparametre-arama bütçesinin Random Forest'ın
nispeten yüksek seçim-varyansı farkını daraltıp daraltmadığını
değerlendirebilir, ve satır-düzeyi bir oturum veya cihaz tanımlayıcısı
mevcut olduğunda bu protokolü oturum- veya cihaz-gruplandırılmış bir
bölme altında tekrarlayarak burada kurulan yalnızca-tam-yinelenen
sızıntı güvencesini (Bölüm~\ref{sec:method}B, \ref{sec:discussion}C)
özdeş-olmayan, oturum-korelasyonlu akış sızıntısına karşı
sınırlandırabilir."""

for para in (vi1, vi2):
    p(cp(para))
    p()

# ------------------------------------------------------------- EK A (P0-3)
p(r"\clearpage")
p(r"\appendices")
p(r"\section{Hiperparametre Arama Uzayı ve Nihai Konfigürasyonlar}\label{app:hp}")
p(r"\FloatBarrier")

appa_intro_tr = r"""Tablo~\ref{tab:searchspace}, dört ağaç-topluluğu ailesinin
her biri için (Bölüm~\ref{sec:method}F) taranan Optuna TPE arama uzayını listeler;
aşağıdaki her dağılım ve sınır doğrudan arama betiğinden okunmuştur ve
seed=42 ile seed=43 çalışmaları arasında özdeştir (Bölüm~\ref{sec:results}E).
Tablo~\ref{tab:finalconfigs}, bu çalışmada raporlanan her model için ortaya
çıkan parametre değerlerini listeler: dört ağaç topluluğunun her biri için
nihai olarak benimsenen arama-ile-bulunmuş konfigürasyon
(Bölüm~\ref{sec:results}D--E), lojistik regresyon ve MLP için sabit kontrol olarak
kullanılan elle-seçilmiş konfigürasyon, ve Bölüm~\ref{sec:results}E ikisini doğrudan
karşılaştırdığı için, LightGBM'in arama-ile-bulunmuş konfigürasyonunun
yanında kendi elle-seçilmiş konfigürasyonu."""

p(cp(appa_intro_tr))
p()

p(r"""\begin{table*}[!h]
\centering
\caption{Optuna TPE Arama Uzayı, Dört Ağaç-Topluluğu Ailesi (40 Deneme, 3-Katlamalı ÇD, Seed=42/43)}
\label{tab:searchspace}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lllll@{}}
\toprule
Parametre & LightGBM & XGBoost & CatBoost & Random Forest \\
\midrule
n\_estimators / iterations & tam[100,400] & tam[100,400] & tam[100,400] & tam[100,400] \\
learning\_rate & log[0.01,0.2] & log[0.01,0.2] & log[0.01,0.2] & --- \\
max\_depth / depth & tam[3,15] & tam[3,12] & tam[3,10] & tam[5,30] \\
num\_leaves & tam[15,255] & --- & --- & --- \\
min\_child\_samples & tam[5,100] & --- & --- & --- \\
min\_child\_weight & --- & tam[1,20] & --- & --- \\
subsample & [0.6,1.0] & [0.6,1.0] & [0.6,1.0] & --- \\
colsample\_bytree & [0.6,1.0] & [0.6,1.0] & --- & --- \\
reg\_alpha & log[1e-8,10] & log[1e-8,10] & --- & --- \\
reg\_lambda & log[1e-8,10] & log[1e-8,10] & --- & --- \\
l2\_leaf\_reg & --- & --- & log[1.0,20.0] & --- \\
random\_strength & --- & --- & log[1e-8,10] & --- \\
border\_count & --- & --- & tam[32,255] & --- \\
rsm & --- & --- & [0.6,1.0] & --- \\
min\_samples\_split & --- & --- & --- & tam[2,20] \\
min\_samples\_leaf & --- & --- & --- & tam[1,20] \\
max\_features & --- & --- & --- & [0.3,1.0] \\
max\_samples & --- & --- & --- & [0.5,1.0] \\
min\_impurity\_decrease & --- & --- & --- & [0.0,0.01] \\
criterion & --- & --- & --- & \{gini,entropy,log\_loss\} \\
\bottomrule
\end{tabular}
\vspace{2pt}

{\footnotesize ``tam'' tamsayı-değerli bir öneriyi, ``log'' log-uniform
sürekli bir öneriyi, ve işaretsiz bir parantez uniform-sürekli bir
öneriyi belirtir; --- ilgili ailenin taramadığı bir parametreyi
işaretler. Her aile ve her deneme için sabit tutulan, kapasite değil
tekrarlanabilirlik ya da hesaplama uygulanabilirliği gerekçesiyle:
\texttt{random\_state} (denemenin kendi arama tohumu, 42 veya 43),
\texttt{n\_jobs}\slash\texttt{thread\_count}\,=\,$-1$. Ayrıca sabit
tutulan: LightGBM \texttt{verbosity}\,=\,$-1$; XGBoost
\texttt{tree\_method}\,=\,\texttt{hist}, \texttt{eval\_metric}\,=\,\texttt{logloss};
CatBoost \texttt{bootstrap\_type}\,=\,\texttt{Bernoulli}, \texttt{verbose}\,=\,0;
Random Forest \texttt{bootstrap}\,=\,\texttt{True}. Tablo~\ref{tab:hpsearch}'nin
her aile için ``Sabit'' sayısı, tam olarak bu listeden
\texttt{random\_state}'in çıkarılmış hâlidir (arama tohumunun kendisi
sayılmaz): LightGBM için 2, XGBoost için 3, CatBoost için 3, Random
Forest için 2. LightGBM'in
\texttt{num\_leaves} parametresi, diğer üç ailenin varsayılan büyüme
stratejileri altında doğrudan bir karşılığı olmayan tek mimari
eksendir (Bölüm~\ref{sec:results}D).}
\end{table*}
""")

p(r"\FloatBarrier")

p(r"""\begin{table*}[!h]
\centering
\caption{Bu Çalışmada Raporlanan Her Model İçin Nihai Konfigürasyonlar (Parametreler ve Karar Eşiği)}
\label{tab:finalconfigs}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}>{\raggedright\arraybackslash}p{2.9cm}>{\raggedright\arraybackslash}p{2.3cm}>{\raggedright\arraybackslash}p{10.8cm}c@{}}
\toprule
Model (konfigürasyon) & Kaynak & Parametreler & Eşik \\
\midrule
LightGBM (nihai) & arama-ile-bulunmuş & n\_estimators=375, learning\_rate=0.0988, num\_leaves=207, max\_depth=13, min\_child\_samples=68, subsample=0.9998, colsample\_bytree=0.7145, reg\_alpha=0.0308, reg\_lambda=2.69e-06 & 0.4307 \\
LightGBM (elle-seçilmiş) & elle-seçilmiş & num\_leaves=127, learning\_rate=0.1, n\_estimators=200 & 0.4712 \\
XGBoost (nihai) & arama-ile-bulunmuş & n\_estimators=336, learning\_rate=0.1033, max\_depth=12, min\_child\_weight=6, subsample=0.8347, colsample\_bytree=0.6854, reg\_alpha=6.15e-07, reg\_lambda=0.5565 & 0.4571 \\
CatBoost (nihai) & arama-ile-bulunmuş & iterations=332, learning\_rate=0.1684, depth=10, l2\_leaf\_reg=5.1505, subsample=0.8486, random\_strength=2.73e-07, border\_count=177, rsm=0.8672 & 0.4391 \\
Random Forest (nihai) & arama-ile-bulunmuş & n\_estimators=204, max\_depth=15, min\_samples\_split=13, min\_samples\_leaf=1, max\_features=0.6166, max\_samples=0.9979, min\_impurity\_decrease=1.92e-05, criterion=log\_loss & 0.3914 \\
Lojistik Regresyon (nihai) & elle-seçilmiş kontrol & C=100 & 0.3696 \\
MLP (nihai) & elle-seçilmiş kontrol & hidden\_layer\_sizes=(64,32,16) & 0.4598 \\
\bottomrule
\end{tabular}
\vspace{2pt}

{\footnotesize ``Nihai,'' her modelin Tablo~\ref{tab:finaltest}'e (Bölüm~\ref{sec:results}E)
taşıdığı konfigürasyondur. LightGBM'in elle-seçilmiş satırı,
Bölüm~\ref{sec:results}E'nin eşleştirilmiş-bootstrap kararında
nihai satırıyla karşılaştırılan satırdır; bu karşılaştırma ve
Bölüm~\ref{sec:results}F'nin duyarlılık kontrolü dışında
raporlanan hiçbir sonuçta kendisi kullanılmaz. Tablo~\ref{tab:searchspace}'in
notunda listelenen tüm sabit-tutulan parametreler burada da aynen
geçerlidir. Her eşik, o satırın kendi konfigürasyonu altında doğrulama
bölümünde F1-optimal değerdir (Bölüm~\ref{sec:results}E, \ref{sec:results}C).}
\end{table*}
""")

p(r"\FloatBarrier")


# ---------------------------------------------------- VERİ VE KOD ERİŞİMİ
p(r"""\section*{Tekrarlanabilirlik ve Araştırma Dosyaları}

Bu makalede açıklanan her adımı uygulayan tam kaynak kodu, tohum
manifestosu, bölme şartnamesi ve bölme-doğrulama raporuyla birlikte,
sürüm kontrollü bir depoda tutulmaktadır. Erişim şu anda kısıtlıdır ve
danışman yazarla paylaşılmaktadır; depo, başvuru zamanında hedef
derginin politikasına göre kamuya açılacak veya anonimleştirilmiş bir
kopyası sağlanacaktır.
% TODO(ask): bu depoda şu anda bir Zenodo/OSF DOI'si ya da ayrı bir
% anonim-GitHub-bağlantısı kopyası bulunmuyor (doğrulandı: depo
% içinde hiçbir yerde böyle bir referans bulunamadı). Başvurudan önce
% biri oluşturulacaksa, DOI/URL'si yukarıdaki "hedef derginin
% politikasına göre" cümlesinin yerine somut bir bağlantıyla
% geçmelidir; aksi halde bu cümle mevcut durumun doğru,
% uydurulmamış ifadesi olarak bırakılmıştır.

\begin{itemize}
  \item \textbf{Kod deposu:} \url{https://github.com/mridvannahya/arp-spoofing-ciciot2023}
  \item \textbf{Veri ve ek dosyalar:} yukarıdaki kod deposunun içinde
        (\texttt{results/}); ham CICIoT2023 veri kümesinin
        kendisi doğrudan orijinal yayıncısından temin edilir (aşağıdaki
        Veri kümesi maddesine bakınız), burada yeniden barındırılmaz.
  \item \textbf{Kod sürümü:} commit \texttt{d2b4536}, sürüm
        \texttt{v1.1}, 2026-08-26 tarihli
  \item \textbf{Veri kümesi:} CICIoT2023, Kanada Siber Güvenlik
        Enstitüsü tarafından kamuya açık olarak yayınlanmıştır~\cite{ref7};
        bu çalışma ondan türetilmiş bir ikili alt küme (zararsız $+$
        MITM-ArpSpoofing) kullanır, veri kümesinin kendi kullanım
        koşulları altında. Yeni hiçbir veri toplanmamıştır.
\end{itemize}

Tüm deneyler 11.\ Nesil Intel Core i7-11800H CPU (8 çekirdek, 16 mantıksal
iş parçacığı, 2,30~GHz taban saat hızı) ve 16~GB RAM ile Windows 11
üzerinde çalıştırılmıştır; GPU hızlandırması kullanılmamıştır.
Python bilimsel yığını sabit sürümlere sabitlenmiştir: pandas 3.0.3,
NumPy 2.4.4, scikit-learn 1.8.0, SciPy 1.17.1, imbalanced-learn 0.14.1,
LightGBM 4.6.0, XGBoost 3.2.0, CatBoost 1.2.10, matplotlib 3.10.9,
seaborn 0.13.2, SHAP 0.52.0, LIME 0.2.0.1 ve Optuna 4.9.0.
İşlem hattının herhangi bir yerinde kullanılan her rastgele tohum,
deponun tohum manifestosunda listelenmiştir.""")
p()

p(r"""\section*{Yazar Katkıları (CRediT)}

\textbf{Kavramsallaştırma:} M.\,R.\ Nahya.
\textbf{Metodoloji:} M.\,R.\ Nahya.
\textbf{Yazılım:} M.\,R.\ Nahya.
\textbf{Doğrulama:} M.\,R.\ Nahya.
\textbf{Biçimsel analiz:} U.\,A.\ Zeybek.
\textbf{Araştırma:} M.\,R.\ Nahya.
\textbf{Veri küratörlüğü:} M.\,R.\ Nahya.
\textbf{Yazım --- özgün taslak:} U.\,A.\ Zeybek.
\textbf{Yazım --- gözden geçirme ve düzenleme:} U.\,A.\ Zeybek.
\textbf{Görselleştirme:} M.\,R.\ Nahya.
\textbf{Danışmanlık:} M.\,R.\ Nahya.
\textbf{Proje yönetimi:} U.\,A.\ Zeybek.""")
p()

p(r"""\section*{Teşekkür}

Yazarlar, bu çalışma boyunca danışmanlığı ve rehberliği için Mustafa
Furkan Ceylan'a teşekkür eder.""")
p()

p(r"""\section*{Beyanlar}

\textbf{Çıkar çatışması:} Yazarlar, bu makalede raporlanan çalışmayı
etkilemiş gibi görünebilecek herhangi bir rekabetçi mali çıkarları veya
kişisel ilişkileri olmadığını beyan eder.

\textbf{Finansman:} Bu araştırma kamu, ticari veya kâr amacı gütmeyen
sektörlerdeki herhangi bir finansman kuruluşundan özel bir hibe
almamıştır.

\textbf{Etik onay ve veri kullanım izni:} Bu çalışma yalnızca kamuya
açık CICIoT2023 kıyaslama kümesini kullanır, bu kümede insan denek ve
kişisel olarak tanımlayıcı hiçbir bilgi yoktur; hiçbir etik onay
gerekmemiştir. Veri kümesi, yazarlarının yayınladığı koşullara uygun
olarak kullanılmıştır.

\textbf{Veri erişilebilirliği:} CICIoT2023 veri kümesi Kanada Siber
Güvenlik Enstitüsü'nden kamuya açık olarak erişilebilirdir. Türetilmiş
ikili alt küme, tekilleştirme ve bölme çıktıları, ve tüm ara sonuçlar
yukarıda listelenen depoda tutulmaktadır; Tekrarlanabilirlik ve
Araştırma Dosyaları bölümüyle tutarlı biçimde, bu depoya erişim şu anda
danışman yazarla sınırlıdır ve başvuru zamanında hedef derginin
politikasına göre kamuya açılacak veya anonimleştirilmiş bir kopyası
sağlanacaktır.

\textbf{Üretken yapay zekâ kullanımı:} Bu çalışmanın hazırlanması
sırasında yazarlar, veri işleme ve analiz kodlarının hazırlanmasında ve
LaTeX belge hazırlığında Claude'dan (Anthropic) yararlanmıştır.
Deneysel tasarım, metodoloji ve sonuçların yorumlanması yazarlara
aittir. Yazarlar yapay zekâ yardımıyla üretilen tüm içeriği gözden
geçirip doğrulamış ve nihai metnin tüm sorumluluğunu üstlenmiştir.""")
p()

# ------------------------------------------------------------ (Ek A/B çıkarıldı;
# Karar Kaydı tablosu build_ek_materyal_tr.py -> ek_materyal_tr.tex'e
# taşındı (ayrı ek materyal PDF'i). Değişiklik Günlüğü + Boşluk
# Doğrulama Skoru paper/arsiv/eski_ek_B_changelog_ve_gap_score.md'ye
# arşivlendi, hiçbir yerde yayınlanmıyor. Bkz. AJAN_PROMPT_v2_TAM.md Görev B.

# --------------------------------------------------------------- KAYNAKLAR
# NOT: Kaynakça, akademik gelenek gereği özgün (İngilizce) dilinde
# bırakılmıştır; içerik ve sıra build_main_tex.py'deki İngilizce sürümle
# (Faz-4 sonrası, tam citation-order yeniden numaralandırma geçişinden
# sonraki) birebir aynıdır.
p(r"\clearpage")
p()
p(r"\begin{thebibliography}{33}")

refs = [
("ref4", r"F. Mvah, V. Kengne Tchendji, C. Tayou Djamegni, A. H. Anwar, D. K. Tosh, and C. Kamhoua, ``GaTeBaSep: game theory-based security protocol against ARP spoofing attacks in software-defined networks,'' \textit{International Journal of Information Security}, vol.~23, no.~1, pp.~373--387, 2024, doi: 10.1007/s10207-023-00749-0."),
("ref1", r"S. Majumder, M. K. Deb Barma, and A. Saha, ``ARP spoofing detection using machine learning classifiers: an experimental study,'' \textit{Knowledge and Information Systems}, vol.~67, no.~1, pp.~727--766, 2025, doi: 10.1007/s10115-024-02219-y."),
("ref2", r"M. M. Alani, A. I. Awad, and E. Barka, ``ARP-PROBE: An ARP spoofing detector for Internet of Things networks using explainable deep learning,'' \textit{Internet of Things}, vol.~23, art.~100861, 2023, doi: 10.1016/j.iot.2023.100861."),
("ref3", r"V. Vajrobol, G. J. Saxena, A. Pundir, S. Singh, B. B. Gupta, A. Gaurav, and M. Rahaman, ``Identify spoofing attacks in Internet of Things (IoT) environments using machine learning algorithms,'' \textit{Journal of High Speed Networks}, vol.~31, no.~1, pp.~61--70, 2025, doi: 10.1177/09266801241295886."),
("ref5", r"M. Kumar and C. S. Dash, ``Detecting and Preventing ARP Spoofing Attacks Using Real-Time Data Analysis and Machine Learning,'' \textit{International Journal of Innovative Research in Computer Science and Technology}, vol.~12, no.~5, pp.~47--55, 2024, doi: 10.55524/ijircst.2024.12.5.7."),
("ref6", r"S. Soltani, A. Asghari, H. Azgomi, and A. Forestiero, ``ARP spoofing detection using coral reefs optimization algorithm and MLP network,'' \textit{Neural Computing and Applications}, vol.~38, art.~358, 2026, doi: 10.1007/s00521-026-12040-z."),
("ref7", r"E. C. P. Neto, S. Dadkhah, R. Ferreira, A. Zohourian, R. Lu, and A. A. Ghorbani, ``CICIoT2023: A Real-Time Dataset and Benchmark for Large-Scale Attacks in IoT Environment,'' \textit{Sensors}, vol.~23, no.~13, art.~5941, 2023, doi: 10.3390/s23135941."),
("ref8", r"W. Chen, H. Yang, L. Yin, and X. Luo, ``Large-scale IoT attack detection scheme based on LightGBM and feature selection using an improved salp swarm algorithm,'' \textit{Scientific Reports}, vol.~14, art.~19165, 2024, doi: 10.1038/s41598-024-69968-2."),
("ref9", r"M. Houichi, F. Jaidi, and A. Bouhoula, ``Enhancing Smart City Security: An Intrusion Detection System Using Machine Learning Methods With the UNB CIC IoT 2023 Dataset,'' \textit{IET Smart Cities}, vol.~7, no.~1, art.~e70014, 2025, doi: 10.1049/smc2.70014."),
("ref10", r"K. S. Adewole, A. Jacobsson, and P. Davidsson, ``Intrusion Detection Framework for Internet of Things with Rule Induction for Model Explanation,'' \textit{Sensors}, vol.~25, no.~6, art.~1845, 2025, doi: 10.3390/s25061845."),
("ref11", r"M. Abd Elaziz, I. A. Fares, A. Dahou, and M. Shrahili, ``Federated learning framework for IoT intrusion detection using tab transformer and nature-inspired hyperparameter optimization,'' \textit{Frontiers in Big Data}, vol.~8, art.~1526480, 2025, doi: 10.3389/fdata.2025.1526480."),
("ref12", r"C. E. L. Asry, I. Benchaji, S. Douzi, and B. E. L. Ouahidi, ``Enhancing cybersecurity: A high-performance intrusion detection approach through boosting minority class recognition,'' \textit{PLOS ONE}, vol.~20, no.~3, art.~e0317346, 2025, doi: 10.1371/journal.pone.0317346."),
("ref14", r"S. Kapoor and A. Narayanan, ``Leakage and the reproducibility crisis in machine-learning-based science,'' \textit{Patterns}, vol.~4, no.~9, art.~100804, 2023, doi: 10.1016/j.patter.2023.100804."),
("ref15", r"N. V. Chawla, K. W. Bowyer, L. O. Hall, and W. P. Kegelmeyer, ``SMOTE: Synthetic Minority Over-sampling Technique,'' \textit{Journal of Artificial Intelligence Research}, vol.~16, pp.~321--357, 2002, doi: 10.1613/jair.953."),
("ref13", r"J. Dem\v{s}ar, ``Statistical Comparisons of Classifiers over Multiple Data Sets,'' \textit{Journal of Machine Learning Research}, vol.~7, no.~1, pp.~1--30, 2006. [Online]. Available: \url{https://www.jmlr.org/papers/v7/demsar06a.html}"),
("ref16", r"B. Efron, ``Bootstrap methods: another look at the jackknife,'' \textit{The Annals of Statistics}, vol.~7, no.~1, pp.~1--26, 1979, doi: 10.1214/aos/1176344552."),
("ref17", r"J. Davis and M. Goadrich, ``The Relationship Between Precision-Recall and ROC Curves,'' in \textit{Proc. 23rd Int. Conf. Machine Learning (ICML)}, 2006, pp.~233--240, doi: 10.1145/1143844.1143874."),
("ref18", r"T. Saito and M. Rehmsmeier, ``The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets,'' \textit{PLOS ONE}, vol.~10, no.~3, art.~e0118432, 2015, doi: 10.1371/journal.pone.0118432."),
("ref21", r"S. M. Lundberg and S.-I. Lee, ``A Unified Approach to Interpreting Model Predictions,'' in \textit{Advances in Neural Information Processing Systems 30 (NeurIPS)}, 2017. [Online]. Available: \url{https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html}"),
("ref22", r"M. T. Ribeiro, S. Singh, and C. Guestrin, ``\,`Why Should I Trust You?': Explaining the Predictions of Any Classifier,'' in \textit{Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining (KDD)}, 2016, pp.~1135--1144, doi: 10.1145/2939672.2939778."),
("ref24", r"D. Gaspar, P. Silva, and C. Silva, ``Explainable AI for Intrusion Detection Systems: LIME and SHAP Applicability on Multi-Layer Perceptron,'' \textit{IEEE Access}, vol.~12, pp.~30164--30175, 2024, doi: 10.1109/access.2024.3368377."),
("ref25", r"P. Hermosilla, S. Berr\'ios, and H. Allende-Cid, ``Explainable AI for Forensic Analysis: A Comparative Study of SHAP and LIME in Intrusion Detection Models,'' \textit{Applied Sciences}, vol.~15, art.~7329, 2025, doi: 10.3390/app15137329."),
("ref23", r"G. Visani, E. Bagli, F. Chesani, A. Poluzzi, and D. Capuzzo, ``Statistical stability indices for LIME: Obtaining reliable explanations for machine learning models,'' \textit{Journal of the Operational Research Society}, vol.~73, no.~1, pp.~91--101, 2022, doi: 10.1080/01605682.2020.1865846."),
("ref26", r"V. Z. Mohale and I. C. Obagbuwa, ``A systematic review on the integration of explainable artificial intelligence in intrusion detection systems to enhancing transparency and interpretability in cybersecurity,'' \textit{Frontiers in Artificial Intelligence}, vol.~8, art.~1526221, 2025, doi: 10.3389/frai.2025.1526221."),
("ref20", r"G. C. Cawley and N. L. C. Talbot, ``On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation,'' \textit{Journal of Machine Learning Research}, vol.~11, pp.~2079--2107, 2010. [Online]. Available: \url{https://www.jmlr.org/papers/v11/cawley10a.html}"),
("ref31", r"N. Cliff, ``Dominance statistics: Ordinal analyses to answer ordinal questions,'' \textit{Psychological Bulletin}, vol.~114, no.~3, pp.~494--509, 1993, doi: 10.1037/0033-2909.114.3.494."),
("ref32", r"J. Romano, J. D. Kromrey, J. Coraggio, and J. Skowronek, ``Appropriate statistics for ordinal level data: Should we really be using t-test and Cohen's d for evaluating group differences on the NSSE and other surveys?'' in \textit{Proc. Annual Meeting of the Florida Association of Institutional Research}, 2006, pp.~1--33."),
("ref33", r"A. Kraskov, H. St\"{o}gbauer, and P. Grassberger, ``Estimating mutual information,'' \textit{Physical Review E}, vol.~69, art.~066138, 2004, doi: 10.1103/PhysRevE.69.066138."),
("ref27", r"T. Chen and C. Guestrin, ``XGBoost: A Scalable Tree Boosting System,'' in \textit{Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining (KDD)}, 2016, pp.~785--794, doi: 10.1145/2939672.2939785."),
("ref28", r"G. Ke, Q. Meng, T. Finley, T. Wang, W. Chen, W. Ma, Q. Ye, and T.-Y. Liu, ``LightGBM: A Highly Efficient Gradient Boosting Decision Tree,'' in \textit{Advances in Neural Information Processing Systems 30 (NeurIPS)}, 2017, pp.~3149--3157. [Online]. Available: \url{https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html}"),
("ref29", r"L. Prokhorenkova, G. Gusev, A. Vorobev, A. V. Dorogush, and A. Gulin, ``CatBoost: unbiased boosting with categorical features,'' in \textit{Advances in Neural Information Processing Systems 31 (NeurIPS)}, 2018, pp.~6639--6649. [Online]. Available: \url{https://proceedings.neurips.cc/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html}"),
("ref30", r"L. Breiman, ``Random Forests,'' \textit{Machine Learning}, vol.~45, no.~1, pp.~5--32, 2001, doi: 10.1023/A:1010933404324."),
("ref34", r"T. Akiba, S. Sano, T. Yanase, T. Ohta, and M. Koyama, ``Optuna: A Next-Generation Hyperparameter Optimization Framework,'' in \textit{Proc. 25th ACM SIGKDD Int. Conf. Knowledge Discovery \& Data Mining (KDD)}, 2019, pp.~2623--2631, doi: 10.1145/3292500.3330701."),
("ref19", r"S. Raschka, ``Model Evaluation, Model Selection, and Algorithm Selection in Machine Learning,'' \textit{arXiv:1811.12808}, 2018, doi: 10.48550/arXiv.1811.12808."),
]

# \balance (B-3): kaynakçanın yalnızca son sayfasının iki sütununu
# dengeler. \begin{thebibliography} öncesine değil, o son sayfayı şu an
# başlatan girdinin (ref27, [29] olarak görünür) önüne yerleştirilmiştir
# -- çok erken yerleştirmek, hâlâ tam dolu olan önceki sayfayı da yeniden
# dengelemeye çalışma riski taşır. Kaynak listesi değişip son sayfanın
# ilk girdisi kayarsa, bu yerleşim de onunla birlikte taşınmalıdır.
BALANCE_BEFORE_KEY = "ref27"
for key, text in refs:
    if key == BALANCE_BEFORE_KEY:
        p(r"\balance")
    p(r"\bibitem{" + key + "}")
    p(text)

p(r"\end{thebibliography}")
p()

p(r"\end{document}")

final_text = "\n".join(W) + "\n"

# İngilizce sürümle özdeş (P2-1): "$$ ... \eqno{(N)} $$" yapısını gerçek,
# otomatik-numaralı "\begin{equation}\label{eq:eqK}...\end{equation}"
# biçimine dönüştür, böylece (daha önce roman (i)-(iii) ve arabik (1)-(7)
# karışımı olan) her denklem, belgedeki gerçek fiziksel görünme sırasına
# göre kesintisiz (1)-(10) olarak numaralanır; K bu eşleşmenin belgedeki
# 1-tabanlı sırasıdır. Orijinal \eqno{(...)} değeri artık numaralama için
# kullanılmaz.
_eq_counter = [0]
def _eq_repl(m):
    _eq_counter[0] += 1
    body = m.group(1).strip()
    label = f"eq:eq{_eq_counter[0]}"
    return r"\begin{equation}" + "\n" + body + "\n" + r"\label{" + label + "}" + "\n" + r"\end{equation}"

final_text = re.sub(
    r"\$\$(.*?)\\eqno\{(\((?:\d+|[ivx]+)\))\}\$\$",
    _eq_repl,
    final_text,
    flags=re.S,
)

# "Bölüm~\ref{sec:xxx}G" -> "Bölüm~\ref{sec:xxx}-G" (İngilizce sürümle
# aynı düzeltme: bölüm numarası ile alt-bölüm harfi arasına tire ekle).
final_text = re.sub(
    r"(\\ref\{sec:[a-zA-Z]+\})([A-H])\b",
    r"\1-\2",
    final_text,
)

with open(OUT_PATH, "w", encoding="utf-8") as f:
    f.write(final_text)
print("wrote", OUT_PATH, "(%d lines)" % len(W))

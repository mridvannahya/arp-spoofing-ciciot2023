# -*- coding: utf-8 -*-
r"""Bagimsiz ek materyal belgesi: Karar Kaydi tablosu (eskiden main_turkce.tex'in
Ek A'siydi), AJAN_PROMPT_v2_TAM.md Gorev B geregince cikarildi. Bu, mainturkce.pdf'in
BIR PARCASI DEGIL, AYRI bir derlenen PDF'tir. Bagimsiz oldugu icin, ana
makaledeki bolumlere capraz-referanslar duz metin olarak yazilmistir
(orn. "Bolum IV-G"), \ref{} degil -- bu belgenin main_turkce.tex'in \label
hedeflerine erisimi yoktur.

Calistir: python build_ek_materyal_tr.py  (ek_materyal_tr.tex yazar)
"""
import os
OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ek_materyal_tr.tex")

W = []
def p(s=""):
    W.append(s)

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
\usepackage{xcolor}
\usepackage{url}
\usepackage[hyphens]{xurl}
\usepackage{hyperref}
\hypersetup{colorlinks=true, linkcolor=black, citecolor=black, urlcolor=black}
\renewcommand{\abstractname}{\"{O}z}
\renewcommand{\tablename}{TABLO}
\renewcommand{\figurename}{Şekil}

\begin{document}

\title{Ek Materyal --- Karar Kaydı\\
\large CICIoT2023 Üzerinde ARP Sahtekârlığı Tespiti için Tekrarlanabilir Bir Model Seçim Protokolü}

\author{
\IEEEauthorblockN{Muhammed R\i dvan Nahya, Umut Ayberk Zeybek}
\IEEEauthorblockA{Bilgisayar Mühendisliği Bölümü\\
Balıkesir Üniversitesi\\
Balıkesir, Türkiye\\
\{ridvannahya, umutayberkzeybek1\}@gmail.com}
}

\maketitle

\begin{abstract}
Bu belge, ``CICIoT2023 Üzerinde ARP Sahtekârlığı Tespiti için
Tekrarlanabilir Bir Model Seçim Protokolü: Hiperparametre Adilliği,
Bootstrap Güven Aralıkları ve Açıklayıcı Yöntem Uyuşmazlığı'' makalesine
eşlik eden ek materyaldir. Makalenin karar kaydını --- her ön işleme,
modelleme ve değerlendirme kararını, gerekçesini, değerlendirilen
alternatifi ve destekleyici kanıt dosyasına bir işaretçiyi --- tam
olarak yeniden üretir.
\end{abstract}

Bu çalışmada alınan her ön işleme, modelleme ve değerlendirme kararını,
her birinin gerekçesi, reddedilen alternatifi ve destekleyici kanıt
dosyasıyla birlikte içeren tam, madde madde karar kaydı, eşlik eden
depoda tutulmaktadır. Tablo~\ref{tab:appendixa}, en sonuç doğurucu
girdilerini, işlem hattı aşamasına göre çevrilmiş ve sıralanmış olarak
yoğunlaştırır; her biri depodaki belirli bir kanıt dosyasına kadar
izlenebilir.
""")

appendix_rows = [
("Veri hazırlığı",
 "Tam-yinelenen satırlar (39 öznitelik + etiket), bölmeden sonra değil, eğitim\\slash{}doğrulama\\slash{}test bölmesinden \\textit{önce} çıkarıldı",
 "Önce böl, örtüşmeyi sonra ölç",
 "Bölme-sonrası bir örtüşme ölçümü yalnızca sızıntıyı açığa çıkarabilir, önleyemez; bölme-öncesi tekilleştirme bölümler-arası örtüşmeyi yapısal olarak imkânsız kılar, \\%0'da doğrulanmıştır",
 "bölme-doğrulama tablosu"),
("Veri hazırlığı",
 "İkili alt küme 70/15/15 oranında, katmanlı, \\texttt{random\\_state=42} ile, tekilleştirilmiş popülasyon üzerinde bölündü",
 "80/10/10; 60/20/20",
 "Test bölümü tam olarak bir kez kullanılır; \\%15 ($\\sim$197B satır) güvenilir bir nihai tahmin için yeterince büyüktür; büyük bir eğitim payı (\\%70) beş-katlamalı ÇD'yi güçlendirir",
 "bölme özet tablosu"),
("Veri hazırlığı",
 "Satır-çıkarma taraması, yalnızca etiket sütunu değil, eksik değeri olan herhangi bir sütuna genişletildi (679 satır)",
 "Yalnızca etiket sütununu tara",
 "Daha erken, daha dar bir tarama, aksi halde eğitime sessiz NaN'lar olarak girecek başka yerlerdeki eksik öznitelik değerli satırları kaçırdı",
 "veri-hazırlığı günlüğü"),
("Veri hazırlığı",
 "\\texttt{Number} özniteliğinin karşılıklı-bilgi sıralamasına, orta düzey bir MI skoruna rağmen güvenilmedi",
 "MI sıralamasını olduğu gibi kabul et",
 "\\%99.95 sabit; Cliff's delta = 0.000 ve tek-öznitelik AUC = 0.500 sıfır ayırt edici sinyal gösteriyor --- MI'nin $k$-NN kestiricisinin neredeyse-sabit, düşük-kardinaliteli değişkenlerde kararsız olduğu bilinmektedir",
 "sınıf-ayrışım tablosu"),
("Öznitelik mühendisliği",
 "İki aday mühendislik özniteliği önceden ilan edilmiş bir tek-değişkenli taramayı geçti ama ölçülebilir bir ablasyon kazancı ($\\Delta$F1 = +0.0006) üretmedi ve nihai öznitelik kümesine eklenmedi",
 "Tek-değişkenli taramayı geçtikleri için yine de ekle",
 "Ölçülebilir çok-değişkenli fayda yok; bir ağaç topluluğu zaten korelasyonlu mevcut özniteliklerden karşılaştırılabilir bilgiyi çıkarıyor (ana makalenin Bölüm IV-G'si)",
 "ablasyon-sonuçları tablosu"),
("Ön işleme",
 "RobustScaler her model için tutuldu",
 "StandardScaler; ölçekleme yok",
 "Bu veri kümesinin ağır kuyruklu sütunları (örn., oran, varyans) için kuramsal olarak tercih edilir; ampirik olarak standart ölçeklemeye neredeyse özdeştir ve ölçekten-bağımsız ağaç toplulukları dahil hiçbir modele zarar vermez",
 "ölçekleme-karşılaştırma tablosu"),
("Ön işleme",
 "Hiçbir sınıf-dengesizliği stratejisi uygulanmadı (ne SMOTE ne sınıf ağırlıklandırması)",
 "SMOTE aşırı örnekleme; sınıf ağırlıklandırması",
 "Sabit bir LightGBM konfigürasyonu altında, ``müdahalesiz'' en iyi F1'i (0.9136) verdi; sınıf ağırlıklandırması duyarlılığı artırdı ama yanlış-pozitif oranını üçten fazla katladı (0.0080 $\\rightarrow$ 0.0258)",
 "dengesizlik-karşılaştırma tablosu"),
("Model karşılaştırması",
 "Random Forest, hesaplama-maliyeti gerekçesiyle dışlanmak yerine, üç artırma ailesiyle aynı 40-deneme bütçesinde eşit-bütçeli hiperparametre aramasına dahil edildi",
 "Random Forest'ı aramadan dışla ve yalnızca elle-seçilmiş konfigürasyonunu tut",
 "Bir model, az-ayarlanmış bir konfigürasyona dayanarak aleyhte seçilmemelidir; nihai bir dezavantaj adil biçimde aranmış bir konfigürasyona dayanmalıdır (ana makalenin Bölüm III-F'si)",
 "arama-uzayı ve arama-sonuçları tabloları"),
("Hi\\-per\\-pa\\-ra\\-met\\-re araması",
 "40-denemeli, 3-katlamalı eşit-bütçeli arama, aynı eğitim bölümü ve önceden hesaplanmış katlama ataması üzerinde, bağımsız TPE örnekleyici tohumlarıyla (42 birincil, 43 sağlamlık kontrolü) iki kez çalıştırıldı",
 "Aramayı bir kez çalıştır (yalnızca tohum=42) ve model başına tek bir sonuç raporla",
 "Rastgele bir örnekleyicinin kendi tohumu, sonlu bir arama bütçesinin hangi bölgesinin önce keşfedileceğini değiştirebilir; tek-tohumlu bir sonuç, tek başına gerçek bir konfigürasyon avantajını elverişli bir çekilişten ayırt edemez (ana makalenin Bölüm III-F'si)",
 "eşit-bütçeli arama-sonuçları tabloları (tohum=42 ve tohum=43)"),
("Hata analizi",
 "Hata-örüntüsü analizi, yalnızca grup medyanları yerine dört gerçek/yanlış-pozitif/negatif grup genelinde Cliff's delta ve Wasserstein-1 uzaklığı kullandı",
 "Yalnızca grup medyanlarını raporla",
 "Dört grupta da özdeş medyanlara sahip bir öznitelik (\\texttt{Min}), yine de bir medyan karşılaştırmasının kaçıracağı kuyruk davranışından kaynaklanan ölçülebilir bir Cliff's delta gösterdi",
 "hata-analizi tablosu"),
("Aç\\-ık\\-la\\-na\\-bi\\-lir\\-lik",
 "SHAP ve LIME tam olarak aynı, tek, katmanlı örnek örneklemi üzerinde karşılaştırıldı ve LIME'ın kendi 20-tohumlu yeniden-çalıştırma kararlılığı, tek bir LIME çalıştırmasını temel gerçek olarak ele almak yerine bağımsız olarak ölçüldü; SHAP ayrıca ikinci-sıradaki model için de hesaplandı",
 "LIME'ın öznitelik sıralamasını, bir kararlılık kontrolü olmadan doğrudan raporla; SHAP'ı yalnızca kazanan model için raporla",
 "``Bu açıklayıcı modelle uyuşmuyor''u ``bu açıklayıcı kendi önceki çalıştırmasıyla uyuşmuyor''dan ayırır; çapraz-model SHAP ``bu bulgu modele özgü''yü ``bu bulgu veriyi yansıtıyor''dan ayırır",
 "sıra-örtüşme, LIME-kararlılık ve çapraz-model-SHAP tabloları"),
("Sayısal tutarlılık",
 "Bu makale boyunca kullanılan eğitim-test satır-örtüşme rakamı \\%0'dır, yapısal olarak garanti edilmiş ve bölmeden sonra doğrulanmıştır",
 "Bölmeden sonra örtüşmeyi ölç ve açıkla",
 "Yinelenenleri bölmeden önce kaldırmak, sonradan örtüşmeyi ölçmekten kesin biçimde daha güçlü bir garantidir",
 "örtüşme-doğrulama tablosu"),
]

p(r"""\begin{table*}[!t]
\centering
\caption{Karar Kaydı}
\label{tab:appendixa}
\footnotesize
\sloppy
\renewcommand{\arraystretch}{0.95}
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{@{}p{1.7cm}p{4.75cm}p{3.0cm}p{5.75cm}p{1.5cm}@{}}
\toprule
Aşama & Karar & Değerlendirilen alternatif & Gerekçe & Kanıt \\
\midrule""")
for stage, decision, alt, just, ev in appendix_rows:
    p(stage + " & " + decision + " & " + alt + " & " + just + " & " + ev + r" \\")
    p(r"\addlinespace")
p(r"""\bottomrule
\end{tabular}
\end{table*}
""")

p(r"\end{document}")

with open(OUT_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(W) + "\n")
print("wrote", OUT_PATH, "(%d lines)" % len(W))

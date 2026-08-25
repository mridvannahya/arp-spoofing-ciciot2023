"""
IEEE-uyumlu KESIN gorsel stili (Faz 6, prompt.md Bolum 6.1'in BIREBIR
uygulanmasi). Onceki plot_style.py (Turkce, ekran-onizleme odakli) ile
KARISTIRILMAMALI -- bu modul SADECE results/figures_ieee/ altina giden,
makaleye DOGRUDAN girecek TUM sekiller icin kullanilir.

Kurallar (prompt.md 6.1):
 - 600 DPI, Times New Roman (yoksa DejaVu Serif), STIX matematik fontu
 - Tek sutun 3.5in (88mm), cift sutun 7.16in (181mm) -- BASKA genislik YOK
 - pdf (vektorel) + png (600dpi) CIFTI
 - TUM metin INGILIZCE
 - Renk KORLUGUNE karsi: renge EK olarak marker/cizgi-stili/doku farki
 - Sekil ICINE baslik YOK (LaTeX caption'da olacak)
"""
import matplotlib as mpl
import matplotlib.pyplot as plt

SINGLE_COL_IN = 3.5
DOUBLE_COL_IN = 7.16

# Renk-korlugune uygun (ColorBrewer/viridis kokenli, kategorik SABIT sira)
COLOR_BENIGN = "#1b6ca8"   # koyu mavi
COLOR_ARP = "#d55e00"      # vermillion (turuncu-kirmizi, mavi-turuncu ciftinden ColorBrewer)
CLASS_COLORS = {"BENIGN": COLOR_BENIGN, "MITM-ARPSPOOFING": COLOR_ARP, 0: COLOR_BENIGN, 1: COLOR_ARP}
CLASS_LABELS_EN = {"BENIGN": "Benign", "MITM-ARPSPOOFING": "ARP Spoofing", 0: "Benign", 1: "ARP Spoofing"}

# 6-model kategorik palet (sabit sira, colorblind-safe -- Okabe-Ito palette)
MODEL_COLORS = {
    "LogisticRegression": "#999999",  # gri (zayif taban cizgisi, notr)
    "RandomForest": "#0072B2",        # mavi
    "XGBoost": "#009E73",             # yesil
    "LightGBM": "#D55E00",            # vermillion (kazanan -- one cikan renk)
    "CatBoost": "#CC79A7",            # pembemsi-mor
    "MLP": "#56B4E9",                 # acik mavi
}
MODEL_MARKERS = {
    "LogisticRegression": "s", "RandomForest": "^", "XGBoost": "D",
    "LightGBM": "o", "CatBoost": "v", "MLP": "P",
}

INK = "#111111"
GRID = "#dddddd"


def apply_ieee_style():
    mpl.rcParams.update({
        'figure.dpi': 600, 'savefig.dpi': 600,
        'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 9,
        'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
        'axes.linewidth': 0.6, 'lines.linewidth': 1.0, 'grid.linewidth': 0.4,
        'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.edgecolor': INK, 'axes.labelcolor': INK, 'text.color': INK,
        'xtick.color': INK, 'ytick.color': INK,
        'grid.color': GRID, 'axes.grid': True, 'axes.axisbelow': True,
        'figure.facecolor': 'white', 'savefig.facecolor': 'white', 'axes.facecolor': 'white',
    })


def save_both(fig, path_no_ext):
    """pdf + png ciftini AYNI ada kaydeder (uzanti HARIC)."""
    fig.savefig(f"{path_no_ext}.pdf")
    fig.savefig(f"{path_no_ext}.png", dpi=600)

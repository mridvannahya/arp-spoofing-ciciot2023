"""
Tum sekiller icin ortak stil/renk tanimlari (dataviz skill'inin renk formulune
gore: kategorik hue'lar SABIT sirayla, diverging = iki uc + notr orta nokta,
sequential = tek hue acik->koyu). Makale basili (statik PNG) oldugu icin
SADECE acik (light) yuzey kullanilir.

Kaynak: dataviz skill referans paleti (references/palette.md).
"""
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# --- Kategorik: sinif rengi HER ZAMAN sabit (Benign=slot1 mavi, ARP=slot2 turuncu) ---
COLOR_BENIGN = "#2a78d6"
COLOR_ARP = "#eb6834"
CLASS_COLORS = {"BENIGN": COLOR_BENIGN, "MITM-ARPSPOOFING": COLOR_ARP, 0: COLOR_BENIGN, 1: COLOR_ARP}
CLASS_LABELS = {"BENIGN": "Benign", "MITM-ARPSPOOFING": "ARP Spoofing", 0: "Benign", 1: "ARP Spoofing"}

# --- Diverging (korelasyon icin): mavi <-> kirmizi, notr gri orta nokta ---
DIVERGING_CMAP = LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#2a78d6", "#f0efec", "#e34948"], N=256
)

# --- Sequential (tek hue mavi, MI/onem siralamalari icin) ---
SEQUENTIAL_BLUE = "#2a78d6"

# --- Kroma / ink ---
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"
SURFACE = "#fcfcfb"


def apply_style():
    """IEEE-uyumlu stil: Times New Roman, >=600 DPI, TUM metin INGILIZCE
    olmalidir (script-seviyesinde saglanir, burada sadece tipografi/DPI)."""
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": BASELINE,
        "axes.labelcolor": INK_PRIMARY,
        "axes.titlecolor": INK_PRIMARY,
        "text.color": INK_PRIMARY,
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "grid.color": GRIDLINE,
        "grid.linewidth": 0.6,
        "axes.grid": True,
        "axes.axisbelow": True,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",  # Times-benzeri matematik fontu
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "legend.fontsize": 9.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "savefig.facecolor": SURFACE,
        "savefig.dpi": 600,
        "figure.dpi": 150,  # ekran/preview icin; savefig.dpi ayri kontrol eder
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

"""
Faz 1 - Adim 2: Veri denetimi ve Kesifsel Analiz (EDA).

KAPSAM KARARI (bkz. Altin Kural #3 - test setine dokunma):
Asagidaki analizlerden ANCAK "sizinti taramasi" (split'ler arasi tam-satir
ornekleri) her uc split'i de okur -- ama bu SADECE bir veri butunlugu
kontroludur, hicbir ozellik/model karari bu adimdan ETKILENMEZ. Ayirt edici
guc (Cliff's delta, MI), artefakt orani, korelasyon ve TUM gorsellestirmeler
SADECE train.csv uzerinde hesaplanir. validation.csv ve test.csv bu script
icinde sadece split-ozet tablosu (sinif dagilimi) ve sizinti kontrolu icin
kullanilir; icerikleri baska hicbir sekilde incelenmez.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_style import apply_style, CLASS_COLORS, CLASS_LABELS, DIVERGING_CMAP, SEQUENTIAL_BLUE, INK_MUTED

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
TABLES_DIR = ROOT / "results" / "tables"
FIGURES_DIR = ROOT / "results" / "figures"
TABLES_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
apply_style()

LABEL_COL = "multiclass_label"
BIN_COL = "binary_label"
RANDOM_STATE = 42

# --- Yukleme ---
print("Veri yukleniyor...")
t0 = time.time()
train = pd.read_csv(DATA_DIR / "train.csv")
val = pd.read_csv(DATA_DIR / "validation.csv")
test = pd.read_csv(DATA_DIR / "test.csv")
print(f"  train={len(train):,}  val={len(val):,}  test={len(test):,}  ({time.time()-t0:.1f}s)")

FEATURE_COLS = [c for c in train.columns if c not in (LABEL_COL, BIN_COL)]
assert len(FEATURE_COLS) == 39, f"Beklenen 39 oznitelik, bulunan {len(FEATURE_COLS)}"

X_train = train[FEATURE_COLS]
y_train = train[BIN_COL].values
y_train_lbl = train[LABEL_COL]

# =====================================================================
# 1) OZNITELIK KUNYESI
# =====================================================================
print("\n[1/6] Oznitelik kunyesi hesaplaniyor...")
profile_rows = []
n = len(X_train)
for col in FEATURE_COLS:
    s = X_train[col]
    n_inf = int(np.isinf(s.values).sum())
    n_missing = int(s.isna().sum())
    finite = s.replace([np.inf, -np.inf], np.nan).dropna()
    profile_rows.append({
        "oznitelik": col,
        "dtype": str(s.dtype),
        "min": finite.min(),
        "medyan": finite.median(),
        "maks": finite.max(),
        "ortalama": finite.mean(),
        "std": finite.std(),
        "sifir_orani": round(float((s == 0).mean()), 4),
        "tekil_deger_sayisi": int(s.nunique()),
        "eksik": n_missing,
        "sonsuz": n_inf,
    })
profile_df = pd.DataFrame(profile_rows)
profile_df.to_csv(TABLES_DIR / "phase1_feature_profile.csv", index=False)
print(profile_df[["oznitelik", "min", "medyan", "maks", "sifir_orani", "tekil_deger_sayisi"]].to_string(index=False))

# =====================================================================
# 2) ARTEFAKT TARAMASI
# =====================================================================
print("\n[2/6] Artefakt taramasi...")
artefact_rows = []
for col in FEATURE_COLS:
    s = X_train[col]
    nuniq = s.nunique()
    vc = s.value_counts(normalize=True)
    top_val = vc.index[0]
    top_ratio = float(vc.iloc[0])
    near_constant = (nuniq < 5) or (top_ratio > 0.95)
    if near_constant:
        # sinif-bazinda top_val orani
        ratio_benign = float((X_train.loc[y_train == 0, col] == top_val).mean())
        ratio_arp = float((X_train.loc[y_train == 1, col] == top_val).mean())
        artefact_rows.append({
            "oznitelik": col,
            "tekil_deger_sayisi": int(nuniq),
            "baskin_deger": top_val,
            "baskin_deger_orani_genel": round(top_ratio, 4),
            "baskin_deger_orani_benign": round(ratio_benign, 4),
            "baskin_deger_orani_arp": round(ratio_arp, 4),
            "sinif_bagimsiz_mi": abs(ratio_benign - ratio_arp) < 0.02,
        })
artefact_df = pd.DataFrame(artefact_rows)
artefact_df.to_csv(TABLES_DIR / "phase1_artefact_scan.csv", index=False)
print(f"  {len(artefact_df)} adet sabit/neredeyse-sabit oznitelik bulundu.")
if len(artefact_df):
    print(artefact_df.to_string(index=False))

# --- IAT bimodal yapi kontrolu (onceki calismada bulunmustu, bu veri setinde tekrarla) ---
iat = X_train["IAT"]
iat_desc = iat.describe()
# Genis bir "buyuk deger" bandini otomatik tespit et: histogramda iki tepe var mi?
iat_median = iat.median()
big_iat_mask = iat > iat.quantile(0.5) * 1000 if iat_median > 0 else iat > 1e6
big_ratio_benign = float(big_iat_mask[y_train == 0].mean())
big_ratio_arp = float(big_iat_mask[y_train == 1].mean())
iat_bimodal_note = pd.Series({
    "iat_min": iat.min(), "iat_medyan": iat.median(), "iat_maks": iat.max(),
    "buyuk_iat_esik": float(iat.quantile(0.5) * 1000 if iat_median > 0 else 1e6),
    "buyuk_iat_orani_benign": round(big_ratio_benign, 4),
    "buyuk_iat_orani_arp": round(big_ratio_arp, 4),
})
iat_bimodal_note.to_csv(TABLES_DIR / "phase1_iat_bimodal_check.csv", header=["deger"])
print("\nIAT bimodal kontrolu:\n", iat_bimodal_note)

# =====================================================================
# 3) SIZINTI TARAMASI
# =====================================================================
print("\n[3/6] Sizinti taramasi...")

def row_hashes(df):
    return pd.util.hash_pandas_object(df[FEATURE_COLS], index=False)

h_train = set(row_hashes(train))
h_val = set(row_hashes(val))
h_test = set(row_hashes(test))
overlap_train_test = len(h_train & h_test)
overlap_train_val = len(h_train & h_val)
overlap_val_test = len(h_val & h_test)

leakage_summary = pd.Series({
    "train_test_ortusme_satir": overlap_train_test,
    "train_test_ortusme_orani_test": round(overlap_train_test / len(test), 4),
    "train_val_ortusme_satir": overlap_train_val,
    "train_val_ortusme_orani_val": round(overlap_train_val / len(val), 4),
    "val_test_ortusme_satir": overlap_val_test,
    "val_test_ortusme_orani_test": round(overlap_val_test / len(test), 4),
})
leakage_summary.to_csv(TABLES_DIR / "phase1_leakage_row_overlap.csv", header=["deger"])
print(leakage_summary)

# Tek-oznitelik AUC taramasi (SADECE train uzerinde, y_train ile)
auc_rows = []
for col in FEATURE_COLS:
    vals = X_train[col].replace([np.inf, -np.inf], np.nan).fillna(X_train[col].median())
    try:
        auc = roc_auc_score(y_train, vals)
    except Exception:
        auc = np.nan
    auc_eff = max(auc, 1 - auc) if not np.isnan(auc) else np.nan
    auc_rows.append({"oznitelik": col, "auc": round(auc, 4), "auc_yonsuz": round(auc_eff, 4)})
auc_df = pd.DataFrame(auc_rows).sort_values("auc_yonsuz", ascending=False)
auc_df.to_csv(TABLES_DIR / "phase1_single_feature_auc.csv", index=False)
suspicious_auc = auc_df[auc_df["auc_yonsuz"] > 0.99]
print(f"\n  Tek basina AUC>0.99 olan oznitelik sayisi: {len(suspicious_auc)}")
print(auc_df.head(10).to_string(index=False))

# =====================================================================
# 4) SINIF-BAZLI AYRISMA HARITASI: Cliff's delta (Mann-Whitney U uzerinden) + MI
# =====================================================================
print("\n[4/6] Cliff's delta + Mutual Information hesaplaniyor...")
benign_mask = y_train == 0
arp_mask = y_train == 1
n_benign = int(benign_mask.sum())
n_arp = int(arp_mask.sum())

delta_rows = []
for col in FEATURE_COLS:
    a = X_train.loc[benign_mask, col].replace([np.inf, -np.inf], np.nan).dropna().values
    b = X_train.loc[arp_mask, col].replace([np.inf, -np.inf], np.nan).dropna().values
    # Cliff's delta = 2*U/(n1*n2) - 1  (U: Mann-Whitney U istatistigi, a grubu referans)
    u_stat, _ = stats.mannwhitneyu(a, b, alternative="two-sided")
    cliffs_delta = 2 * u_stat / (len(a) * len(b)) - 1
    delta_rows.append({"oznitelik": col, "cliffs_delta": round(float(cliffs_delta), 4)})
delta_df = pd.DataFrame(delta_rows)

print("  Mutual information hesaplaniyor (biraz surebilir)...")
X_mi = X_train.replace([np.inf, -np.inf], np.nan).fillna(X_train.median())
mi = mutual_info_classif(X_mi, y_train, random_state=RANDOM_STATE, n_neighbors=3)
mi_df = pd.DataFrame({"oznitelik": FEATURE_COLS, "mutual_information": mi})

ayrisma_df = delta_df.merge(mi_df, on="oznitelik")
ayrisma_df["abs_cliffs_delta"] = ayrisma_df["cliffs_delta"].abs()
ayrisma_df = ayrisma_df.sort_values("abs_cliffs_delta", ascending=False).reset_index(drop=True)
ayrisma_df.to_csv(TABLES_DIR / "phase1_class_separation_map.csv", index=False)
print(ayrisma_df.drop(columns="abs_cliffs_delta").to_string(index=False))

# =====================================================================
# 5) KORELASYON / COKLU-DOGRUSALLIK (Spearman)
# =====================================================================
print("\n[5/6] Spearman korelasyon matrisi hesaplaniyor...")
spearman_corr = X_train.replace([np.inf, -np.inf], np.nan).fillna(X_train.median()).corr(method="spearman")
spearman_corr.to_csv(TABLES_DIR / "phase1_spearman_correlation.csv")

# Yuksek korelasyonlu ciftler (|rho|>0.9, kendisiyle haric)
pairs = []
cols = spearman_corr.columns
for i in range(len(cols)):
    for j in range(i + 1, len(cols)):
        rho = spearman_corr.iloc[i, j]
        if abs(rho) > 0.9:
            pairs.append({"oznitelik_1": cols[i], "oznitelik_2": cols[j], "spearman_rho": round(float(rho), 4)})
high_corr_df = pd.DataFrame(pairs).sort_values("spearman_rho", ascending=False, key=abs) if pairs else pd.DataFrame(columns=["oznitelik_1", "oznitelik_2", "spearman_rho"])
high_corr_df.to_csv(TABLES_DIR / "phase1_high_correlation_pairs.csv", index=False)
print(f"  |rho|>0.9 olan cift sayisi: {len(high_corr_df)}")
if len(high_corr_df):
    print(high_corr_df.to_string(index=False))

# =====================================================================
# 6) GORSELLER
# =====================================================================
print("\n[6/6] Gorseller uretiliyor...")

# --- Sekil 1: sinif dagilimi (3 split) ---
fig, ax = plt.subplots(figsize=(6, 4))
split_names = ["train", "validation", "test"]
split_dfs = [train, val, test]
x = np.arange(len(split_names))
width = 0.35
benign_counts = [int((d[BIN_COL] == 0).sum()) for d in split_dfs]
arp_counts = [int((d[BIN_COL] == 1).sum()) for d in split_dfs]
ax.bar(x - width / 2, benign_counts, width, label="Benign", color=CLASS_COLORS[0])
ax.bar(x + width / 2, arp_counts, width, label="ARP Spoofing", color=CLASS_COLORS[1])
ax.set_xticks(x)
ax.set_xticklabels(split_names)
ax.set_ylabel("Row count")
ax.set_title("Class distribution by split")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(FIGURES_DIR / "phase1_01_class_distribution.png")
plt.close(fig)

# --- Sekil 2: en ayirt edici 10 ozniteligin sinif-bazli dagilimi (boxplot, train) ---
top10 = ayrisma_df.head(10)["oznitelik"].tolist()
fig, axes = plt.subplots(2, 5, figsize=(18, 7))
for ax, col in zip(axes.flat, top10):
    data_b = X_train.loc[benign_mask, col].replace([np.inf, -np.inf], np.nan).dropna()
    data_a = X_train.loc[arp_mask, col].replace([np.inf, -np.inf], np.nan).dropna()
    # asiri aykiri degerler gorseli ezmesin diye 1-99 percentile ile kirp
    lo = min(data_b.quantile(0.01), data_a.quantile(0.01))
    hi = max(data_b.quantile(0.99), data_a.quantile(0.99))
    bp = ax.boxplot([data_b.clip(lo, hi), data_a.clip(lo, hi)], tick_labels=["Benign", "ARP"],
                     patch_artist=True, showfliers=False, widths=0.6)
    for patch, color in zip(bp["boxes"], [CLASS_COLORS[0], CLASS_COLORS[1]]):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    ax.set_title(col, fontsize=9)
    ax.tick_params(labelsize=8)
fig.suptitle("Top 10 most discriminative features — class-wise distribution (train, 1st-99th pctl clipped)")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "phase1_02_top10_discriminative_features.png")
plt.close(fig)

# --- Sekil 3: korelasyon isi haritasi ---
fig, ax = plt.subplots(figsize=(12, 10))
im = ax.imshow(spearman_corr.values, cmap=DIVERGING_CMAP, vmin=-1, vmax=1)
ax.set_xticks(range(len(cols)))
ax.set_yticks(range(len(cols)))
ax.set_xticklabels(cols, rotation=90, fontsize=7)
ax.set_yticklabels(cols, fontsize=7)
ax.set_title("Spearman correlation matrix (train, 39 features)")
cbar = fig.colorbar(im, ax=ax, fraction=0.04)
cbar.set_label("Spearman ρ")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "phase1_03_correlation_heatmap.png")
plt.close(fig)

# --- Sekil 4: supheli ozniteliklerin histogramlari (artefakt + IAT) ---
suspicious_cols = artefact_df["oznitelik"].tolist()[:8] if len(artefact_df) else []
if "IAT" not in suspicious_cols:
    suspicious_cols = (["IAT"] + suspicious_cols)[:8]
n_sus = len(suspicious_cols)
if n_sus:
    ncols_grid = min(4, n_sus)
    nrows_grid = int(np.ceil(n_sus / ncols_grid))
    fig, axes = plt.subplots(nrows_grid, ncols_grid, figsize=(5 * ncols_grid, 4 * nrows_grid))
    axes = np.atleast_1d(axes).flatten()
    for ax, col in zip(axes, suspicious_cols):
        b = X_train.loc[benign_mask, col].replace([np.inf, -np.inf], np.nan).dropna()
        a = X_train.loc[arp_mask, col].replace([np.inf, -np.inf], np.nan).dropna()
        combined = pd.concat([b, a])
        # Asiri sag-carpik sureklit degiskenler (IAT, Rate gibi) dogrusal
        # olcekte histogramda gorunmez hale gelir -> log-olcek bin kullan.
        positive = combined[combined > 0]
        use_log = len(positive) > 0 and (positive.max() / positive.median()) > 100
        if use_log:
            lo = max(positive.min(), 1e-12)
            bins = np.logspace(np.log10(lo), np.log10(positive.max()), 50)
            ax.hist(b[b > 0], bins=bins, alpha=0.6, label="Benign", color=CLASS_COLORS[0], density=True)
            ax.hist(a[a > 0], bins=bins, alpha=0.6, label="ARP", color=CLASS_COLORS[1], density=True)
            ax.set_xscale("log")
            ax.set_title(f"{col} (log scale)", fontsize=9)
        else:
            ax.hist(b, bins=50, alpha=0.6, label="Benign", color=CLASS_COLORS[0], density=True)
            ax.hist(a, bins=50, alpha=0.6, label="ARP", color=CLASS_COLORS[1], density=True)
            ax.set_title(col, fontsize=9)
        ax.legend(fontsize=7, frameon=False)
    for ax in axes[n_sus:]:
        ax.axis("off")
    fig.suptitle("Class-wise histograms of suspicious/artifact features (train)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "phase1_04_suspicious_feature_histograms.png")
    plt.close(fig)

print("\nTAMAMLANDI. Tablolar -> results/tables/phase1_*, Sekiller -> results/figures/phase1_*")

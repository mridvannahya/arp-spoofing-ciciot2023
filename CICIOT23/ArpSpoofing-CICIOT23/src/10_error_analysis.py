"""
Faz 2.3 (Faz 5'in DUZELTILMIS hali) -- Hata Analizi. LightGBM'in TUM
validation tahminleri TP/TN/FN/FP olarak gruplanir; SHAP siralamasindaki en
onemli 5 ozniteligin HAM (ters olcekli, RobustScaler.inverse_transform ile)
degerleri bu 4 grup arasinda karsilastirilir.

NEDEN SADECE MEDYAN YETERSIZ (duzeltmenin gerekcesi): `Min` ozniteliginin
TP/FN/TN/FP medyanlarinin DORDU DE 66.0 -- yani medyana bakan biri "Min'in
hata turleri arasinda hicbir farki yok" sonucuna varir. Ama medyan TEK BIR
sira istatistigidir (dagilimin %50 noktasi); eger `Min` degerleri COGUNLUKLA
ayni sabit degerde yigilmis (kirpilmis/donanim-sinirli bir olcum) ve farkin
tamami dagilimin KUYRUKLARINDA (aykiri degerlerde) yasiyorsa, medyan bu farki
GOREMEZ. `HTTP` icin de ayni sorun var (4 grubun medyani da 0.0 -- HTTP
buyuk cogunlukla 0/1 ikili bir bayrak, medyan bilgi tasimiyor). Bu yuzden
iki EK, DAGILIM-BUTUNSEL yontem eklendi:

1) CLIFF'S DELTA (delta, parametrik-olmayan etki buyuklugu)
   Matematik: iki grup X (n1 eleman) ve Y (n2 eleman) icin
       delta = ( #{(i,j): x_i > y_j} - #{(i,j): x_i < y_j} ) / (n1 * n2)
   Yani X'ten rastgele bir deger, Y'den rastgele bir degerden KAC ORANLA
   BUYUK EKSI KAC ORANLA KUCUK -- [-1, +1] araliginda, olcek-bagimsiz bir
   "P(X>Y) - P(X<Y)" istatistigidir. delta=0 -> dagilimlar TAMAMEN OVERLAP;
   delta=+1 -> X'in HER degeri Y'nin HER degerinden buyuk (tam ayristirma).
   HESAPLAMA: n1*n2 ciftini tek tek saymak (orn. FN=5070, TN=156059 icin
   ~791 milyon cift) pratik degil; Mann-Whitney U istatistigi TAM OLARAK
   "#{x_i>y_j} + 0.5*#{x_i=y_j}" oldugundan (siralama-tabanli, O(n log n)),
   delta = 2*U/(n1*n2) - 1 esitligiyle scipy.stats.mannwhitneyu uzerinden
   verimli hesaplanir. Yorum esigi (Romano ve ark. 2006, yaygin kullanilan
   kural): |delta|<0.147 ihmal edilebilir, <0.33 kucuk, <0.474 orta, >=0.474
   buyuk.
   NEDEN medyan yerine/yaninda BU: medyan TEK noktayi karsilastirir, delta
   TUM dagilimlarin BAGIL SIRALAMASINI karsilastirir -- kuyruktaki (aykiri
   degerlerdeki) sistematik bir kaymayi da yakalar.

2) WASSERSTEIN-1 MESAFESI (W1, "toprak tasima" / earth mover's distance)
   Matematik (1-boyutlu ozel durum): X ve Y'nin kumulatif dagilim
   fonksiyonlari F_X, F_Y olmak uzere
       W1(X,Y) = INTEGRAL_{-inf}^{+inf} |F_X(t) - F_Y(t)| dt
   Esdeger, sezgisel tanim: X dagilimini Y dagilimina donusturmek icin
   tasinmasi gereken "kutle x mesafe" toplaminin MINIMUMU. scipy.stats.
   wasserstein_distance, farkli orneklem buyuklukleri icin de (n1 != n2)
   sirali orneklerin ters-CDF (quantile) farkinin integrali olarak DOGRU
   hesaplar.
   NEDEN delta YETMEZ: delta olcek-bagimsiz bir SIRALAMA istatistigidir --
   "X, Y'den sistematik olarak buyuk mu" sorusuna cevap verir ama NE KADAR
   buyuk oldugunu (ozgun birimde, orn. TTL biriminde kac saniye/hop farki)
   SOYLEMEZ. W1 ozgun birimde bir MESAFEDIR; delta ile BIRLIKTE kullanildiginda
   "fark var mi (delta) + fark ne kadar buyuk (W1, ozgun birimde)" sorularinin
   IKISI DE cevaplanir. Ayrica capraz-oznitelik kiyasi icin W1, o ozniteligin
   TUM validation setindeki IQR'sine bolunerek NORMALIZE edilir (aksi halde
   orn. `IAT` (saniye, kucuk sayilar) ile `Max` (bayt, buyuk sayilar) W1
   degerleri dogrudan kiyaslanamaz).

KARSILASTIRMA CIFTLERI: "sinirda akis" hipotezini (decisions.md satir 40:
"yanlis siniflandirilan akislar TTL acisindan KARSI sinifa benziyor") DIREKT
test etmek icin 4 cift raporlanir: FN-vs-TN (kacirilan saldiri, doğru-benign'e
mi benziyor?), FN-vs-TP (kacirilan saldiri, doğru-yakalanan saldiridan NE
KADAR farkli?), FP-vs-TP (yanlis alarm, doğru-saldiriya mi benziyor?),
FP-vs-TN (yanlis alarm, doğru-benign'den NE KADAR farkli?).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from scipy.stats import mannwhitneyu, wasserstein_distance

from pipeline import load_splits, DEFAULT_THRESHOLD

ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = ROOT / "results" / "tables"
FIGURES_DIR = ROOT / "results" / "figures"
MODELS_DIR = ROOT / "results" / "models"


def main():
    model = joblib.load(MODELS_DIR / "LightGBM.joblib")
    scaler = joblib.load(MODELS_DIR / "robust_scaler.joblib")
    comp = pd.read_csv(TABLES_DIR / "phase4_model_comparison.csv")
    lgbm_threshold = comp.loc[comp["model"] == "LightGBM", "esik"].values[0]

    train, val, test, feature_cols = load_splits()
    y_val = val["binary_label"].values
    val_scaled = pd.DataFrame(scaler.transform(val[feature_cols]), columns=feature_cols, index=val.index)

    proba = model.predict_proba(val_scaled)[:, 1]
    pred = (proba >= lgbm_threshold).astype(int)

    group = np.where((y_val == 1) & (pred == 1), "TP",
             np.where((y_val == 0) & (pred == 0), "TN",
             np.where((y_val == 1) & (pred == 0), "FN", "FP")))
    print("Grup sayilari:", pd.Series(group).value_counts().to_dict())

    shap_importance = pd.read_csv(TABLES_DIR / "phase5_shap_importance.csv")
    top5 = shap_importance["oznitelik"].head(5).tolist()
    print(f"En onemli 5 SHAP ozniteligi: {top5}")

    # HAM (ters-olcekli) degerler icin: val_scaled -> inverse_transform
    val_raw_reconstructed = pd.DataFrame(
        scaler.inverse_transform(val_scaled[feature_cols]), columns=feature_cols, index=val.index
    )

    rows = []
    for feat in top5:
        row = {"oznitelik": feat}
        for g in ["TP", "FN", "TN", "FP"]:
            mask = group == g
            row[f"medyan_{g}"] = float(val_raw_reconstructed.loc[mask, feat].median())
        rows.append(row)
    error_df = pd.DataFrame(rows)
    error_df.to_csv(TABLES_DIR / "phase5_error_analysis.csv", index=False)
    print(error_df.to_string(index=False))

    # =========================================================================
    # Faz 2.3 EKI: Cliff's delta + Wasserstein-1 (medyanin gormedigini gorur)
    # =========================================================================
    def cliffs_delta(x, y):
        """delta = 2*U/(n1*n2) - 1  (U: Mann-Whitney U, x grubu icin)."""
        n1, n2 = len(x), len(y)
        if n1 == 0 or n2 == 0:
            return np.nan
        try:
            u_stat, _ = mannwhitneyu(x, y, alternative="two-sided")
        except ValueError:  # tum degerler ozdes (sifir varyans) -- U tanimsiz
            return 0.0
        return float(2 * u_stat / (n1 * n2) - 1)

    def delta_yorum(d):
        ad = abs(d)
        if ad < 0.147:
            return "ihmal edilebilir"
        if ad < 0.33:
            return "kucuk"
        if ad < 0.474:
            return "orta"
        return "buyuk"

    PAIRS = [("FN", "TN"), ("FN", "TP"), ("FP", "TP"), ("FP", "TN")]
    dist_rows = []
    for feat in top5:
        feat_full = val_raw_reconstructed[feat].values
        iqr = np.percentile(feat_full, 75) - np.percentile(feat_full, 25)
        iqr_safe = iqr if iqr > 1e-12 else (feat_full.max() - feat_full.min() + 1e-12)
        for g1, g2 in PAIRS:
            x = val_raw_reconstructed.loc[group == g1, feat].values
            y = val_raw_reconstructed.loc[group == g2, feat].values
            d = cliffs_delta(x, y)
            w1 = float(wasserstein_distance(x, y))
            dist_rows.append({
                "oznitelik": feat, "karsilastirma": f"{g1} vs {g2}",
                "n1": len(x), "n2": len(y),
                "medyan_1": float(np.median(x)), "medyan_2": float(np.median(y)),
                "cliffs_delta": round(d, 4), "delta_yorum": delta_yorum(d),
                "wasserstein_1": round(w1, 6), "wasserstein_1_norm_iqr": round(w1 / iqr_safe, 4),
            })
    dist_df = pd.DataFrame(dist_rows)
    dist_df.to_csv(TABLES_DIR / "phase2_3_error_analysis_delta_wasserstein.csv", index=False)
    print("\n=== CLIFF'S DELTA + WASSERSTEIN-1 (medyanin gormedigini gorur) ===")
    print(dist_df.to_string(index=False))

    print("\n--- YORUM: medyani UYUMSUZ (identik) gorunen ama delta/W1'de FARK CIKAN ozniteliklikler ---")
    for feat in top5:
        feat_medians = error_df.loc[error_df.oznitelik == feat, ["medyan_TP", "medyan_FN", "medyan_TN", "medyan_FP"]].values[0]
        medians_identical = np.ptp(feat_medians) < 1e-9
        feat_rows = dist_df[dist_df.oznitelik == feat]
        max_delta = feat_rows["cliffs_delta"].abs().max()
        if medians_identical and max_delta > 0.147:
            worst = feat_rows.loc[feat_rows["cliffs_delta"].abs().idxmax()]
            print(f"  {feat}: 4 grubun medyani BIREBIR AYNI ({feat_medians[0]}), ama {worst.karsilastirma} "
                  f"karsilastirmasinda delta={worst.cliffs_delta:+.4f} ({worst.delta_yorum}), W1={worst.wasserstein_1:.4f} "
                  f"-- MEDYAN BU FARKI GIZLEMIS.")
        elif medians_identical:
            print(f"  {feat}: 4 grubun medyani ayni VE delta/W1 de kucuk -- gercekten ayirt edici degil (medyan bu kez YANILTMIYOR).")

    # Gorseller: top5 ozniteligin grup-bazli box plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plot_style import apply_style
    apply_style()

    fig, axes = plt.subplots(1, 5, figsize=(22, 4.5))
    group_colors = {"TP": "#2a78d6", "FN": "#e34948", "TN": "#1baf7a", "FP": "#eda100"}
    for ax, feat in zip(axes, top5):
        data = [val_raw_reconstructed.loc[group == g, feat].clip(
            val_raw_reconstructed[feat].quantile(0.01), val_raw_reconstructed[feat].quantile(0.99)
        ) for g in ["TP", "FN", "TN", "FP"]]
        bp = ax.boxplot(data, tick_labels=["TP", "FN", "TN", "FP"], patch_artist=True, showfliers=False)
        for patch, g in zip(bp["boxes"], ["TP", "FN", "TN", "FP"]):
            patch.set_facecolor(group_colors[g])
            patch.set_alpha(0.75)
        ax.set_title(feat, fontsize=10)
    fig.suptitle("Error analysis: top-5 SHAP features across TP/FN/TN/FP groups (1st-99th pctl clipped)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "phase5_03_error_analysis_boxplots.png")
    plt.close(fig)

    n_fn = int((group == "FN").sum())
    n_fp = int((group == "FP").sum())
    print(f"\nFN (kaçırılan ARP): {n_fn}  FP (yanlış alarm): {n_fp}")
    pd.Series({"n_fn": n_fn, "n_fp": n_fp, "n_tp": int((group=='TP').sum()), "n_tn": int((group=='TN').sum())}).to_csv(
        TABLES_DIR / "phase5_error_counts.csv", header=["deger"]
    )

    print("\nTAMAMLANDI.")


if __name__ == "__main__":
    main()

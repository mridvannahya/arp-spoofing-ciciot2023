"""
Faz 2.1 -- Test setinde BOOTSTRAP GUVEN ARALIGI (ONCELIKLI, tek basina calisir).

GEREKCE (matematik Faz 4'te ayrintili yazilacak, burada kisa ozet): 5-katli CV
std'si EGITIM surecinin (farkli fold'larda farkli veriyle egitilen modelin)
VARYANSINI olcer -- bu, "test setinde F1 farki gercek mi, orneklem gurultusu
mu" sorusuna CEVAP VERMEZ. Bootstrap, TEK bir sabit modelin (egitimi zaten
bitmis, degismeyen) test setindeki degerlendirme BELIRSIZLIGINI olcer: test
setinin kendisi de N=201.865 satirlik bir ORNEKLEMDIR (populasyonun tamami
degil); ayni modeli FARKLI bir test orneklemi ile degerlendirseydik F1 ne
kadar DEGISIRDI sorusuna, test setini KENDI icinden yerine-koyarak (with
replacement) yeniden orneklemek suretiyle ampirik bir cevap verir.

YONTEM:
 1. Her model icin (ONCEDEN egitilmis, ONCEDEN validation'da bulunan sabit
    esikle) test.csv'de tahmin uretilir (TEK sefer -- 1000 bootstrap
    tekrarinin HER birinde modeli YENIDEN EGITMIYORUZ, sadece test
    tahminlerini yeniden orneklüyoruz -- hesaplama acisindan da doğru
    yontem budur, cunku model zaten SABIT).
 2. b=1..1000 icin: test satirlarindan (0..N-1) YERINE KOYARAK N tane indeks
    cekilir (AYNI indeks seti TUM modeller icin kullanilir -- bu, model
    ciftleri arasi ESLESTIRILMIS/PAIRED bir karsilastirma saglar, cunku her
    b'de TUM modeller AYNI "sanal test seti"nde degerlendirilir).
 3. Her model icin bu indekslerle F1_b hesaplanir -> 1000 sayilik bir
    dagilim. %2.5 ve %97.5 yuzdelikleri -> %95 GA.
 4. Kazanan-ikinci farki icin: HER b'de iki modelin F1_b farki hesaplanir
    (F1_A_b - F1_B_b) -> 1000 sayilik bir FARK dagilimi -> bu dagilimin
    %2.5/%97.5 yuzdelikleri farkin %95 GA'sidir. Bu GA SIFIRI iceriyorsa
    fark %95 guvenle AYIRT EDILEMEZ (bu bir HIPOTEZ TESTI degil, bir GUVEN
    ARALIGIDIR -- Altin Kural #4 ihlal edilmez).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import f1_score, confusion_matrix

from pipeline import load_splits, RANDOM_STATE

ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = ROOT / "results" / "tables"
FIGURES_DIR = ROOT / "results" / "figures"
MODELS_DIR = ROOT / "results" / "models"

N_BOOTSTRAP = 1000
MODEL_NAMES = ["LogisticRegression", "RandomForest", "XGBoost", "LightGBM", "CatBoost", "MLP"]


def main():
    print("=== FAZ 2.1: TEST SETINDE BOOTSTRAP GUVEN ARALIGI ===\n")
    print("(Test setine bu script ile erisiliyor -- kullanicinin acik talimatiyla,")
    print(" erken risk-degerlendirmesi icin. Bu, standart 'Faz 3'te tek dokunus'")
    print(" kuralinin kullanici tarafindan ONAYLANMIS bir istisnasidir.)\n")

    scaler = joblib.load(MODELS_DIR / "robust_scaler.joblib")
    comp = pd.read_csv(TABLES_DIR / "phase4_model_comparison.csv")
    train, val, test, feature_cols = load_splits()
    y_test = test["binary_label"].values
    test_scaled = pd.DataFrame(scaler.transform(test[feature_cols]), columns=feature_cols, index=test.index)
    n = len(y_test)
    print(f"Test seti boyutu: {n:,} satir\n")

    # --- 1) Her model icin test tahmini (TEK sefer) ---
    preds = {}
    point_f1 = {}
    for name in MODEL_NAMES:
        model = joblib.load(MODELS_DIR / f"{name}.joblib")
        threshold = comp.loc[comp["model"] == name, "esik"].values[0]
        proba = model.predict_proba(test_scaled)[:, 1]
        pred = (proba >= threshold).astype(int)
        preds[name] = pred
        point_f1[name] = f1_score(y_test, pred)
        print(f"  {name}: nokta-tahmini F1={point_f1[name]:.4f} (esik={threshold})")

    # --- 2) Bootstrap: AYNI indeksler TUM modeller icin (eslestirilmis) ---
    print(f"\n{N_BOOTSTRAP} bootstrap yeniden orneklemesi calistiriliyor...")
    rng = np.random.RandomState(RANDOM_STATE)
    boot_f1 = {name: np.empty(N_BOOTSTRAP) for name in MODEL_NAMES}

    for b in range(N_BOOTSTRAP):
        idx = rng.randint(0, n, size=n)  # yerine koyarak orneklem
        y_b = y_test[idx]
        for name in MODEL_NAMES:
            pred_b = preds[name][idx]
            # Bootstrap orneminde tek sinif kalirsa (cok nadir) F1 tanimsiz olabilir; koru
            if len(np.unique(y_b)) < 2:
                boot_f1[name][b] = np.nan
            else:
                boot_f1[name][b] = f1_score(y_b, pred_b, zero_division=0)

    # --- 3) Her model icin %95 GA ---
    ci_rows = []
    for name in MODEL_NAMES:
        vals = boot_f1[name][~np.isnan(boot_f1[name])]
        lo, hi = np.percentile(vals, [2.5, 97.5])
        ci_rows.append({
            "model": name, "f1_nokta_tahmini": round(point_f1[name], 4),
            "f1_bootstrap_ortalama": round(float(vals.mean()), 4),
            "f1_ga_alt": round(float(lo), 4), "f1_ga_ust": round(float(hi), 4),
            "ga_genisligi": round(float(hi - lo), 4),
        })
        print(f"  {name}: F1=%{point_f1[name]:.4f}  %%95 GA=[{lo:.4f}, {hi:.4f}]")

    ci_df = pd.DataFrame(ci_rows).sort_values("f1_nokta_tahmini", ascending=False)
    ci_df.to_csv(TABLES_DIR / "phase2_1_bootstrap_ci_per_model.csv", index=False)
    print("\n", ci_df.to_string(index=False))

    # --- 4) Eslestirilmis fark GA'si (TUM ciftler) ---
    print("\n=== ESLESTIRILMIS FARK GUVEN ARALIKLARI (tum model ciftleri) ===")
    pair_rows = []
    for i, a in enumerate(MODEL_NAMES):
        for j, b_name in enumerate(MODEL_NAMES):
            if i >= j:
                continue
            diff = boot_f1[a] - boot_f1[b_name]
            diff = diff[~np.isnan(diff)]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            excludes_zero = (lo > 0) or (hi < 0)
            pair_rows.append({
                "model_A": a, "model_B": b_name,
                "fark_nokta_tahmini": round(point_f1[a] - point_f1[b_name], 4),
                "fark_ga_alt": round(float(lo), 4), "fark_ga_ust": round(float(hi), 4),
                "sifiri_disliyor_mu": excludes_zero,
            })
    pair_df = pd.DataFrame(pair_rows).sort_values("fark_nokta_tahmini", ascending=False)
    pair_df.to_csv(TABLES_DIR / "phase2_1_bootstrap_ci_pairwise.csv", index=False)
    print(pair_df.to_string(index=False))

    # --- Kazanan vs ikinci (LightGBM vs XGBoost) ozel vurgu ---
    print("\n=== KRITIK SORU: KAZANAN (LightGBM) GERCEKTEN 'EN IYI' Mİ? ===")
    winner, runner_up = "LightGBM", "XGBoost"
    row = pair_df[((pair_df.model_A == winner) & (pair_df.model_B == runner_up)) |
                  ((pair_df.model_A == runner_up) & (pair_df.model_B == winner))].iloc[0]
    sign = 1 if row["model_A"] == winner else -1
    diff_lo, diff_hi = sign * row["fark_ga_alt"], sign * row["fark_ga_ust"]
    if sign == -1:
        diff_lo, diff_hi = diff_hi, diff_lo  # isaret ters cevrilince GA da ters cevrilir
    excludes_zero = row["sifiri_disliyor_mu"]

    print(f"LightGBM F1={point_f1[winner]:.4f}  XGBoost F1={point_f1[runner_up]:.4f}")
    print(f"Fark (LightGBM - XGBoost) nokta tahmini: {point_f1[winner]-point_f1[runner_up]:+.4f}")
    print(f"Fark %95 GA: [{diff_lo:+.4f}, {diff_hi:+.4f}]")
    if excludes_zero:
        verdict = ("GA SIFIRI DISLIYOR -- LightGBM'in ustunlugu %95 guven duzeyinde "
                   "istatistiksel olarak AYIRT EDILEBILIR (bu bir hipotez testi degil, "
                   "bir guven araligi yorumudur).")
    else:
        verdict = ("GA SIFIRI ICERIYOR -- LightGBM ile XGBoost arasindaki fark %95 guven "
                   "duzeyinde AYIRT EDILEMIYOR. Bu durumda 'LightGBM en iyi modeldir' demek "
                   "YANLIS olur; dogru ifade: 'LightGBM F1 bakimindan en yuksek nokta "
                   "tahminini vermistir, ancak XGBoost ile farki %95 GA'da ayirt edilememektedir "
                   "-- secim ikincil kritere (egitim suresi, model boyutu, cikarim gecikmesi) "
                   "dayandirilmalidir.'")
    print(f"\nHUKUM: {verdict}")

    pd.Series({
        "winner": winner, "runner_up": runner_up,
        "diff_point": point_f1[winner] - point_f1[runner_up],
        "diff_ci_low": diff_lo, "diff_ci_high": diff_hi,
        "excludes_zero": excludes_zero, "hukum": verdict,
    }).to_csv(TABLES_DIR / "phase2_1_winner_verdict.csv", header=["deger"])

    # --- Gorsel: forest plot (F1 + %95 GA, 6 model) ---
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plot_style import apply_style
    apply_style()

    fig, ax = plt.subplots(figsize=(7, 5))
    ci_sorted = ci_df.sort_values("f1_nokta_tahmini")
    y_pos = np.arange(len(ci_sorted))
    ax.errorbar(ci_sorted["f1_nokta_tahmini"], y_pos,
                xerr=[ci_sorted["f1_nokta_tahmini"] - ci_sorted["f1_ga_alt"],
                      ci_sorted["f1_ga_ust"] - ci_sorted["f1_nokta_tahmini"]],
                fmt="o", color="#2a78d6", ecolor="#898781", capsize=4, markersize=7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(ci_sorted["model"])
    ax.set_xlabel("F1 (test, %95 bootstrap GA)")
    ax.set_title("Model F1 karşılaştırması — test seti bootstrap güven aralıkları (n=1000)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "phase2_1_bootstrap_forest_plot.png")
    plt.close(fig)

    print("\nTAMAMLANDI. DUR VE SOR (kullanıcı talimatı geregi).")


if __name__ == "__main__":
    main()

"""
Faz 2: Hipotez tabanli oznitelik muhendisligi.

ONEMLI METODOLOJIK KARAR (bkz. docs/decisions.md):
Onceki calismada kullanilan "zaman-penceresi proxy" ozniteliklari (satir sirasini
capture sirasi varsayarak rolling istatistik hesaplama) BU CALISMADA
KULLANILMAMISTIR. Nedeni ampirik olarak dogrulandi: data/raw/CIC2023_FULL_MERGED.csv
dosyasinda ardisik satirlarin multiclass_label'i NEREDEYSE HER SATIRDA degisiyor
(bkz. bu oturumdaki awk kontrolu) -- yani dosya zaten sinifa gore INTERLEAVE
edilmis/karistirilmis durumda, gercek bir capture kronolojisini yansitmiyor. Ayrica
train/val/test split'i sklearn train_test_split (shuffle=True, varsayilan) ile
yapildigindan islenmis dosyalardaki satir sirasi bir kez daha rastgelelestirildi.
Bu iki bulgu birlikte, satir-sirasi tabanli herhangi bir "zaman penceresi"
ozniteliginin ne gercek bir zamansal yakinligi temsil edecegini (anlamli bir
proxy olmayacagini) ne de guvenli olacagini (sirali/bloklu olsaydi sizinti riski
tasirdi) gosteriyor. Bu yuzden zaman-penceresi fikri tamamen TERK EDILMISTIR;
asagidaki adaylarin hepsi SATIR-ICI (tek flow-istatistigi satirinin kendi
sutunlarindan turetilen), sira-bagimsiz formullerdir.

ADAYLAR (hipotez + formul, LaTeX aciklamalari phase_2_report.md / paper.md'de):
  1. arp_isolation_score  - ARP izolasyonu (tasiyici protokol yoklugu)
  2. arp_without_dhcp     - ARP goruldugu halde DHCP gorunurlugu olmamasi
  3. size_cv              - paket boyutu degisim katsayisi (Std/AVG)
  4. ttl_deviation        - TTL'in yaygin OS varsayilanlarindan (64/128/255) sapmasi
  5. header_to_size_ratio - header uzunlugunun ortalama paket boyutuna orani
  6. size_range_ratio     - (Max-Min)/AVG, boyut araligi orani

ON-KAYITLI KABUL ESIGI (test SONUCLARINI GORMEDEN, bu script yazilirken sabitlendi):
  |Cliff's delta| >= 0.15  VE  MI >= 0.01  VE  max|Spearman(mevcut 39)| < 0.95
  VE  sifir/sabit-deger orani < 0.90
Esigi GECMEYEN aday ELENIR (ablation'a sokulmaz, ama tabloda "denendi, elendi"
olarak raporlanir -- Altin Kural #6).
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
TABLES_DIR = ROOT / "results" / "tables"
RANDOM_STATE = 42
EPS = 1e-6

LABEL_COL = "multiclass_label"
BIN_COL = "binary_label"

# --- ON-KAYITLI KABUL ESIGI (degistirilmeyecek) ---
THRESH_ABS_DELTA = 0.15
THRESH_MI = 0.01
THRESH_MAX_SPEARMAN = 0.95
THRESH_ZERO_RATIO = 0.90


def add_candidate_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    carrier_cols = ["HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH", "IRC",
                     "TCP", "UDP", "DHCP", "ICMP", "IGMP"]
    other_activity = df[carrier_cols].sum(axis=1)

    df["arp_isolation_score"] = (df["ARP"] * (1.0 - (other_activity > 0).astype(np.float32))).astype(np.float32)
    df["arp_without_dhcp"] = ((df["ARP"] > 0) & (df["DHCP"] == 0)).astype(np.int8)
    df["size_cv"] = (df["Std"] / (df["AVG"] + EPS)).astype(np.float32)
    df["ttl_deviation"] = df["Time_To_Live"].apply(
        lambda t: min(abs(t - 64), abs(t - 128), abs(t - 255))
    ).astype(np.float32)
    df["header_to_size_ratio"] = (df["Header_Length"] / (df["AVG"] + EPS)).astype(np.float32)
    df["size_range_ratio"] = ((df["Max"] - df["Min"]) / (df["AVG"] + EPS)).astype(np.float32)
    return df


CANDIDATE_COLS = [
    "arp_isolation_score", "arp_without_dhcp", "size_cv",
    "ttl_deviation", "header_to_size_ratio", "size_range_ratio",
]

HYPOTHESES = {
    "arp_isolation_score": "Mesru ARP trafigi genelde TCP/UDP/ICMP/DNS gibi tasiyici "
        "protokollerle birlikte gorulur (bir cihazin normal calismasinin parcasidir); "
        "saldirgan tarafindan enjekte edilen sahte ARP paketleri ise bagimsiz, izole "
        "flow'lar olarak gorunur (baska protokol izi tasimaz). Bu yuzden ARP + "
        "'digerlerinin yoklugu' cok carpimi Benign'de ~0, ARP'ta daha yuksek olmalidir.",
    "arp_without_dhcp": "Mesru ARP cozumlemesi genelde DHCP ile taninan bir IP havuzundan "
        "gelir; saldiri ARP etkinliginde DHCP gorunurlugu beklenmez.",
    "size_cv": "ARP paketleri (28 byte ARP + 14 byte Ethernet header = 42 byte, sabit) "
        "boyut olarak son derece homojendir; bu yuzden ARP-agirlikli flow'larda boyut "
        "degisim katsayisi (Std/AVG) benign (degisken payload'li) trafikten DUSUK olmalidir.",
    "ttl_deviation": "ARP spoofing araclarinin (arpspoof, ettercap, bettercap) calistigi "
        "saldirgan host'un TTL degeri, yaygin OS varsayilanlarindan (Linux=64, "
        "Windows=128, bazi ag cihazlari=255) FARKLI/sapmis olabilir.",
    "header_to_size_ratio": "ARP paketleri minimal ve sabit boyutlu oldugundan, header "
        "uzunlugunun ortalama paket boyutuna orani benign (degisken payload'li, dolayisiyla "
        "goreli olarak daha kucuk header payi olan) trafikten YUKSEK olmalidir.",
    "size_range_ratio": "Saf ARP-flood benzeri flow'larda paket boyutu tekduze "
        "oldugundan (Max~Min~AVG), boyut araligi orani benign trafikten DUSUK olmalidir.",
}

FORMULAS_LATEX = {
    "arp_isolation_score": r"\text{arp\_isolation\_score} = \text{ARP} \times \left(1 - \mathbb{1}\left[\sum_{p \in P} p > 0\right]\right), \quad P=\{\text{HTTP,HTTPS,DNS,Telnet,SMTP,SSH,IRC,TCP,UDP,DHCP,ICMP,IGMP}\}",
    "arp_without_dhcp": r"\text{arp\_without\_dhcp} = \mathbb{1}[\text{ARP} > 0 \land \text{DHCP} = 0]",
    "size_cv": r"\text{size\_cv} = \dfrac{\text{Std}}{\text{AVG} + \epsilon}, \quad \epsilon=10^{-6}",
    "ttl_deviation": r"\text{ttl\_deviation} = \min(|\text{TTL}-64|,\ |\text{TTL}-128|,\ |\text{TTL}-255|)",
    "header_to_size_ratio": r"\text{header\_to\_size\_ratio} = \dfrac{\text{Header\_Length}}{\text{AVG} + \epsilon}",
    "size_range_ratio": r"\text{size\_range\_ratio} = \dfrac{\text{Max} - \text{Min}}{\text{AVG} + \epsilon}",
}


def cliffs_delta(a, b):
    u_stat, _ = stats.mannwhitneyu(a, b, alternative="two-sided")
    return 2 * u_stat / (len(a) * len(b)) - 1


def main():
    print("Veri yukleniyor (train)...")
    train = pd.read_csv(DATA_DIR / "train.csv")
    base_features = [c for c in train.columns if c not in (LABEL_COL, BIN_COL)]
    train_ext = add_candidate_features(train)
    y = train_ext[BIN_COL].values
    benign_mask = y == 0
    arp_mask = y == 1

    print("On-test hesaplaniyor: Cliff's delta, MI, max|Spearman|, VIF, sifir orani...")
    rows = []
    base_X = train_ext[base_features].replace([np.inf, -np.inf], np.nan).fillna(train_ext[base_features].median())

    for cand in CANDIDATE_COLS:
        s = train_ext[cand].replace([np.inf, -np.inf], np.nan)
        s_filled = s.fillna(s.median())

        # Cliff's delta
        a = s.loc[benign_mask].dropna().values
        b = s.loc[arp_mask].dropna().values
        delta = cliffs_delta(a, b)

        # Mutual information (tek oznitelik icin, mevcut 39 ile birlikte degil)
        mi = mutual_info_classif(
            s_filled.values.reshape(-1, 1), y, random_state=RANDOM_STATE, n_neighbors=3
        )[0]

        # Max |Spearman| mevcut 39 oznitelikle
        spearman_vals = [abs(s_filled.corr(train_ext[f], method="spearman")) for f in base_features]
        max_spearman = float(np.nanmax(spearman_vals))
        max_spearman_feature = base_features[int(np.nanargmax(spearman_vals))]

        # VIF: s'yi mevcut 39 oznitelik uzerine regress et, R^2 -> VIF=1/(1-R^2)
        lr = LinearRegression()
        lr.fit(base_X.values, s_filled.values)
        r2 = lr.score(base_X.values, s_filled.values)
        r2 = min(r2, 0.999999)  # sayisal tasma onlemi
        vif = 1.0 / (1.0 - r2)

        # Sifir/sabit-deger orani
        zero_ratio = float((s_filled == 0).mean())
        top_ratio = float(s_filled.value_counts(normalize=True).iloc[0])
        const_ratio = max(zero_ratio, top_ratio)

        kabul = (
            abs(delta) >= THRESH_ABS_DELTA
            and mi >= THRESH_MI
            and max_spearman < THRESH_MAX_SPEARMAN
            and const_ratio < THRESH_ZERO_RATIO
        )

        rows.append({
            "oznitelik": cand,
            "cliffs_delta": round(delta, 4),
            "mutual_information": round(float(mi), 5),
            "max_abs_spearman": round(max_spearman, 4),
            "max_spearman_ile": max_spearman_feature,
            "vif": round(float(vif), 2),
            "sabit_deger_orani": round(const_ratio, 4),
            "esik_delta_gecti": abs(delta) >= THRESH_ABS_DELTA,
            "esik_mi_gecti": bool(mi >= THRESH_MI),
            "esik_spearman_gecti": max_spearman < THRESH_MAX_SPEARMAN,
            "esik_sabit_gecti": const_ratio < THRESH_ZERO_RATIO,
            "KABUL": kabul,
        })
        print(f"  {cand}: delta={delta:.4f} MI={mi:.5f} max|rho|={max_spearman:.4f} ({max_spearman_feature}) VIF={vif:.2f} const={const_ratio:.4f} -> {'KABUL' if kabul else 'RED'}")

    result_df = pd.DataFrame(rows)
    result_df.to_csv(TABLES_DIR / "phase2_candidate_features.csv", index=False)
    print("\n", result_df[["oznitelik", "cliffs_delta", "mutual_information", "max_abs_spearman", "vif", "KABUL"]].to_string(index=False))

    accepted = result_df.loc[result_df["KABUL"], "oznitelik"].tolist()
    print(f"\nKabul edilen adaylar: {accepted}")
    pd.Series({"kabul_edilenler": ";".join(accepted), "n_kabul": len(accepted), "n_aday": len(CANDIDATE_COLS)}).to_csv(
        TABLES_DIR / "phase2_acceptance_summary.csv", header=["deger"]
    )
    print("\nTAMAMLANDI (on-test).")


if __name__ == "__main__":
    main()

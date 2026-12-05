import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

CSV_PATHS = {  
    "Appetite suppressants": r"data/Appetite_suppressants.csv",
    "Zolpidem": r"data/Zolpidem.csv",
    "Propofol": r"data/Propofol.csv",
}
SEEDS = [10, 20, 30, 40, 50]
TEST_RATIO = 0.2


def deg_summary(deg):
    return (f"{deg.mean():.2f} / {np.median(deg):.0f} / {deg.max()} / {(deg == 1).mean() * 100:.1f}%")


rows = []
for drug, path in CSV_PATHS.items():
    df = pd.read_csv(path)
    pdeg = df.groupby('source').size().values  # Number of Hospitals per Patient
    hdeg = df.groupby('target').size().values  # Number of Patients by Hospital
    w = df['weight'].values

    iso_p, iso_h, iso_any = [], [], []
    ids = np.arange(len(df))
    for seed in SEEDS:
        tr, te = train_test_split(ids, test_size=TEST_RATIO, random_state=seed)
        tr_p = set(df['source'].values[tr]);
        tr_h = set(df['target'].values[tr])
        p_iso = np.array([s not in tr_p for s in df['source'].values[te]])
        h_iso = np.array([t not in tr_h for t in df['target'].values[te]])
        iso_p.append(p_iso.mean());
        iso_h.append(h_iso.mean());
        iso_any.append((p_iso | h_iso).mean())
    rows.append({
        "Class": drug,
        "Patients": len(pdeg), "Hospitals": len(hdeg), "Edges": len(df),
        "Density": f"{len(df) / (len(pdeg) * len(hdeg)):.2e}",
        "Patient degree (mean/median/max/%deg1)": deg_summary(pdeg),
        "Hospital degree (mean/median/max/%deg1)": deg_summary(hdeg),
        "Weight (mean/median/max)": f"{w.mean():.2f} / {np.median(w):.0f} / {w.max()}",
        "Test edges w/ isolated patient (%)": f"{np.mean(iso_p) * 100:.1f}",
        "Test edges w/ isolated hospital (%)": f"{np.mean(iso_h) * 100:.1f}",
        "Test edges w/ any isolated endpoint (%)": f"{np.mean(iso_any) * 100:.1f}",
    })
out = pd.DataFrame(rows).set_index("Class").T
out.to_csv("data_stats.csv", encoding="utf-8-sig")
print(out.to_string())
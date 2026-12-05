import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ======================
# Config
# ======================
TABLE_CSV = "table_protocolA.csv"
PER_SEED_CSV = "reeval_per_seed.csv"

MODELS = {'PatientDeg': 'Inverse patient degree', 'Popularity': 'Institution popularity',
          'PA': 'Preferential attachment', 'L3': 'Length-3 paths',
          'MF': 'Matrix factorization', 'GAE': 'GAE', 'W-GAE': 'W-GAE'}
OUT_PNG = "Figure2_auc_ap_seeds.png"
COLORS = {'PatientDeg': '#8da0cb', 'Popularity': '#fc8d62', 'PA': '#66c2a5',
          'L3': '#e78ac3', 'MF': '#e5c494', 'GAE': '#a6d854', 'W-GAE': '#ffd92f'}

# ======================
# 1. result table 
# ======================
table = pd.read_csv(TABLE_CSV, encoding="utf-8-sig")
models = [m for m in MODELS if m in table.columns]
datasets = list(dict.fromkeys(table["Classification"]))   


def parse(cell):
    m = re.match(r"\s*([0-9.]+)\s*\(±\s*([0-9.]+)\)", str(cell))
    return float(m.group(1)), float(m.group(2))


def metric_data(metric):
    d = {}
    for ds in datasets:
        row = table[(table.Classification == ds) & (table.Metric == metric)].iloc[0]
        d[ds] = [parse(row[m]) for m in models]
    return d


data_auc, data_ap = metric_data("AUC"), metric_data("AP")

# ======================
# 2. seed
# ======================
per_seed = None
if os.path.exists(PER_SEED_CSV):
    per_seed = pd.read_csv(PER_SEED_CSV, encoding="utf-8-sig")
    per_seed = per_seed[(per_seed.Protocol == 'A') & (per_seed.Stratum == 'all')]
else:
    print(f"[notice] {PER_SEED_CSV} none -> display (±SD)")


def seed_values(ds, model, metric):
    if per_seed is None:
        return np.array([])
    v = per_seed[(per_seed.Classification == ds) & (per_seed.Model == model) &
                 (per_seed.Metric == metric)].sort_values("Seed")["Value"]
    return v.values


# ======================
# 3. sub plot
# ======================
def plot_metric(ax, metric_dict, metric, title):
    x = np.arange(len(datasets))
    bar_width = 0.115
    for i, model in enumerate(models):
        means = [metric_dict[ds][i][0] for ds in datasets]
        stds = [metric_dict[ds][i][1] for ds in datasets]
        offset = (i - (len(models) - 1) / 2) * bar_width
        bars = ax.bar(x + offset, means, bar_width, yerr=stds, label=MODELS[model],
                      capsize=3, color=COLORS.get(model, '#cccccc'),
                      edgecolor='black', linewidth=0.7, alpha=0.9,
                      error_kw=dict(elinewidth=1.1, ecolor='black'))

        for j, (bar, ds, mean, std) in enumerate(zip(bars, datasets, means, stds)):
            top = mean + std
            pts = seed_values(ds, model, metric)
            if len(pts):

                xs = bar.get_x() + bar.get_width() / 2 + np.linspace(-0.3, 0.3, len(pts)) * bar_width
                ax.scatter(xs, pts, s=12, color='black', edgecolor='white', linewidth=0.4,
                           zorder=5, label='Individual seeds' if (i == 0 and j == 0) else None)
                top = max(top, pts.max())

            ax.annotate(f"{mean:.4f} ± {std:.4f}",
                        xy=(bar.get_x() + bar.get_width() / 2, top),
                        xytext=(0, 4), textcoords="offset points",
                        ha='center', va='bottom', fontsize=6.5, fontweight='semibold',
                        rotation=90)

    ax.set_title(title, fontsize=14, fontweight='bold', pad=14)
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, fontsize=11, fontweight='medium')
    ax.set_ylim(0, 1.25)
    ax.set_ylabel('Score', fontsize=12)
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    ax.axhline(0.5, color='gray', linestyle=':', linewidth=1.2,
               label='Chance level (0.5)' if metric == 'AUC' else None)


fig, axes = plt.subplots(1, 2, figsize=(20, 7.5))
plot_metric(axes[0], data_auc, 'AUC', 'AUC Comparison')
plot_metric(axes[1], data_ap, 'AP', 'AP Comparison')

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 1.03),
           ncol=5, frameon=True, fontsize=10)

n_seeds = per_seed["Seed"].nunique() if per_seed is not None else 5
note = (f"Random negatives. Bars: mean across {n_seeds} random seeds; error bars: ±1 SD (sample SD, n-1)"
        + ("; dots: individual seeds." if per_seed is not None else "."))
fig.text(0.5, 0.005, note, ha='center', fontsize=9)

plt.tight_layout(rect=(0, 0.02, 1, 1))
plt.subplots_adjust(top=0.86)
plt.savefig(OUT_PNG, dpi=300, bbox_inches='tight')
print("Save:", OUT_PNG)

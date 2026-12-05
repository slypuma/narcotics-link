import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score

import script as R   # script.py

SEEDS = [10] #R.SEEDS           
VARIANTS = ["GAE", "W-GAE"]


def auc_ap(pos, neg):
    y = np.hstack([np.ones(len(pos)), np.zeros(len(neg))])
    s = np.hstack([pos, neg])
    return roc_auc_score(y, s), average_precision_score(y, s)


def scores_new(Z, e):
    """script.py : float64"""
    return (Z[e[:, 0]] * Z[e[:, 1]]).sum(axis=1)


def scores_old(Z, e):
    """Submit earlier: float32"""
    z = torch.from_numpy(Z.astype(np.float32))
    ee = torch.from_numpy(e.astype(np.int64))
    logit = (z[ee[:, 0]] * z[ee[:, 1]]).sum(dim=1)
    return torch.sigmoid(logit).numpy()


def tie_info(s):
    return len(np.unique(s)) / len(s)


rows = []
for drug, path in R.CSV_PATHS.items():
    df = pd.read_csv(path)
    nodes = pd.unique(df[['source', 'target']].values.ravel())
    node2id = {n: i for i, n in enumerate(nodes)}
    N = len(nodes)
    src = df['source'].map(node2id).values
    dst = df['target'].map(node2id).values
    weights = df['weight'].values.astype(np.float32)
    edges = np.vstack([src, dst]).T
    patients, hosp_ids = np.unique(src), np.unique(dst)

    for seed in SEEDS:
        R.set_seed(seed)
        train_e, test_e, train_w, _ = train_test_split(edges, weights, test_size=R.TEST_RATIO, random_state=seed)

        neg_train = R.negative_sampling(edges, patients, hosp_ids, int(len(train_e) * R.NEG_RATIO))
        neg_A = R.negative_sampling(edges, patients, hosp_ids, len(test_e))
        g = R.build_graph(train_e, N)

        for v in VARIANTS:
            Z = R.train_embeddings("gae", seed, g, N, train_e, neg_train,
                                   R.variant_weights(v, train_w, seed), R.LR, R.EPOCHS)
            for label, fn in (("new_float64", scores_new), ("old_float32_sigmoid", scores_old)):
                pos, neg = fn(Z, test_e), fn(Z, neg_A)
                auc, ap = auc_ap(pos, neg)
                rows.append(dict(Classification=drug, Seed=seed, Model=v, Scoring=label,
                                 AUC=auc, AP=ap,
                                 unique_ratio_pos=tie_info(pos), unique_ratio_neg=tie_info(neg)))
        print(f"{drug} seed {seed} Complete")
        pd.DataFrame(rows).to_csv("ap_check_per_seed.csv", index=False, encoding="utf-8-sig")

res = pd.DataFrame(rows)
summ = (res.groupby(["Classification", "Model", "Scoring"])[["AUC", "AP", "unique_ratio_pos", "unique_ratio_neg"]]
        .mean().round(4).reset_index())
summ.to_csv("ap_check_summary.csv", index=False, encoding="utf-8-sig")
print(summ.to_string(index=False))
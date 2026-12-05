import random
from collections import defaultdict

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl
from dgl.nn import GraphConv

# ======================
# Config 
# ======================
CSV_PATHS = {  
    "Appetite suppressants": r"data/Appetite_suppressants.csv",
    "Zolpidem":              r"data/Zolpidem.csv",
    "Propofol":              r"data/Propofol.csv",
}
SEEDS = [10, 20, 30, 40, 50]
EPOCHS = 200            # range(EPOCHS + 1) = 201
LR = 0.005
IN_DIM, HIDDEN_DIM, EMBED_DIM, DROPOUT = 64, 32, 32, 0.3
TEST_RATIO = 0.2
NEG_RATIO = 1.0
TRAIN_NEG = "bipartite_random"   
RUN_MF = True
RUN_CONTROLS = True              # W-const, W-norm, W-perm
RUN_SENSITIVITY = False          # long time
SENS_CONFIGS = [(0.001, 200), (0.01, 200), (0.005, 100), (0.005, 400)]   # (lr, epochs)
HITS_K = (1, 3, 10)
CHUNK = 1000
L3_CHUNK = 200
MAIN = "main"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    dgl.seed(seed)
    dgl.random.seed(seed)


# ======================
# negative sampling
# ======================
def negative_sampling(all_pos_edges, src_pool, dst_pool, num_neg):
    pos_set = set(map(tuple, all_pos_edges))
    neg = set()
    while len(neg) < num_neg:
        i = src_pool[np.random.randint(len(src_pool))]
        j = dst_pool[np.random.randint(len(dst_pool))]
        if i != j and (i, j) not in pos_set:
            neg.add((i, j))
    return np.array(list(neg))


def corrupt_institution(pats, pos_set_py, hosp_ids, rng):
    neg_h = hosp_ids[rng.randint(len(hosp_ids), size=len(pats))]
    while True:
        bad = np.fromiter(((int(p), int(h)) in pos_set_py for p, h in zip(pats, neg_h)), bool, len(pats))
        if not bad.any():
            return neg_h
        neg_h[bad] = hosp_ids[rng.randint(len(hosp_ids), size=int(bad.sum()))]


# ======================
# Score function
# ======================
class Method:
    def __init__(self, pair, mat, chunk=CHUNK):
        self.pair, self.mat, self.chunk = pair, mat, chunk


def build_adj(train_e, n):
    r = np.concatenate([train_e[:, 0], train_e[:, 1]])
    c = np.concatenate([train_e[:, 1], train_e[:, 0]])
    A = sp.csr_matrix((np.ones(len(r), dtype=np.float32), (r, c)), shape=(n, n))
    A.data[:] = 1.0
    return A


def heuristic_methods(A, hosp_ids):
    deg = np.asarray(A.sum(axis=1)).ravel().astype(np.float64)
    nh = len(hosp_ids)

    def l3_pair(pairs, chunk=5000):
        out = []
        for s in range(0, len(pairs), chunk):
            p = pairs[s:s + chunk]
            out.append(np.asarray(((A[p[:, 0]] @ A).multiply(A[p[:, 1]])).sum(axis=1)).ravel())
        return np.concatenate(out)

    def l3_mat(P):
        V = (A[P] @ A) @ A
        return V[:, hosp_ids].toarray()

    return {
        "PatientDeg": Method(lambda e: -deg[e[:, 0]],
                             lambda P: np.broadcast_to(-deg[P][:, None], (len(P), nh))),
        "Popularity": Method(lambda e: deg[e[:, 1]],
                             lambda P: np.broadcast_to(deg[hosp_ids][None, :], (len(P), nh))),
        "PA":         Method(lambda e: deg[e[:, 0]] * deg[e[:, 1]],
                             lambda P: np.outer(deg[P], deg[hosp_ids])),
        "L3":         Method(l3_pair, l3_mat, chunk=L3_CHUNK),
    }


def embedding_method(Z, hosp_ids):
    Zh = Z[hosp_ids]
    return Method(lambda e: (Z[e[:, 0]] * Z[e[:, 1]]).sum(axis=1),
                  lambda P: Z[P] @ Zh.T)


# ======================
# Model and MF
# ======================
class WeightedGAE(nn.Module):
    def __init__(self, num_nodes, in_dim, hidden_dim, out_dim, dropout=0.3):
        super().__init__()
        self.embed = nn.Embedding(num_nodes, in_dim)
        self.gc1 = GraphConv(in_dim, hidden_dim, allow_zero_in_degree=True)
        self.gc2 = GraphConv(hidden_dim, out_dim, allow_zero_in_degree=True)
        self.dropout = nn.Dropout(dropout)

    def encode(self, g):
        h = F.relu(self.gc1(g, self.embed.weight))
        h = self.dropout(h)
        return self.gc2(g, h)


class MF(nn.Module):
    def __init__(self, num_nodes, dim):
        super().__init__()
        self.embed = nn.Embedding(num_nodes, dim)

    def encode(self, g):
        return self.embed.weight


def decode(z, edges):
    return (z[edges[:, 0]] * z[edges[:, 1]]).sum(dim=1)


def build_graph(train_e, n):
    g = dgl.graph((train_e[:, 0], train_e[:, 1]), num_nodes=n)
    return dgl.add_self_loop(g).to(device)


def train_embeddings(kind, seed, g, n, train_e, neg_train, w, lr, epochs):
    set_seed(seed)
    model = (MF(n, EMBED_DIM) if kind == "mf"
             else WeightedGAE(n, IN_DIM, HIDDEN_DIM, EMBED_DIM, DROPOUT)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    tr = torch.LongTensor(train_e).to(device)
    ng = torch.LongTensor(neg_train).to(device)
    wt = None if w is None else torch.FloatTensor(w).to(device)
    for _ in range(epochs + 1):
        model.train()
        z = model.encode(g)
        pos_logits, neg_logits = decode(z, tr), decode(z, ng)
        pos_loss = -F.logsigmoid(pos_logits).mean() if wt is None else -(wt * F.logsigmoid(pos_logits)).mean()
        loss = pos_loss + (-F.logsigmoid(-neg_logits).mean())
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        return model.encode(g).cpu().numpy().astype(np.float64)


def variant_weights(name, train_w, seed):
    mean_w = float(train_w.mean())
    if name == "GAE":
        return None
    if name == "W-GAE":
        return train_w
    if name == "W-const":
        return np.full_like(train_w, mean_w)
    if name == "W-norm":
        return train_w / mean_w
    if name == "W-perm":
        return train_w[np.random.RandomState(seed + 777).permutation(len(train_w))]
    raise ValueError(name)


# ======================
# Evaluation
# ======================
def auc_ap(pos, neg):
    y = np.hstack([np.ones(len(pos)), np.zeros(len(neg))])
    s = np.hstack([pos, neg])
    return roc_auc_score(y, s), average_precision_score(y, s)


def rank_edges(method, test_e, hosp_ids, col_of, obs):
    P, H = test_e[:, 0], test_e[:, 1]
    tcol = col_of[H]
    ranks = np.empty(len(P))
    for s in range(0, len(P), method.chunk):
        sl = slice(s, s + method.chunk)
        S = method.mat(P[sl])
        t = tcol[sl]
        st = S[np.arange(len(t)), t]
        excl = np.zeros(S.shape, dtype=bool)
        for r, p in enumerate(P[sl]):
            others = [col_of[h] for h in obs[p] if col_of[h] != t[r]]
            if others:
                excl[r, others] = True
        greater = ((S > st[:, None]) & ~excl).sum(axis=1)
        equal = ((S == st[:, None]) & ~excl).sum(axis=1) - 1
        ranks[sl] = 1 + greater + equal / 2.0
    return ranks


def evaluate(method, name, config, drug, seed, test_e, neg_A, neg_B, iso, hosp_ids, col_of, obs):
    rows = []

    def add(prot, strat, metric, val, n):
        rows.append(dict(Classification=drug, Seed=seed, Config=config, Model=name,
                         Protocol=prot, Stratum=strat, Metric=metric, Value=float(val), N=int(n)))

    pos = method.pair(test_e)
    auc, ap = auc_ap(pos, method.pair(neg_A))
    add("A", "all", "AUC", auc, len(pos))
    add("A", "all", "AP", ap, len(pos))
    negB = method.pair(neg_B)
    ranks = rank_edges(method, test_e, hosp_ids, col_of, obs)
    rr = 1.0 / ranks
    strata = {"all": np.ones(len(test_e), bool), "patient_isolated": iso, "patient_not_isolated": ~iso}
    for sname, mask in strata.items():
        n = int(mask.sum())
        if n == 0:
            continue
        auc, ap = auc_ap(pos[mask], negB[mask])
        add("B", sname, "AUC", auc, n)
        add("B", sname, "AP", ap, n)
        add("B", sname, "MRR", rr[mask].mean(), n)
        for k in HITS_K:
            add("B", sname, f"Hits@{k}", (ranks[mask] <= k).mean(), n)
    return rows


# ======================
# Run 
# ======================
def run_all():
    records = []
    for drug, path in CSV_PATHS.items():
        df = pd.read_csv(path)
        nodes = pd.unique(df[['source', 'target']].values.ravel())
        node2id = {n: i for i, n in enumerate(nodes)}
        N = len(nodes)
        src = df['source'].map(node2id).values
        dst = df['target'].map(node2id).values
        weights = df['weight'].values.astype(np.float32)
        edges = np.vstack([src, dst]).T
        patients, hosp_ids = np.unique(src), np.unique(dst)
        assert len(np.intersect1d(patients, hosp_ids)) == 0, "source/target nodes overlap"
        col_of = np.full(N, -1)
        col_of[hosp_ids] = np.arange(len(hosp_ids))
        all_pos_py = set(map(tuple, edges.tolist()))
        obs = defaultdict(set)
        for p, h in edges.tolist():
            obs[p].add(h)
        print(f"\n[{drug}] nodes={N}, patients={len(patients)}, hospitals={len(hosp_ids)}, edges={len(edges)}")

        for seed in SEEDS:
            set_seed(seed)
            train_e, test_e, train_w, _ = train_test_split(edges, weights, test_size=TEST_RATIO, random_state=seed)

            neg_train = negative_sampling(edges, patients, hosp_ids, int(len(train_e) * NEG_RATIO))
            neg_A = negative_sampling(edges, patients, hosp_ids, len(test_e))
            rng = np.random.RandomState(seed + 12345)
            neg_B = np.column_stack([test_e[:, 0], corrupt_institution(test_e[:, 0], all_pos_py, hosp_ids, rng)])
            if TRAIN_NEG == "institution_corrupted":
                neg_train = np.column_stack([train_e[:, 0], corrupt_institution(train_e[:, 0], all_pos_py, hosp_ids, rng)])

            A = build_adj(train_e, N)
            deg = np.asarray(A.sum(axis=1)).ravel()
            iso = deg[test_e[:, 0]] == 0
            print(f"  seed {seed}: Evaluation Edge {len(test_e)}Isolated patient {iso.mean()*100:.1f}% (Isolated {int(iso.sum())} / Non-isolated {int((~iso).sum())})")
            ev = lambda m, name, cfg: records.extend(
                evaluate(m, name, cfg, drug, seed, test_e, neg_A, neg_B, iso, hosp_ids, col_of, obs))

            for name, m in heuristic_methods(A, hosp_ids).items():
                ev(m, name, MAIN)

            g = build_graph(train_e, N)
            variants = ["GAE", "W-GAE"] + (["W-const", "W-norm", "W-perm"] if RUN_CONTROLS else [])
            for v in variants:
                Z = train_embeddings("gae", seed, g, N, train_e, neg_train, variant_weights(v, train_w, seed), LR, EPOCHS)
                ev(embedding_method(Z, hosp_ids), v, MAIN)
            if RUN_MF:
                Z = train_embeddings("mf", seed, g, N, train_e, neg_train, None, LR, EPOCHS)
                ev(embedding_method(Z, hosp_ids), "MF", MAIN)
            if RUN_SENSITIVITY:
                for lr, ep in SENS_CONFIGS:
                    cfg = f"lr{lr}_ep{ep}"
                    for v in ("GAE", "W-GAE"):
                        Z = train_embeddings("gae", seed, g, N, train_e, neg_train, variant_weights(v, train_w, seed), lr, ep)
                        ev(embedding_method(Z, hosp_ids), v, cfg)
            print(f"  seed {seed}: Complete")
        pd.DataFrame(records).to_csv("reeval_per_seed.csv", index=False, encoding="utf-8-sig")   
    return pd.DataFrame(records)


# ======================
# Summary Table
# ======================
MODEL_ORDER = ["PatientDeg", "Popularity", "PA", "L3", "MF", "GAE", "W-GAE", "W-const", "W-norm", "W-perm"]


def fmt(v):
    v = np.asarray(v)
    if len(v) == 0:
        return ""
    return f"{v.mean():.4f}" if len(v) == 1 else f"{v.mean():.4f} (±{v.std(ddof=1):.4f})"


def get(res, drug, config, model, prot, strat, metric):
    d = res[(res.Classification == drug) & (res.Config == config) & (res.Model == model) &
            (res.Protocol == prot) & (res.Stratum == strat) & (res.Metric == metric)]
    return d.sort_values("Seed").set_index("Seed")["Value"]


def make_table(res, prot, strat, metrics, drugs, models):
    rows = []
    for drug in drugs:
        for metric in metrics:
            row = {"Classification": drug, "Metric": metric}
            for m in models:
                row[m] = fmt(get(res, drug, MAIN, m, prot, strat, metric).values)
            rows.append(row)
    return pd.DataFrame(rows)


def paired_tests(res, drugs):
    comps = [("W-GAE", "GAE"), ("W-GAE", "W-const"), ("W-GAE", "W-norm"), ("W-GAE", "W-perm"),
             ("GAE", "Popularity"), ("W-GAE", "Popularity")]
    specs = [("A", "all", "AUC"), ("A", "all", "AP"), ("B", "all", "AUC"), ("B", "all", "AP"), ("B", "all", "MRR")]
    present = set(res.Model)
    out = []
    for a, b in comps:
        if a not in present or b not in present:
            continue
        for prot, strat, metric in specs:
            block = []
            for drug in drugs:
                va, vb = get(res, drug, MAIN, a, prot, strat, metric), get(res, drug, MAIN, b, prot, strat, metric)
                diff = (va - vb.loc[va.index]).values
                n = len(diff)
                m, se = diff.mean(), diff.std(ddof=1) / np.sqrt(n)
                h = stats.t.ppf(0.975, n - 1) * se
                block.append(dict(Comparison=f"{a} - {b}", Protocol=prot, Metric=metric, Classification=drug, n=n,
                                  MeanDiff=m, CI95=f"[{m - h:.4f}, {m + h:.4f}]",
                                  p_ttest=stats.ttest_rel(va.values, vb.loc[va.index].values).pvalue,
                                  SeedsFavoring=f"{int((diff > 0).sum())}/{n}"))
            p = np.array([r["p_ttest"] for r in block])
            order, adj, run = np.argsort(p), np.empty(len(p)), 0.0
            for rank, idx in enumerate(order):
                run = max(run, (len(p) - rank) * p[idx])
                adj[idx] = min(run, 1.0)
            for r, v in zip(block, adj):
                r["p_Holm"] = v
            out += block
    return pd.DataFrame(out)


def summarize(res):
    drugs = list(dict.fromkeys(res.Classification))
    models = [m for m in MODEL_ORDER if m in set(res.Model)]
    res.to_csv("reeval_per_seed.csv", index=False, encoding="utf-8-sig")

    tA = make_table(res, "A", "all", ["AUC", "AP"], drugs, models)
    tB = make_table(res, "B", "all", ["AUC", "AP", "MRR"] + [f"Hits@{k}" for k in HITS_K], drugs, models)
    tA.to_csv("table_protocolA.csv", index=False, encoding="utf-8-sig")
    tB.to_csv("table_protocolB.csv", index=False, encoding="utf-8-sig")

    strat_rows = []
    for strat in ("patient_isolated", "patient_not_isolated"):
        for drug in drugs:
            nrow = res[(res.Classification == drug) & (res.Config == MAIN) & (res.Model == models[0]) &
                       (res.Protocol == "B") & (res.Stratum == strat) & (res.Metric == "AUC")]["N"]
            row = {"Stratum": strat, "Classification": drug, "Metric": "N (mean test edges)"}
            row.update({m: f"{nrow.mean():.0f}" if len(nrow) else "0" for m in models})
            strat_rows.append(row)
            for metric in ["AUC", "AP", "MRR", "Hits@10"]:
                row = {"Stratum": strat, "Classification": drug, "Metric": metric}
                row.update({m: fmt(get(res, drug, MAIN, m, "B", strat, metric).values) for m in models})
                strat_rows.append(row)
    tS = pd.DataFrame(strat_rows)
    tS.to_csv("table_stratified.csv", index=False, encoding="utf-8-sig")

    pt = paired_tests(res, drugs)
    pt.to_csv("paired_tests.csv", index=False, encoding="utf-8-sig")

    if RUN_SENSITIVITY:
        sens = res[res.Model.isin(["GAE", "W-GAE"]) & (res.Stratum == "all") &
                   (((res.Protocol == "A") & res.Metric.isin(["AUC", "AP"])) | ((res.Protocol == "B") & (res.Metric == "MRR")))]
        sens = sens.groupby(["Classification", "Config", "Model", "Protocol", "Metric"])["Value"].agg(["mean", "std"]).reset_index()
        sens.to_csv("sensitivity_summary.csv", index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("\n=== Protocol A (random negative) ===\n", tA.to_string(index=False))
    print("\n=== Protocol B (patient-fiexed) ===\n", tB.to_string(index=False))
    print("\n=== stratified (Protocol B) ===\n", tS.to_string(index=False))
    print("\n=== paired t-test ===\n", pt.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    summarize(run_all())
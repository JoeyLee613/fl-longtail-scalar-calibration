"""Spectral criteria for the coarse-statistics argument.

Two quantities per class, both in [0, 1]:

    eta_diag   = (||S||_F^2 - sum_i s_ii^2) / ||S||_F^2
                 fraction of the class-covariance energy that lives off the
                 diagonal.  Small eta_diag  =>  diagonal approximation loses little.

    eta_scalar = sum_i (lambda_i - mean(lambda))^2 / ||S||_F^2
                 spread of the eigenvalue spectrum.  Small eta_scalar  =>
                 isotropic (one scalar) approximation loses little.

Both are evaluated on
  * the pooled global class covariance (the target the server approximates), and
  * the per-client class covariance (what a client would upload),

then averaged over the head / middle / tail split used in this repository
(_shot_split: K=10 -> 5/3/2, K=100 -> 50/30/20).

Usage:
    python spectral_criteria.py [--datasets ...] [--algo ASC]
Outputs:
    results/spectral_criteria.md / .json
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.abspath(os.path.join(HERE, "..", "baselines", "LongTailLib"))
SYS = os.path.join(LIB, "system")
OUT = os.path.join(os.path.dirname(HERE), "results")

sys.path.insert(0, SYS)

MEAN_STD = {
    10: ([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010]),
    100: ([0.5071, 0.4867, 0.4408], [0.2675, 0.2565, 0.2761]),
}


def shot_split(counts):
    K = len(counts)
    order = sorted(range(K), key=lambda i: -counts[i])
    if K == 10:
        c1, c2 = 5, 8
    elif K == 100:
        c1, c2 = 50, 80
    else:
        c1, c2 = max(1, K // 2), max(2, K * 8 // 10)
    return {"head": order[:c1], "middle": order[c1:c2], "tail": order[c2:]}


def load_client_arrays(ds_dir):
    """Return list of (X uint8 NCHW, y) per client, in file order."""
    tdir = os.path.join(ds_dir, "train")
    files = sorted([f for f in os.listdir(tdir) if f.endswith(".npz")],
                   key=lambda p: int(os.path.splitext(p)[0]))
    out = []
    for f in files:
        z = np.load(os.path.join(tdir, f), allow_pickle=True)
        obj = z["data"].item() if "data" in z else z[list(z.keys())[0]].item()
        X = np.asarray(obj["x"])
        if X.ndim == 4 and X.shape[-1] == 3 and X.shape[1] != 3:
            X = X.transpose(0, 3, 1, 2)      # NHWC -> NCHW
        if X.dtype != np.uint8:
            X = X.astype(np.uint8)
        out.append((X, np.asarray(obj["y"]).astype(int).ravel()))
    return out


def extract_features(model, X, y, K, bs=256):
    import torch
    mean, std = MEAN_STD[K]
    mean = torch.tensor(mean).view(1, 3, 1, 1)
    std = torch.tensor(std).view(1, 3, 1, 1)
    feats = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.from_numpy(X[i:i + bs]).float() / 255.0
            xb = (xb - mean) / std
            f = model.features(xb)
            feats.append(f.numpy().astype(np.float64))
    return np.concatenate(feats, 0)


def eta(S):
    """Return (eta_diag, eta_scalar) for a covariance matrix S."""
    fro2 = float(np.sum(S * S))
    if fro2 <= 1e-12:
        return None, None
    off = fro2 - float(np.sum(np.diag(S) ** 2))
    eta_diag = max(off, 0.0) / fro2
    lam = np.linalg.eigvalsh(S)
    eta_scalar = float(np.sum((lam - lam.mean()) ** 2)) / fro2
    return eta_diag, eta_scalar


def pooled_cov(stats):
    """Pool per-client (mu, cov, n) into a global class covariance (CCVR Eq.4 form)."""
    mus = np.array([s[0] for s in stats])
    covs = np.array([s[1] for s in stats])
    ns = np.array([s[2] for s in stats], dtype=np.float64)
    n = ns.sum()
    if n <= 1:
        return None
    mu = (ns[:, None] * mus).sum(0) / n
    within = ((ns - 1)[:, None, None] * covs).sum(0) / (n - 1)
    d = mus - mu
    between = (ns[:, None, None] * (d[:, :, None] * d[:, None, :])).sum(0) / (n - 1)
    return within + between


def analyse(ds_name, algo, K, model_dir):
    import torch
    ds_dir = os.path.join(LIB, "dataset", ds_name)
    ckpt = os.path.join(model_dir, f"{ds_name}_{algo}_server.pt")
    if not os.path.exists(ckpt):
        return None
    model = torch.load(ckpt, map_location="cpu", weights_only=False)

    clients = load_client_arrays(ds_dir)
    # per-client per-class statistics
    per_client = []          # list of dict k -> (mu, cov, n)
    counts = np.zeros(K, dtype=int)
    for X, y in clients:
        F = extract_features(model, X, y, K)
        d = {}
        for k in np.unique(y):
            Fk = F[y == k]
            nk = len(Fk)
            counts[k] += nk
            if nk < 2:
                d[int(k)] = (Fk.mean(0), np.zeros((F.shape[1], F.shape[1])), nk)
            else:
                d[int(k)] = (Fk.mean(0), np.cov(Fk, rowvar=False), nk)
        per_client.append(d)

    split = shot_split(counts.tolist())
    rows = []
    for k in range(K):
        stats = [pc[k] for pc in per_client if k in pc and pc[k][2] > 0]
        if not stats:
            continue
        gcov = pooled_cov(stats)
        if gcov is None:
            continue
        e_diag_g, e_scalar_g = eta(gcov)
        # per-client etas (only clients with n_k >= 2)
        pc_etas = [eta(s[1]) for s in stats if s[2] >= 2]
        pc_etas = [(a, b) for a, b in pc_etas if a is not None]
        rows.append({
            "class": int(k),
            "n_global": int(counts[k]),
            "n_clients": len(stats),
            "n_k_median": float(np.median([s[2] for s in stats])),
            "eta_diag_global": e_diag_g,
            "eta_scalar_global": e_scalar_g,
            "eta_diag_client": float(np.mean([a for a, _ in pc_etas])) if pc_etas else None,
            "eta_scalar_client": float(np.mean([b for _, b in pc_etas])) if pc_etas else None,
            "group": next(g for g, ks in split.items() if k in ks),
        })
    return {"dataset": ds_name, "K": K, "algo": algo, "d": 256,
            "classes": rows, "split": {g: len(v) for g, v in split.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=[
        "Cifar10-IF100-α0.1-global-NC10",
        "Cifar100-IF100-α0.1-global-NC10",
    ])
    ap.add_argument("--algo", default="ASC")
    ap.add_argument("--model_dir", default=os.path.join(SYS, "models"))
    a = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    res = []
    for ds in a.datasets:
        K = 100 if "Cifar100" in ds else 10
        print(f"=== {ds} (K={K}, algo={a.algo}) ===", flush=True)
        r = analyse(ds, a.algo, K, a.model_dir)
        if r is None:
            print("  模型缺失，跳过")
            continue
        res.append(r)
        for g in ("head", "middle", "tail"):
            sub = [c for c in r["classes"] if c["group"] == g]
            if not sub:
                continue
            md_g = np.mean([c["eta_diag_global"] for c in sub])
            ms_g = np.mean([c["eta_scalar_global"] for c in sub])
            md_c = np.mean([c["eta_diag_client"] for c in sub if c["eta_diag_client"] is not None])
            ms_c = np.mean([c["eta_scalar_client"] for c in sub if c["eta_scalar_client"] is not None])
            nk = np.median([c["n_k_median"] for c in sub])
            print(f"  {g:7} n_cls={len(sub):3} n_k中位={nk:5.1f} | "
                  f"全局 eta_diag={md_g:.4f} eta_scalar={ms_g:.4f} | "
                  f"客户端 eta_diag={md_c:.4f} eta_scalar={ms_c:.4f}", flush=True)

    with open(os.path.join(OUT, "spectral_criteria.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    # markdown
    L = ["# 谱判据：eta_diag 与 eta_scalar（自动生成，勿手改）", "",
         "生成脚本：`code/spectral_criteria.py`。",
         "特征来自训练完成的全局模型（`system/models/<dataset>_<algo>_server.pt`），d=256。", "",
         "定义：",
         "```",
         "eta_diag   = (||S||_F^2 - sum_i s_ii^2) / ||S||_F^2     非对角能量占比",
         "eta_scalar = sum_i (lambda_i - lambda_bar)^2 / ||S||_F^2   特征值离散度",
         "```",
         "两者越小，说明对角 / 各向同性近似丢失的信息越少。", ""]
    for r in res:
        L += [f"## {r['dataset']}（K={r['K']}，algo={r['algo']}）", "",
              f"3-Shot 划分：head {r['split']['head']} 类 / middle {r['split']['middle']} 类 / tail {r['split']['tail']} 类。", "",
              "| 分组 | 类数 | n_k 中位 | eta_diag(全局) | eta_scalar(全局) | eta_diag(客户端) | eta_scalar(客户端) |",
              "|---|---:|---:|---:|---:|---:|---:|"]
        for g in ("head", "middle", "tail"):
            sub = [c for c in r["classes"] if c["group"] == g]
            if not sub:
                continue
            f4 = lambda key: np.mean([c[key] for c in sub if c[key] is not None])
            L.append(f"| {g} | {len(sub)} | {np.median([c['n_k_median'] for c in sub]):.1f} | "
                     f"{f4('eta_diag_global'):.4f} | {f4('eta_scalar_global'):.4f} | "
                     f"{f4('eta_diag_client'):.4f} | {f4('eta_scalar_client'):.4f} |")
        L.append("")
    with open(os.path.join(OUT, "spectral_criteria.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print(f"\n写出 {OUT}/spectral_criteria.md 与 .json")


if __name__ == "__main__":
    main()

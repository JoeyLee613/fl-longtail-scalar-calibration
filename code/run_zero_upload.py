#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Run the 0-byte scale-only reference.

The reference keeps each federated classifier direction and updates only
per-class scales from predictions on isotropic noise. It is evaluated under
the same 20-client protocol as the scalar and full-covariance comparisons.

Usage:
  python code/run_zero_upload.py --dry-run
  python code/run_zero_upload.py --only zero_upload:7
  python code/run_zero_upload.py

Outputs:
  results/runs/zero_upload/<key>_s<seed>/
    config.yaml, command.txt, stdout.log, metrics.json
  results/runs/zero_upload/manifest.tsv
"""
import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.normpath(os.path.join(HERE, ".."))
LIB = os.path.join(PROJ, "baselines", "LongTailLib")
SYSTEM = os.path.join(LIB, "system")
DATASET = "Cifar10-IF100-α0.5-global-NC20"
RUN_ROOT = os.path.join(PROJ, "results", "runs", "zero_upload")
RESULT_ROOT = os.path.join(LIB, "results")
MANIFEST = os.path.join(RUN_ROOT, "manifest.tsv")

PY = sys.executable

# 与 20261202_cross_protocol 完全一致的协议参数（唯一变量是粒度）
PROTOCOL = {
    "dataset": "CIFAR-10-LT",
    "partition": DATASET,
    "IF": 100,
    "alpha": 0.5,
    "num_clients": 20,
    "backbone": "cnn",
    "feature_dim": 256,
    "global_rounds": 40,
    "local_epochs": 5,
    "join_ratio": 1.0,
    "lr": 0.02,
    "eval_gap": 10,
    "num_vr": 2000,
    "device": "cpu",
    "seeds": [7, 8, 9],
    "torch_threads": 8,
    "zero_sigmas": [0.5, 1.0, 2.0, 4.0, 8.0],
    "zero_iters": [0, 1, 2, 4, 8],
}

CONFIGS = [
    {"key": "zero_upload", "algo": "ASC",
     "extra": ["--asc_gran", "zero", "--asc_num_vr", str(PROTOCOL["num_vr"]),
               "--asc_zero_sigmas",
               ",".join(f"{s:g}" for s in PROTOCOL["zero_sigmas"]),
               "--asc_zero_iters",
               ",".join(str(i) for i in PROTOCOL["zero_iters"])]},
]

H5K = {"overall": "rs_global_acc", "head": "rs_head_acc",
       "mid": "rs_middle_acc", "tail": "rs_tail_acc"}
ZERO_RE = re.compile(
    r"\[ZERO\] sigma=(?P<sigma>[-\d.eE+]+) iters=(?P<iters>\d+) "
    r"overall=(?P<overall>[\d.]+) head=(?P<head>[\d.]+) "
    r"mid=(?P<mid>[\d.]+) tail=(?P<tail>[\d.]+)"
    r"(?: mass_spread=(?P<spread_before>[\d.]+)->(?P<spread_after>[\d.]+))?")


def data_config_sha256():
    p = os.path.join(LIB, "dataset", DATASET, "config.json")
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def data_stats():
    import numpy as np
    total = 0
    per_class = {}
    for p in glob.glob(os.path.join(LIB, "dataset", DATASET, "train", "*.npz")):
        if os.path.basename(p).startswith("client"):
            continue
        with np.load(p, allow_pickle=True) as d:
            obj = d["data"].item() if "data" in d.files else d
            y = obj["y"]
            total += len(y)
            for c in set(y.tolist()):
                per_class[int(c)] = per_class.get(int(c), 0) + int((y == c).sum())
    return {"total_train_samples": total, "per_class": per_class}


def write_config(d, cfg, seed, cmd, sha, stats):
    lines = [
        "# 零上传对照（粒度谱第五档）— 自动生成的配置记录（勿手改）",
        "experiment: zero_upload_20261202",
        f"run_key: {cfg['key']}_s{seed}",
        f"generated_at: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "# ---- 协议参数（与 20261202_cross_protocol 逐项一致）----",
    ]
    for k, v in PROTOCOL.items():
        lines.append(f"{k}: {json.dumps(v, ensure_ascii=False)}")
    lines += [
        f"algorithm: {cfg['algo']}",
        f"algorithm_extra: {json.dumps(cfg['extra'])}",
        f"seed: {seed}",
        "",
        "# ---- 数据划分指纹（可复现）----",
        f"data_config_sha256_16: {sha}",
        f"data_stats: {json.dumps(stats, ensure_ascii=False)}",
        "",
        "# ---- accounting convention ----",
        "# 客户端上传 0 字节。v2 机制：服务端冻结骨干，保留联邦分类头的**方向**，",
        "# 仅按类校正尺度 logit_k -> s_k*(w_k.x+b_k)，s_k 由噪声 z~N(0,sigma^2 I)",
        "# 上各类预测质量驱动、迭代推向均匀（每类 1/K）。",
        "# sigma 与校正步数在协议中不可识别，故扫网格并取最优作为上界；",
        "# h5 记录的曲线对应网格第一档。iters=0 为不校正对照。",
        "# v1（在噪声上重训头）已作废，见 runs/20261202_zero_upload/。",
        "",
        "# ---- 执行 ----",
        f"command: {cmd}",
        f"python: {PY}",
    ]
    with open(os.path.join(d, "config.yaml"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def read_metrics(h5path):
    import h5py
    with h5py.File(h5path, "r") as h:
        out = {}
        for m, k in H5K.items():
            if k in h and len(h[k]):
                out[m] = round(float(h[k][-1]), 6)
            else:
                out[m] = None
        out["n_rounds_recorded"] = int(len(h.get("rs_test_acc", [])))
    return out


def parse_zero_lines(logp):
    rows = []
    with open(logp, encoding="utf-8", errors="replace") as f:
        for ln in f:
            m = ZERO_RE.search(ln)
            if m:
                r = {k: float(m.group(k)) for k in
                     ("sigma", "iters", "overall", "head", "mid", "tail")}
                if m.group("spread_after") is not None:
                    r["mass_spread_before"] = float(m.group("spread_before"))
                    r["mass_spread_after"] = float(m.group("spread_after"))
                rows.append(r)
    return rows


def manifest_write(rows):
    cols = ["run_key", "algorithm", "seed", "status", "start", "end",
            "duration_s", "overall", "head", "mid", "tail",
            "best_sigma", "best_overall", "run_dir"]
    with open(MANIFEST, "w", encoding="utf-8") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join(str(r.get(k, "")) for k in cols) + "\n")


def manifest_load():
    cols = ["run_key", "algorithm", "seed", "status", "start", "end",
            "duration_s", "overall", "head", "mid", "tail",
            "best_sigma", "best_overall", "run_dir"]
    rows = []
    if not os.path.exists(MANIFEST):
        return rows
    with open(MANIFEST, encoding="utf-8") as f:
        next(f, None)
        for ln in f:
            q = ln.rstrip("\n").split("\t")
            if len(q) < len(cols):
                continue
            rows.append(dict(zip(cols, q)))
    return rows


def run_one(cfg, seed, dry=False):
    key = f"{cfg['key']}_s{seed}"
    d = os.path.join(RUN_ROOT, key)
    row = {"run_key": key, "algorithm": cfg["algo"], "seed": seed,
           "status": "pending", "run_dir": key}

    mp = os.path.join(d, "metrics.json")
    if os.path.exists(mp):
        with open(mp, encoding="utf-8") as f:
            m = json.load(f)
        row.update(status="ok", overall=m.get("overall", ""),
                   head=m.get("head", ""), mid=m.get("mid", ""),
                   tail=m.get("tail", ""),
                   best_sigma=m.get("zero_best_sigma", ""),
                   best_overall=m.get("zero_best_overall", ""))
        print(f"[SKIP] {key} 已完成 overall={m.get('overall')}")
        return row

    cmd = [PY, "-u", "main.py",
           "-data", DATASET, "-algo", cfg["algo"], "-m", PROTOCOL["backbone"],
           "-fd", str(PROTOCOL["feature_dim"]),
           "-gr", str(PROTOCOL["global_rounds"]),
           "-ls", str(PROTOCOL["local_epochs"]),
           "-nc", str(PROTOCOL["num_clients"]),
           "-jr", str(PROTOCOL["join_ratio"]),
           "-lr", str(PROTOCOL["lr"]),
           "-dev", PROTOCOL["device"], "-did", "0",
           "-seed", str(seed), "-eg", str(PROTOCOL["eval_gap"])] + cfg["extra"]

    if dry:
        print(f"[DRY ] {key}: {' '.join(cmd)}")
        return row

    os.makedirs(d, exist_ok=True)
    write_config(d, cfg, seed, " ".join(cmd), data_config_sha256(), data_stats())
    with open(os.path.join(d, "command.txt"), "w", encoding="utf-8") as f:
        f.write(" ".join(cmd) + "\n")

    before = set(os.listdir(RESULT_ROOT))
    t0 = time.time()
    row["start"] = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[START] {key}  {time.strftime('%H:%M:%S')}", flush=True)

    env = os.environ.copy()
    env["TORCH_THREADS"] = str(PROTOCOL["torch_threads"])
    logp = os.path.join(d, "stdout.log")
    with open(logp, "w", encoding="utf-8", errors="replace") as logf:
        rc = subprocess.call(cmd, cwd=SYSTEM, env=env, stdout=logf,
                             stderr=subprocess.STDOUT)

    row["duration_s"] = int(time.time() - t0)
    row["end"] = time.strftime("%Y-%m-%d %H:%M:%S")

    table = parse_zero_lines(logp)
    if rc != 0:
        row["status"] = f"fail(rc={rc})"
        print(f"[FAIL ] {key} rc={rc} 见 {logp}", flush=True)
        return row

    after = set(os.listdir(RESULT_ROOT))
    found = None
    for nd in sorted(after - before):
        if f"_{cfg['algo']}_" in nd:
            cand = os.path.join(RESULT_ROOT, nd, nd + ".h5")
            if os.path.exists(cand):
                found = cand
                break
    if not found:
        row["status"] = "fail(no_h5)"
        print(f"[FAIL ] {key} 未找到 h5", flush=True)
        return row

    shutil.copy2(found, os.path.join(d, "result.h5"))
    m = read_metrics(os.path.join(d, "result.h5"))
    m["source_h5"] = os.path.basename(found)
    m["status"] = "ok"
    m["duration_s"] = row["duration_s"]
    m["gran"] = "zero"
    m["client_uplink_bytes"] = 0
    m["zero_mechanism"] = "scale-only (federated head direction preserved)"
    m["sigma_table"] = table
    if table:
        best = max(table, key=lambda r: (r["overall"], r["tail"]))
        m["zero_best_sigma"] = best["sigma"]
        m["zero_best_iters"] = best["iters"]
        m["zero_best_overall"] = best["overall"]
        m["zero_best_head"] = best["head"]
        m["zero_best_mid"] = best["mid"]
        m["zero_best_tail"] = best["tail"]
        dflt = [r for r in table
                if abs(r["sigma"] - PROTOCOL["zero_sigmas"][0]) < 1e-9
                and abs(r["iters"] - PROTOCOL["zero_iters"][0]) < 1e-9]
        if dflt:
            m["zero_default_sigma"] = dflt[0]["sigma"]
            m["zero_default_iters"] = dflt[0]["iters"]
            m["zero_default_overall"] = dflt[0]["overall"]
            m["zero_default_tail"] = dflt[0]["tail"]
        # iters=0 锚点：应与未校准的联邦头一致，用来确认校正确实生效
        anchor = [r for r in table if int(r["iters"]) == 0]
        if anchor:
            m["zero_no_correction_overall"] = max(a["overall"] for a in anchor)
            m["zero_no_correction_tail"] = max(a["tail"] for a in anchor)
    with open(mp, "w", encoding="utf-8") as f:
        json.dump(m, f, ensure_ascii=False, indent=2)

    row.update(status="ok", overall=m["overall"], head=m["head"],
               mid=m["mid"], tail=m["tail"],
               best_sigma=m.get("zero_best_sigma", ""),
               best_overall=m.get("zero_best_overall", ""))
    print(f"[ OK  ] {key} h5 overall={m['overall']} tail={m['tail']} | "
          f"best sigma={m.get('zero_best_sigma')} "
          f"iters={m.get('zero_best_iters')} "
          f"overall={m.get('zero_best_overall')} "
          f"tail={m.get('zero_best_tail')} "
          f"(no-correction {m.get('zero_no_correction_overall')}"
          f"/{m.get('zero_no_correction_tail')}) ({row['duration_s']}s)", flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", help="只跑指定组，如 zero_upload:7")
    args = ap.parse_args()

    os.makedirs(RUN_ROOT, exist_ok=True)

    proto_md = os.path.join(RUN_ROOT, "protocol.md")
    if not os.path.exists(proto_md):
        with open(proto_md, "w", encoding="utf-8") as f:
            f.write("# 零上传对照协议（2026-12-02）\n\n")
            f.write("> 由 `code/run_zero_upload.py` 自动生成。\n\n")
            f.write("## 目的\n\n把 FedNPC 式零上传实现为粒度谱第五档（gran=zero），")
            f.write("与交叉验证同协议对打，回答「为什么不传零比特」。\n\n")
            f.write("## 机制（v2，2026-12-03 重写）\n\n客户端上传 0 字节。服务端冻结骨干，")
            f.write("保留联邦分类头的**方向**，只按类校正尺度 "
                    "`logit_k -> s_k*(w_k.x+b_k)`；s_k 由噪声 z~N(0,sigma^2 I) 上"
                    "各类预测质量驱动，迭代推向均匀（每类 1/K）。\n\n")
            f.write("> v1 曾用「噪声 + 均匀标签重训头」，该做法在构造上会销毁头部方向"
                    "（实测 head 掉到随机水平以下、overall 9–17%），已作废，"
                    "数据保留在 `runs/20261202_zero_upload/` 作对照。\n\n")
            f.write("## 口径（必须保留）\n\n")
            f.write("1. sigma 与校正步数在协议中均不可识别，故扫网格 "
                    f"sigma={PROTOCOL['zero_sigmas']} × iters={PROTOCOL['zero_iters']}，"
                    "取最优作为基线成绩（上界）。\n")
            f.write("2. h5 记录的曲线对应网格第一档；全表见 metrics.json 的 sigma_table。\n")
            f.write("3. iters=0 是不校正的对照组，用来确认校正确实生效。\n")

    rows = manifest_load()
    by_key = {r["run_key"]: r for r in rows}

    jobs = []
    for cfg in CONFIGS:
        for seed in PROTOCOL["seeds"]:
            if args.only and f"{cfg['key']}:{seed}" != args.only:
                continue
            jobs.append((cfg, seed))

    for cfg, seed in jobs:
        r = run_one(cfg, seed, dry=args.dry_run)
        by_key[r["run_key"]] = r
        if not args.dry_run:
            fresh = sorted(by_key.values(), key=lambda x: (x["run_key"],
                                                           int(x["seed"])))
            manifest_write(fresh)

    if not args.dry_run:
        print(f"\n总表：{MANIFEST}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Run the 20-client cross-protocol comparison.

Protocol: CIFAR-10 long-tailed partition, IF=100, Dirichlet alpha=0.5,
20 clients, 40 global rounds, three seeds. The runner compares ASC and
CCVR at matched calibration budgets and writes one directory per run.

Usage:
  python code/run_cross_protocol.py --dry-run
  python code/run_cross_protocol.py --only asc_scalar:7
  python code/run_cross_protocol.py

Outputs:
  results/runs/cross_protocol/<key>_s<seed>/
    config.yaml, command.txt, stdout.log, metrics.json, result file
  results/runs/cross_protocol/manifest.tsv
"""
import argparse
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.normpath(os.path.join(HERE, ".."))
LIB = os.path.join(PROJ, "baselines", "LongTailLib")
SYSTEM = os.path.join(LIB, "system")
DATASET = "Cifar10-IF100-α0.5-global-NC20"
RUN_ROOT = os.path.join(PROJ, "results", "runs", "cross_protocol")
RESULT_ROOT = os.path.join(LIB, "results")
MANIFEST = os.path.join(RUN_ROOT, "manifest.tsv")

PY = sys.executable  # 调用本脚本的解释器（应为 _cpuenv）

# Protocol parameters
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
}

# ASC 分类头的「与 CCVR 对齐」配置。
# 依据 run_asc_tuned.sh 头部记录（2026-11-13 实测）：默认 Adam/50ep/scratch 比本配置低约 2 个百分点，
# 而 CCVR 的重训本就是 SGD + 10 epoch + 从全局头继续。做跨方法比较必须用同一套头重训协议，
# 否则 A−2 点里大部分是超参差异而非粒度差异。此处显式传参，不改 main.py 默认值（保历史可复现）。
HEADSET = ["--asc_head_opt", "sgd", "--asc_head_lr", "0.001",
           "--asc_head_epochs", "10", "--asc_head_init", "global"]

CONFIGS = [
    # Primary configuration (default head: Adam/50 epochs/scratch), retained as a control.
    {"key": "asc_scalar", "algo": "ASC",
     "extra": ["--asc_gran", "scalar", "--asc_num_vr", "2000"]},
    # 与 CCVR 头重训协议对齐的 ASC —— 跨方法比较的主口径
    {"key": "asc_matched", "algo": "ASC",
     "extra": ["--asc_gran", "scalar", "--asc_num_vr", "2000"] + HEADSET},
    {"key": "ccvr_full", "algo": "CCVR", "extra": ["--ccvr_gran", "full"]},
    {"key": "ccvr_scalar", "algo": "CCVR", "extra": ["--ccvr_gran", "scalar"]},
    # Equal-budget control: scalar statistics with 4-bit quantisation.
    # The difference from 32-bit scalar statistics measures the cost of quantisation.
    {"key": "ccvr_scalar_bits4", "algo": "CCVR",
     "extra": ["--ccvr_gran", "scalar", "--ccvr_bits", "4"]},
]

H5K = {"overall": "rs_global_acc", "head": "rs_head_acc",
       "mid": "rs_middle_acc", "tail": "rs_tail_acc"}


def data_config_sha256():
    p = os.path.join(LIB, "dataset", DATASET, "config.json")
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def data_stats():
    """从 train/*.npz 统计总样本数与每类全局样本数。"""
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
        "# FedLTLib 标准协议交叉验证 — 自动生成的配置记录（勿手改）",
        f"experiment: cross_protocol_20261202",
        f"run_key: {cfg['key']}_s{seed}",
        f"generated_at: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "# ---- 协议参数 ----",
    ]
    for k, v in PROTOCOL.items():
        lines.append(f"{k}: {json.dumps(v, ensure_ascii=False)}")
    lines += [
        f"algorithm: {cfg['algo']}",
        f"algorithm_extra: {json.dumps(cfg['extra'])}",
        f"seed: {seed}",
        (f"seed_note: 补充种子（PROTOCOL.seeds={PROTOCOL['seeds']} 之外）；"
         f"用途：4 种子稳健性 + 核验 ASC-matched 的 mid 三种子同值现象"
         if seed not in PROTOCOL["seeds"] else ""),
        "",
        "# ---- 数据划分指纹（可复现）----",
        f"data_config_sha256_16: {sha}",
        f"data_stats: {json.dumps(stats, ensure_ascii=False)}",
        "",
        "# ---- known differences from FedLTLib ----",
        "# FedLTLib reports 50,000 original training samples but not the retained long-tailed count.",
        "# This protocol uses N_k=N_0*rho^k (rho=IF^(-1/9)); retained counts are recorded in data_stats.",
        "# FedLTLib does not report its backbone, global rounds, or local epochs; this protocol uses",
        "# CNN(d=256), 40 global rounds, and 5 local epochs, so absolute accuracy is not directly comparable.",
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


def manifest_write(rows):
    header = "run_key\talgorithm\tseed\tstatus\tstart\tend\tduration_s\toverall\thead\tmid\ttail\trun_dir\n"
    with open(MANIFEST, "w", encoding="utf-8") as f:
        f.write(header)
        for r in rows:
            f.write("\t".join(str(r.get(k, "")) for k in [
                "run_key", "algorithm", "seed", "status", "start", "end",
                "duration_s", "overall", "head", "mid", "tail", "run_dir"]) + "\n")


def manifest_load():
    rows = []
    if not os.path.exists(MANIFEST):
        return rows
    with open(MANIFEST, encoding="utf-8") as f:
        next(f, None)
        for ln in f:
            q = ln.rstrip("\n").split("\t")
            if len(q) < 12:
                continue
            rows.append(dict(zip(
                ["run_key", "algorithm", "seed", "status", "start", "end",
                 "duration_s", "overall", "head", "mid", "tail", "run_dir"], q)))
    return rows


def run_one(cfg, seed, rows, dry=False):
    key = f"{cfg['key']}_s{seed}"
    d = os.path.join(RUN_ROOT, key)
    row = {"run_key": key, "algorithm": cfg["algo"], "seed": seed,
           "status": "pending", "start": "", "end": "", "duration_s": "",
           "overall": "", "head": "", "mid": "", "tail": "", "run_dir": key}

    # 已完成则跳过
    mp = os.path.join(d, "metrics.json")
    if os.path.exists(mp):
        with open(mp, encoding="utf-8") as f:
            m = json.load(f)
        row.update(status="ok", overall=m.get("overall", ""), head=m.get("head", ""),
                   mid=m.get("mid", ""), tail=m.get("tail", ""))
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
    sha = data_config_sha256()
    stats = data_stats()
    write_config(d, cfg, seed, " ".join(cmd), sha, stats)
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
        rc = subprocess.call(cmd, cwd=SYSTEM, env=env, stdout=logf, stderr=subprocess.STDOUT)

    row["duration_s"] = int(time.time() - t0)
    row["end"] = time.strftime("%Y-%m-%d %H:%M:%S")
    after = set(os.listdir(RESULT_ROOT))
    newdirs = sorted(after - before)

    if rc != 0:
        row["status"] = f"fail(rc={rc})"
        print(f"[FAIL ] {key} rc={rc} 见 {logp}", flush=True)
        return row

    # 找本组对应的 h5：新目录里算法名匹配的
    found = None
    for nd in newdirs:
        if f"_{cfg['algo']}_" in nd:
            cand = os.path.join(RESULT_ROOT, nd, nd + ".h5")
            if os.path.exists(cand):
                found = cand
                break
    if not found:
        row["status"] = "fail(no_h5)"
        print(f"[FAIL ] {key} 未找到 h5，新目录={newdirs}", flush=True)
        return row

    shutil.copy2(found, os.path.join(d, "result.h5"))
    m = read_metrics(os.path.join(d, "result.h5"))
    m["source_h5"] = os.path.basename(found)
    m["status"] = "ok"
    m["duration_s"] = row["duration_s"]
    with open(mp, "w", encoding="utf-8") as f:
        json.dump(m, f, ensure_ascii=False, indent=2)
    row.update(status="ok", overall=m["overall"], head=m["head"],
               mid=m["mid"], tail=m["tail"], run_dir=key)
    print(f"[ OK  ] {key} overall={m['overall']} tail={m['tail']} ({row['duration_s']}s)", flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", help="只跑指定组，如 asc_scalar:7")
    args = ap.parse_args()

    os.makedirs(RUN_ROOT, exist_ok=True)

    # 写协议说明（首次）
    proto_md = os.path.join(RUN_ROOT, "protocol.md")
    if not os.path.exists(proto_md):
        with open(proto_md, "w", encoding="utf-8") as f:
            f.write("# 20-client protocol\n\n")
            f.write("> Generated by `code/run_cross_protocol.py`.\n\n")
            f.write("## Purpose\n\n")
            f.write("Compare ASC, CCVR full covariance, and CCVR scalar variance under a fixed 20-client protocol with three seeds.\n\n")
            f.write("## Protocol parameters\n\n```yaml\n")
            for k, v in PROTOCOL.items():
                f.write(f"{k}: {json.dumps(v, ensure_ascii=False)}\n")
            f.write("```\n\n## Notes\n\n")
            f.write("1. The long-tailed partition follows N_k = N_0 * rho^k with rho = IF^(-1/(K-1)); retained counts are recorded in each config.yaml.\n")
            f.write("2. The backbone is a CNN with a 256-dimensional feature space; training uses 40 global rounds and 5 local epochs.\n")
            f.write("3. The protocol uses 20 clients and Dirichlet alpha=0.5. Absolute accuracy is not directly comparable with runs that use a different client count or backbone.\n")

    rows = manifest_load()
    by_key = {r["run_key"]: r for r in rows}
    changed = False

    jobs = []
    # --only 允许指定 PROTOCOL["seeds"] 之外的种子（如补跑 seed10 做 4 种子与异常核验），
    # 这样既不用把 10 写进主种子表、也不会因为全量运行而多跑 4 组。
    extra_seeds = []
    only_key = None
    if args.only:
        if ":" not in args.only:
            raise SystemExit("--only 需要 key:seed 形式，如 ccvr_scalar_bits4:7")
        only_key, only_seed = args.only.split(":", 1)
        only_seed = int(only_seed)
        if only_seed not in PROTOCOL["seeds"]:
            extra_seeds = [only_seed]

    for cfg in CONFIGS:
        for seed in list(PROTOCOL["seeds"]) + extra_seeds:
            if args.only and f"{cfg['key']}:{seed}" != args.only:
                continue
            jobs.append((cfg, seed))
    if not jobs:
        print(f"[WARN] --only {args.only} 没有匹配到任何配置；"
              f"可选 key={[c['key'] for c in CONFIGS]}，种子={PROTOCOL['seeds']}")

    for cfg, seed in jobs:
        r = run_one(cfg, seed, rows, dry=args.dry_run)
        old = by_key.get(r["run_key"])
        by_key[r["run_key"]] = r
        if not old or any(old.get(k) != r.get(k) for k in r):
            changed = True
        if not args.dry_run:
            fresh = [by_key[k] for k in by_key]
            fresh.sort(key=lambda x: (x["run_key"], int(x["seed"])))
            manifest_write(fresh)

    if not args.dry_run and changed:
        print(f"\n总表：{MANIFEST}")


if __name__ == "__main__":
    main()

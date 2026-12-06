"""路径 C 切口 B 的决定性实验：真实 CNN + CIFAR-10-LT 上，原型量化是否真的无损。

为什么必须做这个实验
--------------------
合成特征上的结论（4bit 零损失、2bit 涨 7.6%）不能直接采信：
  - 合成数据里"原型分类器"就是全部判别力，量化误差直通精度；
  - 真实 CNN 有特征提取层，分类器只是最后一环，量化影响会被放大或吸收，方向未知。

协议（对齐 FedLTLib 的 Scenario C：双重长尾）
------------------------------------------------
  数据集   CIFAR-10-LT，指数衰减 N_k = N_max * rho^k，rho = IF^(-1/(K-1))
  划分     Dirichlet(alpha)，alpha=0.1 -> 多数客户端缺失尾类
  模型     simple-cnn（2 conv + 2 fc），特征维 d=256
  训练     FedAvg，R 轮，每轮全客户端参与，本地 E 个 epoch
  原型     每轮客户端上传本地类原型 mu_{i,k}（该类特征均值）与计数 n_{i,k}
  量化     上传前按类独立 min/max 做标量量化，服务器反量化后聚合
  评估     全局特征提取器 + 最近原型分类；同时报 FC 层精度作参照

判定
----
  tail 精度相对完整原型的损失 <= 2% 且整体不降  -> 方案成立，值得投稿
  否则                                          -> 方案证伪，需换切口
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T


# ------------------------------------------------------------------ 数据
def cifar10_lt(root, IF=100, K=10, n_max=5000, seed=0):
    """构造 CIFAR-10-LT。类 0 样本最多，类 K-1 最少（标准指数衰减）。"""
    return lt_dataset("cifar10", root, IF=IF, K=K, n_max=n_max, seed=seed)


def lt_dataset(name="cifar10", root="./_data", IF=100, K=10, n_max=None, seed=0):
    """构造长尾版本的 CIFAR-10 / CIFAR-100（指数衰减）。

    n_max 默认：CIFAR-10 取 5000（每类上限），CIFAR-100 取 500（每类上限）。
    """
    if name == "cifar100":
        ds_tr = torchvision.datasets.CIFAR100(root, train=True, download=True, transform=None)
        ds_te = torchvision.datasets.CIFAR100(root, train=False, download=True, transform=None)
        n_max = 500 if n_max is None else n_max
    else:
        ds_tr = torchvision.datasets.CIFAR10(root, train=True, download=True, transform=None)
        ds_te = torchvision.datasets.CIFAR10(root, train=False, download=True, transform=None)
        n_max = 5000 if n_max is None else n_max

    rho = IF ** (-1.0 / (K - 1))
    sizes = [max(1, int(n_max * rho ** k)) for k in range(K)]
    data = ds_tr.data
    targets = np.array(ds_tr.targets)
    rng = np.random.default_rng(seed)

    xs, ys = [], []
    for k in range(K):
        idx = np.where(targets == k)[0]
        rng.shuffle(idx)
        take = idx[:sizes[k]]
        xs.append(data[take])
        ys.append(np.full(len(take), k))
    X = np.concatenate(xs)
    y = np.concatenate(ys)
    perm = rng.permutation(len(y))
    return (X[perm], y[perm]), (ds_te.data, np.array(ds_te.targets)), sizes


def dirichlet_partition(y, n_clients, alpha, K, seed=0, min_size=10):
    """按类做 Dirichlet 分配，模拟 Scenario C 的局部偏斜。"""
    rng = np.random.default_rng(seed)
    idx_by_class = [np.where(y == k)[0] for k in range(K)]
    client_idx = [[] for _ in range(n_clients)]
    for k in range(K):
        idx = idx_by_class[k]
        if len(idx) == 0:
            continue
        p = rng.dirichlet(np.full(n_clients, alpha))
        # 按比例切分，保证小类也能分出样本
        cnt = np.floor(p * len(idx)).astype(int)
        rest = len(idx) - cnt.sum()
        if rest > 0:
            cnt[np.argmax(p)] += rest
        pos = 0
        for c in range(n_clients):
            if cnt[c] > 0:
                client_idx[c].append(idx[pos:pos + cnt[c]])
                pos += cnt[c]
    out = []
    for c in range(n_clients):
        if client_idx[c]:
            out.append(np.concatenate(client_idx[c]))
        else:
            # 空客户端补 1 个样本，避免除零
            out.append(rng.choice(len(y), min_size, replace=False))
    return out


# ------------------------------------------------------------------ 模型
class SimpleCNN(nn.Module):
    def __init__(self, n_classes=10, d=256):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.fc1 = nn.Linear(64 * 4 * 4, d)
        self.fc2 = nn.Linear(d, n_classes)

    def features(self, x):
        h = self.body(x).flatten(1)
        return F.relu(self.fc1(h))

    def forward(self, x):
        return self.fc2(self.features(x))


MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


def to_tensor(X):
    """uint8 NHWC -> 归一化 float NCHW。"""
    x = torch.from_numpy(np.ascontiguousarray(X)).float().div_(255.0).permute(0, 3, 1, 2)
    return (x - MEAN) / STD


# ------------------------------------------------------------------ 量化
def quantize_classes(P, counts, bits, scheme="minmax", k_sigma=2.5, pct=1.0):
    """按类独立量化。P: (K,d)，空类保持为 0。

    scheme:
      "minmax" 用类内全部 d 维的极值定范围（原始做法，受离群维主导）
      "sigma"  用 mu ± k_sigma*std 定范围并裁剪
      "pct"    用 pct 与 100-pct 分位定范围（实测最优，保留真实分布形状）
    """
    out = P.copy()
    for k in range(len(P)):
        if counts[k] == 0:
            continue
        pk = P[k]
        if scheme == "sigma":
            m, sd = float(pk.mean()), float(pk.std())
            if sd <= 0:
                continue
            lo, hi = m - k_sigma * sd, m + k_sigma * sd
        elif scheme == "pct":
            lo, hi = np.percentile(pk, pct), np.percentile(pk, 100 - pct)
        else:
            lo, hi = float(pk.min()), float(pk.max())
        if hi <= lo:
            continue
        lv = 2 ** bits - 1
        q = np.clip((pk - lo) / (hi - lo), 0.0, 1.0)
        out[k] = lo + np.round(q * lv) * (hi - lo) / lv
    return out


def quantize_per_class(P, counts, bits_vec):
    """按类独立 min/max 量化，每类可用不同 bit。bits_vec: 长度 K 的列表。"""
    out = P.copy()
    for k in range(len(P)):
        if counts[k] == 0:
            continue
        pk = P[k]
        lo, hi = float(pk.min()), float(pk.max())
        if hi <= lo:
            continue
        lv = 2 ** int(bits_vec[k]) - 1
        q = np.round((pk - lo) / (hi - lo) * lv)
        out[k] = lo + q * (hi - lo) / lv
    return out


def gauss_scalar_predict(F, P, vk, K, d, use_det=True):
    """每类独立标量方差的高斯判别（对角协方差的标量特例）。

    d_k(x) = ||x-mu_k||^2 / (2 v_k) + (d/2) ln v_k
    只上传 K 个尺度，配合 K*d 个原型即可完成判别；相比类全协方差
    （K*d*(d+1)/2 个参数）参数降低约 d/2 倍。
    use_det=False 时去掉 log-det 项，退化为尺度加权最近原型。
    """
    D = (F ** 2).sum(1)[:, None] - 2.0 * F @ P.T + (P ** 2).sum(1)[None, :]
    D = D / (2.0 * vk[None, :])
    if use_det:
        D = D + 0.5 * d * np.log(vk)[None, :]
    return D.argmin(1)


def quantize_log_scalar(v, bits):
    """对一组正尺度做 log 域均匀量化（尺度是乘性的，log 域量化更合理）。"""
    v = np.maximum(np.asarray(v, dtype=float), 1e-12)
    if bits >= 32 or v.max() <= v.min():
        return v.copy()
    lo, hi = float(np.log(v.min())), float(np.log(v.max()))
    lv = 2 ** int(bits) - 1
    q = np.round((np.log(v) - lo) / (hi - lo) * lv)
    return np.exp(lo + q * (hi - lo) / lv)


def fragility_bits(proto, counts, B, mode="both", lo_bit=1, hi_bit=8, alpha=0.5):
    """按"原型脆弱度"分配比特。

    脆弱度 = 原型估计噪声 / 类间裕度：
      - 噪声 ~ 1/sqrt(n_k)：样本越少，原型估计越不准
      - 裕度 = 到最近其他类中心的距离：越小越容易被误判
    两者都差的类，量化时最先崩，应分到最多比特。

    mode:
      "count" 只用类频（等价 theoretical_bits）
      "margin" 只用裕度
      "both" 两者各占一半（默认）
    """
    n = np.maximum(np.asarray(counts, dtype=float), 1.0)
    K = len(n)
    terms = []

    if mode in ("count", "both"):
        terms.append(np.log2(n))
    if mode in ("margin", "both"):
        P = np.asarray(proto, dtype=float)
        D = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2)
        np.fill_diagonal(D, np.inf)
        margin = D.min(1)
        margin = np.maximum(margin, 1e-9)
        terms.append(np.log2(margin))

    # b_k = B + alpha * (mean(log) - log)，方向统一为"值越小 bit 越多"
    lg = np.mean(terms, axis=0)
    b = B + alpha * (lg.mean() - lg)
    for _ in range(20):
        b = np.clip(b, lo_bit, hi_bit)
        diff = B - b.mean()
        if abs(diff) < 1e-6:
            break
        b = b + diff
    return np.clip(b, lo_bit, hi_bit)


def theoretical_bits(counts, B, lo_bit=1, hi_bit=8):
    """按类频的最优 bit 分配（闭式解）。

    原型估计方差 ~ 1/n_k，量化重建误差 ~ 2^{-2 b_k}。在 sum b_k = K*B 下
    最小化 sum_k (1/n_k) * 2^{-2 b_k}，拉格朗日给出

        b_k = B + (1/2) * ( mean_j log2 n_j - log2 n_k )

    样本越少的类分到越多 bit。只用类计数，不引入额外通信。
    """
    n = np.maximum(np.asarray(counts, dtype=float), 1.0)
    lg = np.log2(n)
    b = B + 0.5 * (lg.mean() - lg)
    for _ in range(20):      # 重标定到均值恰好为 B（考虑裁剪）
        b = np.clip(b, lo_bit, hi_bit)
        diff = B - b.mean()
        if abs(diff) < 1e-6:
            break
        b = b + diff
    return np.clip(b, lo_bit, hi_bit)


def _schemes(K=10):
    """混合精度分配方案。head/mid/tail 各占 K/3，保证可对比平均 bit。"""
    h, m, t = K // 3, K // 3, K - 2 * (K // 3)
    def mk(bh, bm, bt):
        return [bh] * h + [bm] * m + [bt] * t
    return {
        "mix_h8m4t2": mk(8, 4, 2),
        "mix_h2m4t8": mk(2, 4, 8),
        "mix_h4m3t2": mk(4, 3, 2),
        "mix_h2m3t4": mk(2, 3, 4),
    }


# ------------------------------------------------------------------ 训练
def proto_accuracy(feat_q, proto, y_q):
    """最近原型分类（欧氏）。空类原型（全 0）自然不会被选中，故不特殊处理。"""
    d2 = (feat_q ** 2).sum(1)[:, None] - 2 * feat_q @ proto.T + (proto ** 2).sum(1)[None, :]
    return d2.argmin(1)


def extract_feats(model, X, bs=256):
    """用指定模型批量提取特征。"""
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(X), bs):
            out.append(model.features(X[s:s + bs]))
    return torch.cat(out).numpy()


def scalar_virtual_predict(P, Fq, K, d, vk, M=200, steps=400, seed=0, g=None):
    """ASC 主方案：每类一个标量方差，服务器本地生成虚拟特征并训练线性头。

    客户端只上传 mu_k 与 v_k（K 个标量），线性头在服务器端由虚拟特征训练
    得到，不占用通信。相比类全协方差（K*d*(d+1)/2 个参数）通信降约 d/2 倍。

    g: 可选的全局逐维方差（长度 d）。给出时按 Sigma_k = v_k * diag(g) 采样，
       即"类标量 × 全局对角"的混合形式——类标量刻画类间离散度差异，
       全局对角刻画维间尺度差异。g 复用全局白化尺度，不增加通信。

    注：距离分类（尺度加权最近原型）下该形式失效——尺度项直接充当类先验，
    使判定区域偏向 v_k 大的类。必须配合判别式训练，让分类器自行补偿。
    """
    rng = np.random.default_rng(seed)
    vk = np.maximum(np.asarray(vk, dtype=float), 1e-12)
    if g is None:
        gs = np.ones(d, dtype=float)
    else:
        gs = np.maximum(np.asarray(g, dtype=float).reshape(-1), 1e-12)
        if gs.shape[0] != d:
            gs = np.ones(d, dtype=float)
        else:
            # 关键：g 只能贡献"维度形状"，绝对幅度必须由 v_k 承载。
            # 直接用 sd_w^2 会把类内方差重复计入两次，虚拟特征被采到分布外，
            # 线性头随之失效（实测 overall 从 0.1922 掉到 0.1619）。
            gs = gs / gs.mean()
    Xs, ys = [], []
    for k in range(K):
        Z = P[k] + rng.standard_normal((M, d)) * np.sqrt(vk[k]) * np.sqrt(gs)
        Xs.append(Z)
        ys.append(np.full(M, k))
    X = np.vstack(Xs)
    yy = np.concatenate(ys)

    W = np.zeros((d, K))
    b = np.zeros(K)
    for _ in range(steps):
        lg = X @ W + b
        lg -= lg.max(1, keepdims=True)
        pr = np.exp(lg)
        pr /= pr.sum(1, keepdims=True)
        g = pr.copy()
        g[np.arange(len(yy)), yy] -= 1.0
        g /= len(yy)
        W -= 0.5 * (X.T @ g + 1e-4 * W)
        b -= 0.5 * g.sum(0)
    return (Fq @ W + b).argmax(1)


def ccvr_predict(Ftr, ytr, P, Fq, K, d, mode="full", M=100, steps=200, seed=0):
    """CCVR 式的协方差粒度对照：从类高斯采样虚拟特征，训练线性分类头。

    mode:
      "full"  类级全协方差（CCVR 原版，O(C d^2) 通信）
      "diag"  类级对角
      "iso"   类级各向同性（每类一个标量方差）

    用途：验证"协方差粒度越细，长尾下越差"这一论点。参数个数分别为
    d(d+1)/2、d、1，而尾类样本只有几十个，全协方差严重欠定。
    """
    rng = np.random.default_rng(seed)
    Xs, ys = [], []
    for k in range(K):
        idx = ytr == k
        if int(idx.sum()) < 20:
            continue
        Zk = Ftr[idx]
        S = np.cov(Zk.T) + 1e-6 * np.eye(d)
        if mode == "full":
            C = S
        elif mode == "diag":
            C = np.diag(np.diag(S))
        else:
            C = np.eye(d) * (np.trace(S) / d)
        try:
            L = np.linalg.cholesky(C)
        except np.linalg.LinAlgError:
            L = np.eye(d) * np.sqrt(max(np.trace(C) / d, 1e-8))
        Xs.append(P[k] + rng.standard_normal((M, d)) @ L.T)
        ys.append(np.full(M, k))
    if not Xs:
        return None
    X = np.vstack(Xs)
    yy = np.concatenate(ys)
    W = np.zeros((d, K))
    b = np.zeros(K)
    for _ in range(steps):
        lg = X @ W + b
        lg -= lg.max(1, keepdims=True)
        pr = np.exp(lg)
        pr /= pr.sum(1, keepdims=True)
        g = pr.copy()
        g[np.arange(len(yy)), yy] -= 1.0
        g /= len(yy)
        W -= 0.5 * (X.T @ g + 1e-4 * W)
        b -= 0.5 * g.sum(0)
    return (Fq @ W + b).argmax(1)


def group_acc(pred, y, K):
    o = {}
    for lo, hi, nm in [(0, K // 3, "head"), (K // 3, 2 * K // 3, "mid"), (2 * K // 3, K, "tail")]:
        m = (y >= lo) & (y < hi)
        o[nm] = float((pred[m] == y[m]).mean()) if m.any() else float("nan")
    o["overall"] = float((pred == y).mean())
    return o


def run(IF=100, alpha=0.1, R=60, E=1, n_clients=20, d=256, lr=0.02,
        bs=64, seed=0, quant_bits_list=(32, 8, 4, 3, 2, 1), eval_every=10,
        data_root="./_data", verbose=True, dataset="cifar10", n_classes=None,
        dump_path=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    K = n_classes if n_classes else (100 if dataset == "cifar100" else 10)
    (Xtr, ytr), (Xte, yte), sizes = lt_dataset(dataset, data_root, IF=IF, K=K, seed=seed)
    parts = dirichlet_partition(ytr, n_clients, alpha, K, seed=seed)

    # 预先把每个客户端的张量建好，避免每轮重复转换
    cl_data = []
    for idx in parts:
        cl_data.append((to_tensor(Xtr[idx]), torch.from_numpy(ytr[idx]).long()))

    Xte_t = to_tensor(Xte)
    Xtr_t = to_tensor(Xtr)
    yte_t = torch.from_numpy(yte).long()

    model = SimpleCNN(n_classes=K, d=d)
    results = []
    t0 = time.time()

    for r in range(R):
        local_states, local_n = [], []
        protos = np.zeros((K, d))
        counts = np.zeros(K)
        # 对齐原型：客户端在本地训练【之前】，用本轮起点（全局）模型提特征算类均值。
        # 这样原型与评估特征处于同一特征空间；若用训练后的本地模型提特征，各客户端
        # 特征空间漂移不同，加权平均后原型与全局空间错位（实测错配达原型范数 90%）。
        protos_g = np.zeros((K, d))
        counts_g = np.zeros(K)
        fsum = np.zeros(d)
        fsq = np.zeros(d)
        fn = 0
        align = r > 0          # 首轮起点模型是随机初始化，其原型无意义
        for i, (xi, yi) in enumerate(cl_data):
            if align:
                fg = extract_feats(model, xi)
                yg = yi.numpy()
                for k in range(K):
                    m = yg == k
                    if m.sum() > 0:
                        protos_g[k] += fg[m].mean(0) * m.sum()
                        counts_g[k] += m.sum()
                fsum += fg.sum(0)
                fsq += (fg ** 2).sum(0)
                fn += len(fg)
            local = SimpleCNN(n_classes=K, d=d)
            local.load_state_dict(model.state_dict())
            local.train()
            opt = torch.optim.SGD(local.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
            n = len(yi)
            for _ in range(E):
                perm = torch.randperm(n)
                for s in range(0, n, bs):
                    j = perm[s:s + bs]
                    if len(j) < 2:
                        continue
                    opt.zero_grad()
                    loss = F.cross_entropy(local(xi[j]), yi[j])
                    loss.backward()
                    opt.step()
            # 本地原型：该类特征均值
            local.eval()
            with torch.no_grad():
                feats = []
                for s in range(0, n, 256):
                    feats.append(local.features(xi[s:s + 256]))
                feats = torch.cat(feats).numpy()
            yi_np = yi.numpy()
            for k in range(K):
                m = yi_np == k
                if m.sum() > 0:
                    mu = feats[m].mean(0)
                    protos[k] += mu * m.sum()
                    counts[k] += m.sum()
            local_states.append({k_key: v.detach().clone() for k_key, v in local.state_dict().items()})
            local_n.append(n)

        # 服务器聚合模型（按样本数加权）
        tot = sum(local_n)
        agg = {}
        for key in local_states[0]:
            agg[key] = sum(st[k_key] * (n / tot) for st, n in zip(local_states, local_n)
                           for k_key in [key])
        model.load_state_dict(agg)

        # 聚合原型
        proto = np.zeros((K, d))
        for k in range(K):
            if counts[k] > 0:
                proto[k] = protos[k] / counts[k]
        proto_g = np.zeros((K, d))
        if align:
            for k in range(K):
                if counts_g[k] > 0:
                    proto_g[k] = protos_g[k] / counts_g[k]
        # 全局对角白化尺度：客户端上传特征的一阶/二阶矩，服务器聚合成逐维 std。
        # 各维尺度差异大时，未白化的欧氏距离被大尺度维主导。
        sd_w = None
        if align and fn > 0:
            mu_f = fsum / fn
            sd_w = np.sqrt(np.maximum(fsq / fn - mu_f ** 2, 1e-8))

        if (r + 1) % eval_every == 0 or r == R - 1:
            model.eval()
            with torch.no_grad():
                ft = []
                for s in range(0, len(Xte_t), 256):
                    ft.append(model.features(Xte_t[s:s + 256]))
                ft = torch.cat(ft).numpy()
                logits = model(Xte_t)
            pred_fc = logits.argmax(1).numpy()
            # 训练集特征：每个评估轮都要（vk 类标量各轮都用），末轮另供协方差/ASC 使用
            ftr = extract_feats(model, Xtr_t)
            row = {"round": r + 1, "fc": group_acc(pred_fc, yte, K),
                   "sec": round(time.time() - t0, 1)}
            for b in quant_bits_list:
                pq = proto if b >= 32 else quantize_classes(proto, counts, b)
                pred = proto_accuracy(ft, pq, yte)
                row[f"q{b}"] = group_acc(pred, yte, K)
            for nm, bv in _schemes(K).items():
                pq = quantize_per_class(proto, counts, bv)
                pred = proto_accuracy(ft, pq, yte)
                g = group_acc(pred, yte, K)
                g["avg_bits"] = float(np.mean(bv))
                row[nm] = g
            # 理论最优分配：与均匀分配同等预算
            for B in (2, 3, 4):
                th = theoretical_bits(counts, B)
                pq = quantize_per_class(proto, counts, th)
                pred = proto_accuracy(ft, pq, yte)
                g = group_acc(pred, yte, K)
                g["avg_bits"] = float(th.mean())
                g["bits_vec"] = [round(float(v), 2) for v in th]
                row[f"th{B}"] = g
            # 脆弱度分配（噪声/裕度）
            for B in (3, 4):
                for mode, tag in [("margin", "mg"), ("both", "fb")]:
                    fb = fragility_bits(proto, counts, B, mode=mode)
                    pq = quantize_per_class(proto, counts, fb)
                    pred = proto_accuracy(ft, pq, yte)
                    g = group_acc(pred, yte, K)
                    g["avg_bits"] = float(fb.mean())
                    g["bits_vec"] = [round(float(v), 2) for v in fb]
                    row[f"{tag}{B}"] = g
            # 虚拟特征规模：K 大时按比例缩小，控制单轮评估开销
            _VM = 200 if K <= 10 else 40
            _VS = 400 if K <= 10 else 150
            # ---- 对齐原型（客户端用起点全局模型提特征）----
            if align:
                for b in (32, 4, 3, 2):
                    pq = proto_g if b >= 32 else quantize_classes(proto_g, counts, b)
                    row[f"g{b}"] = group_acc(proto_accuracy(ft, pq, yte), yte, K)
                for b in (4, 3, 2):      # sigma 范围
                    pq = quantize_classes(proto_g, counts, b, scheme="sigma")
                    row[f"gs{b}"] = group_acc(proto_accuracy(ft, pq, yte), yte, K)
                for B in (3, 4):         # bit 分配（对齐原型上是否仍有效）
                    for fn, tag in [(theoretical_bits, "th"), (fragility_bits, "fb")]:
                        bv = fn(counts, B) if tag == "th" else fn(proto_g, counts, B, mode="both")
                        pq = quantize_per_class(proto_g, counts, bv)
                        g = group_acc(proto_accuracy(ft, pq, yte), yte, K)
                        g["avg_bits"] = float(bv.mean())
                        g["bits_vec"] = [round(float(v), 2) for v in bv]
                        row[f"g{tag}{B}"] = g
            # ---- 协方差粒度对照（CCVR 式：类高斯采样 + 线性头）----
            # 只在最终轮做，避免拖慢每轮评估
            if align and r == R - 1:
                for mode in ("full", "diag", "iso"):
                    pc = ccvr_predict(ftr, ytr, proto_g, ft, K, d, mode=mode,
                                         M=_VM, steps=_VS, seed=r)
                    if pc is not None:
                        row[f"cv_{mode}"] = group_acc(pc, yte, K)
            # 局部原型 + sigma 范围（分离"对齐"与"范围"两个因素）
            for b in (4, 3):
                pq = quantize_classes(proto, counts, b, scheme="sigma")
                row[f"ls{b}"] = group_acc(proto_accuracy(ft, pq, yte), yte, K)
            # 对齐原型 + 分位数量化（实测最优范围）
            if align:
                for b in (32, 4, 3):
                    pq = proto_g if b >= 32 else quantize_classes(
                        proto_g, counts, b, scheme="pct")
                    row[f"gp{b}"] = group_acc(proto_accuracy(ft, pq, yte), yte, K)
                # 再叠全局对角白化（量化在原始坐标做，白化只作用于分类器）
                if sd_w is not None:
                    Fw, Pw = ft / sd_w, proto_g / sd_w
                    row["gw32"] = group_acc(proto_accuracy(Fw, Pw, yte), yte, K)
                    for b in (4, 3, 2):
                        pq = quantize_classes(proto_g, counts, b, scheme="pct")
                        row[f"gw{b}"] = group_acc(
                            proto_accuracy(Fw, pq / sd_w, yte), yte, K)
                # ---- 类标量：每类只需 1 个尺度，共 K 个参数 ----
                vk = np.array([float(ftr[ytr == k].var()) if counts[k] > 0 else 1.0
                               for k in range(K)])
                vk = np.maximum(vk, 1e-8)
                # (a) 距离分类形式：实测失效（尺度项充当类先验），保留作对照
                row["gin32"] = group_acc(
                    gauss_scalar_predict(ft, proto_g, vk, K, d, False), yte, K)
                # (b) ASC 主方案：服务器本地生成虚拟特征 + 训练线性头，头不占通信
                if r == R - 1:
                    row["av_exact"] = group_acc(
                        scalar_virtual_predict(proto_g, ft, K, d, vk,
                                               M=_VM, steps=_VS, seed=r), yte, K)
                    for b in (4, 2):
                        vq = quantize_log_scalar(vk, b)
                        row[f"av{b}"] = group_acc(
                            scalar_virtual_predict(proto_g, ft, K, d, vq,
                                                   M=_VM, steps=_VS, seed=r), yte, K)
                        pq = quantize_classes(proto_g, counts, b, scheme="pct")
                        row[f"avq{b}"] = group_acc(
                            scalar_virtual_predict(pq, ft, K, d, vq,
                                                   M=_VM, steps=_VS, seed=r), yte, K)
                    # (c) 经验贝叶斯收缩：低样本类的 v_k 向全局方差收缩
                    #     v_k^s = (n_k v_k + tau v_glob) / (n_k + tau)，tau 取 d
                    #     rho_k = n_k/d 小时自动退化为全局共享方差
                    nz = counts > 0
                    if nz.any():
                        v_glob = float(np.average(vk[nz], weights=counts[nz]))
                        tau = float(max(d, 1))
                        vk_shr = np.where(
                            nz, (counts * vk + tau * v_glob) / (counts + tau), v_glob)
                        vqs = quantize_log_scalar(vk_shr, 4)
                        row["avs4"] = group_acc(
                            scalar_virtual_predict(proto_g, ft, K, d, vqs,
                                                   M=_VM, steps=_VS, seed=r), yte, K)
                        # (d) 混合：类标量 x 全局逐维方差（复用 sd_w，不增通信）
                        if sd_w is not None:
                            gvar = sd_w ** 2
                            row["avh4"] = group_acc(
                                scalar_virtual_predict(
                                    proto_g, ft, K, d, quantize_log_scalar(vk, 4),
                                    M=_VM, steps=_VS, seed=r, g=gvar), yte, K)
                            row["avhs4"] = group_acc(
                                scalar_virtual_predict(
                                    proto_g, ft, K, d, vqs,
                                    M=_VM, steps=_VS, seed=r, g=gvar), yte, K)
                        # (e) rho 门控：rho_k = n_k/d 低于阈值时，该类整类退到全局形状，
                        #     不用类标量。理由：n_k 太小时 v_k 的估计噪声压过信号，
                        #     乘进去只会污染虚拟特征。tau=2 即「样本数不足 2d 就不信类方差」。
                        rho = counts / float(max(d, 1))
                        gate = rho >= 2.0
                        # 注意：关闭门控时必须退到「全局方差 v_glob」，不能填 1.0。
                        # 特征各维方差是几十的量级，填 1.0 会把虚拟特征挤在原型附近，
                        # 线性头退化为最近原型分类，尾部直接崩塌（实测 tail 0.0025）。
                        vk_gate = np.where(gate, quantize_log_scalar(vk, 4), v_glob)
                        if sd_w is not None:
                            row["avg4"] = group_acc(
                                scalar_virtual_predict(
                                    proto_g, ft, K, d, vk_gate,
                                    M=_VM, steps=_VS, seed=r, g=sd_w ** 2), yte, K)
                        row["aven4"] = group_acc(
                            scalar_virtual_predict(
                                proto_g, ft, K, d, vk_gate,
                                M=_VM, steps=_VS, seed=r), yte, K)
            if r == R - 1 and dump_path:
                try:
                    np.savez_compressed(
                        dump_path,
                        ft=ft, ftr=ftr, proto=proto, proto_g=proto_g,
                        counts=counts, yte=yte, ytr=ytr,
                        K=np.int64(K), d=np.int64(d),
                        IF=np.int64(IF), alpha=np.float64(alpha),
                        seed=np.int64(seed), E=np.int64(E))
                except Exception as _e:
                    print(f"  (dump 失败: {_e})", flush=True)
            results.append(row)
            if verbose:
                line = f"R{r+1:3d} fc={row['fc']['overall']:.4f} | "
                line += " ".join(f"q{b}:{row[f'q{b}']['overall']:.4f}/{row[f'q{b}']['tail']:.4f}"
                                 for b in quant_bits_list if f"q{b}" in row)
                print(line, flush=True)

    return {"IF": IF, "alpha": alpha, "sizes": sizes, "R": R, "seed": seed,
            "n_clients": n_clients, "results": results,
            "empty_clients": int(sum(1 for p in parts if len(np.unique(ytr[p])) < K)),
            "params": sum(p.numel() for p in SimpleCNN(n_classes=K, d=d).parameters())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--IF", type=int, default=100)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--rounds", type=int, default=60)
    ap.add_argument("--epochs", type=int, default=5, help="number of local epochs (5 in the default configuration)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clients", type=int, default=20)
    ap.add_argument("--out", default="results/fl_lt_true")
    ap.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100"])
    ap.add_argument("--dim", type=int, default=256, help="特征维 d")
    ap.add_argument("--data-root", default="./_data")
    a = ap.parse_args()

    n_cls = 100 if a.dataset == "cifar100" else 10
    tag_ds = a.dataset.replace("cifar", "c")
    print(f"真实 FL-LT 实验 | {a.dataset}-LT IF={a.IF} alpha={a.alpha} "
          f"clients={a.clients} rounds={a.rounds} E={a.epochs} d={a.dim} seed={a.seed}")
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(
        a.out,
        f"{tag_ds}_IF{a.IF}_a{a.alpha}_d{a.dim}_s{a.seed}_E{a.epochs}_v2.json")
    dump = os.path.splitext(path)[0] + ".npz"

    res = run(IF=a.IF, alpha=a.alpha, R=a.rounds, E=a.epochs,
              n_clients=a.clients, seed=a.seed, d=a.dim,
              dataset=a.dataset, n_classes=n_cls, data_root=a.data_root,
              dump_path=dump)
    json.dump(res, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print(f"\n类样本数: {res['sizes']}")
    print(f"缺失类的客户端: {res['empty_clients']}/{a.clients}")
    print(f"模型参数量: {res['params']:,}")
    print("\n最终轮精度（overall / head / mid / tail）")
    last = res["results"][-1]
    print(f"{'方案':10s} {'overall':>8s} {'head':>8s} {'mid':>8s} {'tail':>8s}")
    print(f"{'FC层':10s} {last['fc']['overall']:8.4f} {last['fc']['head']:8.4f} "
          f"{last['fc']['mid']:8.4f} {last['fc']['tail']:8.4f}")
    base = last.get("q32")
    for b in [32, 8, 4, 3, 2, 1]:
        k = f"q{b}"
        if k not in last:
            continue
        g = last[k]
        tag = ""
        if base and b < 32:
            dt = (g["tail"] - base["tail"]) / base["tail"] * 100 if base["tail"] > 0 else 0
            do = (g["overall"] - base["overall"]) / base["overall"] * 100 if base["overall"] > 0 else 0
            tag = f"   Δtail {dt:+.1f}%  Δoverall {do:+.1f}%"
        print(f"{'q'+str(b)+'bit':10s} {g['overall']:8.4f} {g['head']:8.4f} "
              f"{g['mid']:8.4f} {g['tail']:8.4f}{tag}")

    mix = [(nm, last[nm]) for nm in _schemes(10) if nm in last]
    if mix:
        print(f"\n混合精度分配（head 0-2 / mid 3-5 / tail 6-9）")
        print(f"{'方案':14s} {'avg_bit':>7s} {'overall':>8s} {'head':>8s} {'mid':>8s} {'tail':>8s}")
        for nm, g in mix:
            print(f"{nm:14s} {g['avg_bits']:7.1f} {g['overall']:8.4f} {g['head']:8.4f} "
                  f"{g['mid']:8.4f} {g['tail']:8.4f}")

    ths = [(f"th{B}", last[f"th{B}"]) for B in (2, 3, 4) if f"th{B}" in last]
    if ths:
        print(f"\n理论最优分配 vs 均匀分配（同等预算）")
        print(f"{'预算':>4s} {'均匀 overall':>12s} {'理论 overall':>12s} {'Δ':>8s} "
              f"{'均匀 tail':>10s} {'理论 tail':>10s} {'Δ':>8s}")
        for nm, g in ths:
            B = int(nm[2:])
            uni = last.get(f"q{B}")
            if not uni:
                continue
            _d = lambda a, b: (a - b) / b * 100 if b > 0 else float("nan")
            print(f"{B:4d} {uni['overall']:12.4f} {g['overall']:12.4f} "
                  f"{_d(g['overall'], uni['overall']):+7.1f}% "
                  f"{uni['tail']:10.4f} {g['tail']:10.4f} "
                  f"{_d(g['tail'], uni['tail']):+7.1f}%")
        print(f"  分到的 bit（B=3）: {ths[1][1].get('bits_vec') if len(ths) > 1 else '—'}")

    fr = [(k, last[k]) for k in ("mg3", "fb3", "mg4", "fb4") if k in last]
    if fr:
        print(f"\n脆弱度分配（噪声/裕度）vs 均匀 vs 类频")
        print(f"{'方案':10s} {'avg_bit':>7s} {'overall':>8s} {'head':>8s} {'mid':>8s} {'tail':>8s}")
        for k, g in fr:
            print(f"{k:10s} {g['avg_bits']:7.1f} {g['overall']:8.4f} {g['head']:8.4f} "
                  f"{g['mid']:8.4f} {g['tail']:8.4f}")
        for k, g in fr:
            B = int(k[-1])
            uni = last.get(f"q{B}")
            if uni:
                _d = lambda a, b: (a - b) / b * 100 if b > 0 else float("nan")
                print(f"  {k} vs 均匀{B}bit: Δoverall {_d(g['overall'], uni['overall']):+.1f}%"
                      f"  Δtail {_d(g['tail'], uni['tail']):+.1f}%")
    print(f"\n-> {path}")


if __name__ == "__main__":
    main()

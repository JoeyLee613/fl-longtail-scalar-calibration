"""ASC server: Align + Scale + Compress.

Protocol
--------
1. Phase 1 -- ordinary FedAvg rounds.  Nothing is uploaded except model weights.
2. Phase 2 -- the final global model is broadcast once more (it already is part
   of the normal round), and every client evaluates *that* model on its local
   data to obtain per-class statistics:

       mu_k  in R^d          (aligned prototype, no coordinate mismatch)
       v_k   in R            (single isotropic within-class variance)
       n_k   in N            (class count)

   Uploading (mu_k, v_k, n_k) costs K*(d+1)+K floats instead of the
   K*d*(d+1)/2 floats a full covariance needs -- a factor of ~d/2.
3. Phase 3 -- the server aggregates, quantises to ``--asc_bits``, draws virtual
   features from N(mu_k, v_k I) and retrains the linear head on the balanced
   virtual set.
"""
import copy
import time

import numpy as np
import torch
import torch.nn as nn

from flcore.clients.clientasc import clientASC
from flcore.servers.serverbase import Server


def quantize_log_scalar(v, bits):
    """Log-domain uniform quantisation of a per-class scalar array."""
    v = np.maximum(np.asarray(v, dtype=np.float64), 1e-12)
    if bits >= 32:
        return v
    lv = np.log2(v)
    lo, hi = lv.min(), lv.max()
    if hi - lo < 1e-12:
        return v
    levels = (1 << bits) - 1
    q = np.round((lv - lo) / (hi - lo) * levels)
    return np.power(2.0, lo + q / levels * (hi - lo))


def quantize_log_rows(V, bits):
    """Log-domain uniform quantisation of a (K, d) variance matrix.

    All classes/dimensions share one [min, max] range in the log2 domain so that
    the decoder needs no side information beyond a single (lo, hi) pair.
    """
    V = np.maximum(np.asarray(V, dtype=np.float64), 1e-12)
    if bits >= 32:
        return V
    lv = np.log2(V)
    lo, hi = lv.min(), lv.max()
    if hi - lo < 1e-12:
        return V
    levels = (1 << bits) - 1
    q = np.round((lv - lo) / (hi - lo) * levels)
    return np.power(2.0, lo + q / levels * (hi - lo))


def quantize_rows(P, bits):
    """Per-class min-max quantisation of the prototype matrix."""
    P = np.asarray(P, dtype=np.float64).copy()
    if bits >= 32:
        return P
    levels = (1 << bits) - 1
    for k in range(P.shape[0]):
        lo, hi = P[k].min(), P[k].max()
        if hi - lo < 1e-12:
            continue
        q = np.round((P[k] - lo) / (hi - lo) * levels)
        P[k] = lo + q / levels * (hi - lo)
    return P


def train_head(X, y, K, d, epochs=50, bs=256, lr=0.01, seed=0, opt_name="adam",
               init=None):
    torch.manual_seed(seed)
    head = nn.Linear(d, K)
    nn.init.zeros_(head.bias)
    if init is not None:
        # warm start from the federated classifier instead of random init,
        # matching how CCVR retrains its head
        with torch.no_grad():
            head.weight.copy_(init[0])
            head.bias.copy_(init[1])
    if opt_name == "sgd":
        opt = torch.optim.SGD(head.parameters(), lr=lr, momentum=0.9)
    else:
        opt = torch.optim.Adam(head.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    Xt = torch.from_numpy(X).float()
    yt = torch.from_numpy(y).long()
    n = Xt.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = crit(head(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
    return head


class FedASC(Server):

    def __init__(self, args, times):
        super().__init__(args, times)

        self.bits = int(getattr(args, "asc_bits", 4))
        self.num_vr = int(getattr(args, "asc_num_vr", 200))
        self.head_epochs = int(getattr(args, "asc_head_epochs", 50))
        self.head_lr = float(getattr(args, "asc_head_lr", 0.01))
        self.head_opt = str(getattr(args, "asc_head_opt", "adam")).lower()
        self.head_init = str(getattr(args, "asc_head_init", "scratch")).lower()
        self.gran = str(getattr(args, "asc_gran", "scalar"))
        self.between = int(getattr(args, "asc_between", 0))
        self.tau = float(getattr(args, "asc_tau", 0.0))
        # zero-upload (FedNPC-style) granularity.
        # 2026-12-03 重写：不再在噪声上重训头（噪声不含类信息，会把权重的方向推到 0），
        # 改为「保留联邦头方向、只按类校正尺度」，详见 _zero_upload_calibrate 的 docstring。
        raw = str(getattr(args, "asc_zero_sigmas", "1.0"))
        self.zero_sigmas = [float(s) for s in raw.split(",") if s.strip()]
        # 校正步数（旧参数名 asc_zero_epochs 保留兼容，语义已改为迭代次数）
        raw_i = str(getattr(args, "asc_zero_iters", "")).strip() \
            or str(getattr(args, "asc_zero_epochs", "")).strip()
        self.zero_iters = ([int(s) for s in raw_i.split(",") if s.strip()]
                           if raw_i else [4])
        # 兼容旧代码里可能引用的名字
        self.zero_epochs = self.zero_iters

        self.set_slow_clients()
        self.set_clients(clientASC)

        print(f"\nJoin ratio / total clients: {self.join_ratio} / {self.num_clients}")
        print("Finished creating server and clients.")
        self.Budget = []
        self.asc_stats = {}

    # ------------------------------------------------------------------ train
    def train(self):
        for i in range(self.global_rounds + 1):
            s_t = time.time()
            self.selected_clients = self.select_clients()
            self.send_models()

            if i % self.eval_gap == 0:
                print(f"\n-------------Round number: {i}-------------")
                self.evaluate()

            for client in self.selected_clients:
                client.train()

            self.receive_models()
            self.aggregate_parameters()

            self.Budget.append(time.time() - s_t)
            print('-' * 25, 'time cost', '-' * 25, self.Budget[-1])

            if self.auto_break and self.check_done(acc_lss=[self.rs_test_acc], top_cnt=self.top_cnt):
                break

        print("\n=== Phase 2: ASC calibration ===")
        self._asc_calibrate()

        print("\nAverage time cost per round.")
        if len(self.Budget) > 1:
            print(sum(self.Budget[1:]) / len(self.Budget[1:]))
        self.save_results()
        self.save_global_model()

    # ------------------------------------------------------------- calibration
    def _asc_calibrate(self):
        if self.gran == "zero":
            self._zero_upload_calibrate()
            return
        # broadcast the final global model so every client calibrates in the
        # *same* coordinate system (this broadcast already happens each round,
        # so the alignment costs zero extra communication)
        self.send_models()

        K = self.num_classes
        mus, vars_, cnts = [], [], []
        for client in self.clients:
            mu, var, cnt = client.calibrate(gran=self.gran)
            mus.append(mu)
            vars_.append(var)
            cnts.append(cnt)

        mus = np.stack(mus)          # (C, K, d)
        vars_ = np.stack(vars_)      # (C, K, d)  -- constant along d when scalar
        cnts = np.stack(cnts)        # (C, K)

        total = cnts.sum(0)                                   # (K,)
        d = mus.shape[2]

        mu_g = np.zeros((K, d), dtype=np.float64)
        var_g = np.zeros((K, d), dtype=np.float64)
        seen = np.zeros(K, dtype=bool)

        _acc_w, _acc_b = [], []
        for k in range(K):
            n_k = total[k]
            if n_k == 0:
                continue
            seen[k] = True
            w = cnts[:, k] / n_k
            mu_g[k] = (mus[:, k, :] * w[:, None]).sum(0)

            # pooled within-class variance (weighted by n_c - 1)
            if self.gran == "scalar":
                num, den = 0.0, 0.0
                for c in range(cnts.shape[0]):
                    n_ck = cnts[c, k]
                    if n_ck > 1:
                        num += (n_ck - 1) * float(vars_[c, k, 0])
                        den += (n_ck - 1)
                var_g[k] = (num / den) if den > 0 else 0.0
            else:
                num = np.zeros(d, dtype=np.float64)
                den = 0.0
                for c in range(cnts.shape[0]):
                    n_ck = cnts[c, k]
                    if n_ck > 1:
                        num += (n_ck - 1) * vars_[c, k]
                        den += (n_ck - 1)
                var_g[k] = (num / den) if den > 0 else 0.0

            # ---- between-client mean dispersion
            # Under non-IID splits every client only sees a *subset* of a class,
            # so the pooled within-client variance systematically underestimates
            # the true class variance: the spread between the per-client means is
            # missing.  The law of total variance gives
            #     Var_total = E[Var_within] + Var_between,
            # and the second term is free -- the per-client means mu_ck are
            # already uploaded for the mean aggregation, so no extra bits are
            # spent.  CCVR pays d(d+1)/2 numbers per class for the same
            # information; here it is a by-product of the mean aggregation.
            if self.between:
                if self.gran == "scalar":
                    disp = 0.0
                    for c in range(cnts.shape[0]):
                        n_ck = cnts[c, k]
                        if n_ck > 0:
                            diff = mus[c, k, :] - mu_g[k]
                            disp += (n_ck / n_k) * float(np.mean(diff * diff))
                    _acc_w.append(float(np.mean(var_g[k]))); _acc_b.append(float(np.mean(disp)))
                    var_g[k] += disp
                else:
                    disp = np.zeros(d, dtype=np.float64)
                    for c in range(cnts.shape[0]):
                        n_ck = cnts[c, k]
                        if n_ck > 0:
                            diff = mus[c, k, :] - mu_g[k]
                            disp += (n_ck / n_k) * (diff * diff)
                    _acc_w.append(float(np.mean(var_g[k]))); _acc_b.append(float(np.mean(disp)))
                    var_g[k] += disp

        # ---- quantisation (the "Compress" step)
        if self.between and _acc_w:
            wm, bm = float(np.mean(_acc_w)), float(np.mean(_acc_b))
            print(f"[ASC] variance: within={wm:.4f} between={bm:.4f} "
                  f"-> total={wm+bm:.4f} (between share {100*bm/max(wm+bm,1e-12):.1f}%)")
        mu_q = quantize_rows(mu_g, self.bits)
        if self.gran == "scalar":
            var_q = quantize_log_scalar(var_g[:, 0], self.bits)
            var_q = np.repeat(var_q[:, None], d, axis=1)
        else:
            var_q = quantize_log_rows(var_g, self.bits)

        # ---- communication accounting
        k_valid = int(seen.sum())
        asc_bits = k_valid * (d * self.bits + 2 * 32) + k_valid * self.bits + k_valid * 32
        if self.gran != "scalar":
            asc_bits += k_valid * d * self.bits
        ccvr_bits = k_valid * (d * (d + 1) // 2) * 32
        self.asc_stats = {
            "K": k_valid, "d": d, "bits": self.bits, "gran": self.gran,
            "asc_bytes": asc_bits / 8, "ccvr_bytes": ccvr_bits / 8,
            "ratio": ccvr_bits / max(asc_bits, 1),
            "counts": total.tolist(),
            "rho": (total / float(d)).tolist(),
        }
        print(f"[ASC] bits={self.bits} gran={self.gran} d={d} K={k_valid} | "
              f"ASC {asc_bits/8:.0f} B vs full-cov {ccvr_bits/8:.0f} B "
              f"(x{ccvr_bits/max(asc_bits,1):.0f} smaller)")

        # ---- virtual features and head retraining
        # 虚拟样本预算分配：每类 m_k ∝ n_k^tau
        #   tau = 0 -> 完全均衡（每个类同样多，会压制头部类）
        #   tau = 1 -> 完全按真实类频（头部不变，尾部几乎不救）
        # 中间值给出「保头部 / 救尾部」的连续权衡，且不增加任何通信。
        if self.tau > 0:
            wts = np.power(np.maximum(total.astype(np.float64), 1.0), self.tau)
        else:
            wts = np.ones(K, dtype=np.float64)
        wts = np.where(seen, wts, 0.0)
        if wts.sum() <= 0:
            wts = seen.astype(np.float64)
        wts = wts / wts.sum()
        budget = int(self.num_vr) * max(int(seen.sum()), 1)   # 总预算与完全均衡一致

        rng = np.random.default_rng(0)
        Xs, ys = [], []
        for k in range(K):
            if not seen[k]:
                continue
            m_k = max(1, int(round(budget * wts[k])))
            if self.gran == "scalar":
                sd = np.sqrt(max(float(var_q[k, 0]), 1e-12))
                Xs.append(mu_q[k] + sd * rng.standard_normal((m_k, d)))
            else:
                sd = np.sqrt(np.maximum(var_q[k], 1e-12))
                Xs.append(mu_q[k] + sd[None, :] * rng.standard_normal((m_k, d)))
            ys.append(np.full(m_k, k))
        if self.tau > 0:
            print(f"[ASC] tau={self.tau:.2f} virtual budget={budget} "
                  f"(min/class={min(max(1,int(round(budget*wts[k]))) for k in range(K) if seen[k])}, "
                  f"max/class={max(int(round(budget*wts[k])) for k in range(K) if seen[k])})")
        X = np.vstack(Xs).astype(np.float32)
        y = np.concatenate(ys).astype(np.int64)

        _init = None
        if self.head_init == "global":
            _old = getattr(self.global_model, "fc", None)
            if _old is not None:
                _init = (_old.weight.detach().clone().cpu(),
                         _old.bias.detach().clone().cpu())
                print("[ASC] head warm-started from the federated classifier")

        head = train_head(X, y, K, d, epochs=self.head_epochs,
                          lr=self.head_lr, seed=0, opt_name=self.head_opt,
                          init=_init)

        with torch.no_grad():
            new_fc = nn.Linear(d, K)
            new_fc.weight.copy_(head.weight)
            new_fc.bias.copy_(head.bias)

            # keep the original head for unseen classes
            old_fc = getattr(self.global_model, "fc", None)
            if old_fc is not None:
                for k in range(K):
                    if not seen[k]:
                        new_fc.weight[k].copy_(old_fc.weight[k])
                        new_fc.bias[k].copy_(old_fc.bias[k])

        self.global_model.fc = new_fc
        self.asc_stats["vr_per_class"] = self.num_vr
        print("[ASC] evaluate after calibration")
        self.evaluate()
    # ------------------------------------------------- zero upload (FedNPC)
    def _zero_upload_calibrate(self):
        """Granularity index 0: the client uploads *nothing at all*.

        Mechanism (after FedNPC, Gao et al., CVPRF 2026): the server keeps the
        *direction* of the federated classifier and corrects only the *scale* of
        each class's decision function,

            logit_k(x) <- s_k * (w_k . x + b_k),

        so that every class owns the same share of the decision space.  The
        scales are fitted on isotropic noise x ~ N(0, sigma^2 I_d) by measuring,
        for each class, the predicted mass on that noise,

            p_hat_k = P(argmax_j s_j (w_j . x + b_j) = k),

        and updating multiplicatively ``s_k <- s_k * (target / p_hat_k)**alpha``
        with ``target = 1/K``.  Over-predicted (head) classes shrink, the
        under-predicted (tail) grow.  Nothing but noise is used, so the uplink
        stays at zero bytes.

        Why not retrain the head on the noise?  A noise set with uniform labels
        carries *no* class information: gradient descent on it drives the weights
        towards zero and destroys the head (measured: overall collapses to
        ~0.09-0.17 and head accuracy falls to at or below chance).  That is a
        broken baseline, not a competitive one, so the scale-only correction
        above is used instead; the learned directions are preserved by
        construction.

        Both ``sigma`` and the number of correction steps are swept, because
        neither is identifiable from the protocol: FedNPC reports unit noise in a
        *normalised*-feature space, while our CNN features are unnormalised ReLU
        outputs.  The reference-default cell (first sigma, first step count) is the
        model recorded in the h5 curve; the oracle-best cell is reported
        separately and must be labelled as a charitable upper bound.
        """
        K = self.num_classes
        old_fc = getattr(self.global_model, "fc", None)
        if old_fc is None:
            print("[ZERO] no fc layer found, skipping calibration")
            return
        d = int(old_fc.in_features)
        W0 = old_fc.weight.detach().clone().cpu()
        b0 = old_fc.bias.detach().clone().cpu()

        m = int(self.num_vr)          # virtual samples per class (balanced)
        budget = m * K

        self.asc_stats = {
            "K": K, "d": d, "bits": 0, "gran": "zero",
            "asc_bytes": 0.0, "ccvr_bytes": K * (d * (d + 1) // 2) * 32 / 8,
            "ratio": float("inf"),
            "counts": [m] * K,
            "rho": [float(m) / d] * K,
        }
        print(f"[ZERO] zero-upload calibration (scale-only, no head retraining): "
              f"K={K} d={d} probe={max(budget, 20000)} sigmas={self.zero_sigmas} "
              f"steps={self.zero_iters}")

        def mass_on_noise(W, b, sigma, n, rng):
            """Predicted class mass of the head on N(0, sigma^2 I_d) noise."""
            X = sigma * rng.standard_normal((n, d)).astype(np.float32)
            logits = X @ W.numpy().T + b.numpy()[None, :]
            pred = logits.argmax(1)
            cnt = np.bincount(pred, minlength=K).astype(np.float64)
            return cnt / cnt.sum()

        n_probe = max(budget, 20000)
        rows = []
        default_W, default_b = None, None
        first_cfg = (self.zero_sigmas[0], self.zero_iters[0])

        for n_it in self.zero_iters:
            for sig in self.zero_sigmas:
                rng = np.random.default_rng(0)   # fixed: the noise is a probe, not a sample
                s = np.ones(K, dtype=np.float32)
                p0 = mass_on_noise(W0, b0, sig, n_probe, np.random.default_rng(0))
                p_hat = p0
                for _ in range(int(n_it)):
                    # 对数域限幅更新：单步最多放大/缩小 e^1≈2.7 倍，避免最优类
                    # （p_hat 可低至 1e-6）一步被放大上千倍而震荡
                    delta = 0.5 * (np.log(1.0 / K) - np.log(np.maximum(p_hat, 1e-12)))
                    delta = np.clip(delta, -1.0, 1.0).astype(np.float32)
                    s = s * np.exp(delta)
                    # 只关心相对尺度：按几何均值归一并限幅
                    s = s / max(float(np.exp(np.log(np.maximum(s, 1e-12)).mean())), 1e-6)
                    s = np.clip(s, 1e-3, 1e3).astype(np.float32)
                    p_hat = mass_on_noise(W0 * s[:, None], b0 * s, sig, n_probe, rng)

                Wc = (W0 * torch.from_numpy(s)[:, None]).clone()
                bc = (b0 * torch.from_numpy(s)).clone()

                with torch.no_grad():
                    new_fc = nn.Linear(d, K)
                    new_fc.weight.copy_(Wc)
                    new_fc.bias.copy_(bc)
                self.global_model.fc = new_fc
                if default_W is None:
                    default_W, default_b = Wc, bc

                # evaluate without polluting the recorded curves
                n_test = len(self.rs_test_acc)
                n_glob = len(self.rs_global_acc)
                n_head = len(self.rs_head_acc)
                n_mid = len(self.rs_middle_acc)
                n_tail = len(self.rs_tail_acc)
                self.evaluate()
                overall = self.rs_global_acc[-1]
                head_a = self.rs_head_acc[-1]
                mid_a = self.rs_middle_acc[-1]
                tail_a = self.rs_tail_acc[-1]
                del self.rs_test_acc[n_test:]
                del self.rs_global_acc[n_glob:]
                del self.rs_head_acc[n_head:]
                del self.rs_middle_acc[n_mid:]
                del self.rs_tail_acc[n_tail:]

                # how uniform did the predicted mass become? 1.0 = perfectly flat
                flat_before = float(p0.max() / max(p0.min(), 1e-9))
                flat_after = float(p_hat.max() / max(p_hat.min(), 1e-9))
                rows.append({"sigma": float(sig), "iters": int(n_it),
                             "overall": float(overall), "head": float(head_a),
                             "mid": float(mid_a), "tail": float(tail_a),
                             "mass_spread_before": flat_before,
                             "mass_spread_after": flat_after,
                             "scale_min": float(s.min()), "scale_max": float(s.max())})
                print(f"[ZERO] sigma={sig:g} iters={n_it} "
                      f"overall={overall:.4f} head={head_a:.4f} "
                      f"mid={mid_a:.4f} tail={tail_a:.4f} "
                      f"mass_spread={flat_before:.1f}->{flat_after:.1f}")

        self.asc_stats["zero_rows"] = rows
        self.asc_stats["zero_sigmas"] = self.zero_sigmas
        self.asc_stats["zero_iters"] = self.zero_iters
        self.asc_stats["zero_mechanism"] = "scale-only (direction preserved)"
        best = max(rows, key=lambda r: (r["overall"], r["tail"]))
        self.asc_stats["zero_best_sigma"] = best["sigma"]
        self.asc_stats["zero_best_iters"] = best["iters"]
        print(f"[ZERO] best config sigma={best['sigma']:g} iters={best['iters']} "
              f"overall={best['overall']:.4f} tail={best['tail']:.4f}")
        print("[ZERO] note: the grid is selected on the test split, so this is a "
              "*charitable upper bound* for the zero-upload baseline; the "
              "reference-default entry is sigma="
              f"{first_cfg[0]:g}, iters={first_cfg[1]}")

        # keep the default (first) cell as the recorded model, so the h5 curve
        # corresponds to the reference setting rather than the oracle
        with torch.no_grad():
            new_fc = nn.Linear(d, K)
            new_fc.weight.copy_(default_W)
            new_fc.bias.copy_(default_b)
        self.global_model.fc = new_fc
        self.asc_stats["vr_per_class"] = m
        print("[ASC] evaluate after calibration (gran=zero, sigma="
              f"{self.zero_sigmas[0]:g}, iters={self.zero_iters[0]})")
        self.evaluate()

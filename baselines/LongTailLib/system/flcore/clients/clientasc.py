"""Client for ASC: Align + Scale + Compress.

Two entry points:
  * ``train()``     -- plain local SGD, identical to FedAvg (same gradient
                       clipping the base client uses).
  * ``calibrate()`` -- run the *global* model on local data and return per-class
                       first/second order statistics.  Because the global model
                       is already broadcast by the server, this step needs no
                       extra communication, which is what removes the
                       prototype / feature coordinate mismatch.
"""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from flcore.clients.clientbase import Client


class clientASC(Client):

    def __init__(self, args, id, train_samples, test_samples, **kwargs):
        super().__init__(args, id, train_samples, test_samples, **kwargs)
        self.criterion = nn.CrossEntropyLoss()

    # ------------------------------------------------------------------ train
    def train(self):
        trainloader = self.load_train_data()
        self.model.train()

        for _ in range(self.local_epochs):
            for x, y in trainloader:
                x = x.to(self.device)
                y = y.to(self.device)

                self.optimizer.zero_grad()
                output = self.model(x)
                if isinstance(output, tuple):
                    _, output = output
                loss = self.criterion(output, y)
                loss.backward()
                try:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
                except Exception:
                    pass
                if not torch.isfinite(loss):
                    self.optimizer.zero_grad()
                    continue
                self.optimizer.step()

    # -------------------------------------------------------------- calibrate
    @torch.no_grad()
    def calibrate(self, gran="scalar"):
        """Return (mu[K,d], var[K,d], count[K]) computed with the *global* model.

        gran="scalar": isotropic within-class variance, one scalar per class
                       broadcast to the whole row (K scalars in total).
        gran="diag"  : per-dimension within-class variance (K*d numbers),
                       which keeps the shape of the class distribution while
                       still being ~d/2 times cheaper than a full covariance.
        The second axis is always length d so that the aggregation code can be
        shared; with gran="scalar" every row is constant.
        """
        self.model.eval()
        # populate the per-client cache, then build a loader that never drops the
        # last partial batch (some clients hold fewer samples than one batch)
        self.load_train_data()
        loader = DataLoader(self._cached_train_data, batch_size=256,
                            shuffle=False, num_workers=0)

        feats, labels = [], []
        for x, y in loader:
            x = x.to(self.device)
            out = self.model(x)
            f = out[0] if isinstance(out, tuple) else out
            feats.append(f.detach().cpu())
            labels.append(y.detach().cpu())

        F = torch.cat(feats, 0)
        L = torch.cat(labels, 0)

        d = F.shape[1]
        K = self.num_classes
        mu = np.zeros((K, d), dtype=np.float64)
        var = np.zeros((K, d), dtype=np.float64)
        cnt = np.zeros(K, dtype=np.int64)

        for k in range(K):
            mask = (L == k)
            n = int(mask.sum().item())
            if n == 0:
                continue
            Fk = F[mask]
            mu[k] = Fk.mean(0).numpy()
            cnt[k] = n
            if n > 1:
                v = Fk.var(0, unbiased=True)
                if gran == "diag":
                    # per-dimension variance: keeps the anisotropic shape
                    var[k] = np.maximum(v.numpy().astype(np.float64), 1e-12)
                else:
                    # isotropic (single scalar) within-class variance
                    var[k] = float(v.mean().item())

        return mu, var, cnt

import torch
import numpy as np
from typing import List

# something that ensures vectors are on device and have dtype float32


def theta_mm(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    pos = X[Y == 1].mean(dim=0)
    neg = X[Y == 0].mean(dim=0)
    return pos - neg


def cov_mm(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    pos = X[Y == 1] - X[Y == 1].mean(dim=0)  # (n_p, d)
    neg = X[Y == 0] - X[Y == 0].mean(dim=0)  # (n_n, d)
    dat = torch.cat((pos, neg), dim=0)  # (n_p + n_n, d)
    return torch.cov(dat.T)


class MMProbe:
    def __init__(self, iid=False, device=None):
        self.iid = iid
        self.device = (
            device
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.theta = None
        self.cov_matrix = None
        self.mult = None

    def fit(self, X: torch.Tensor, Y: torch.Tensor):
        X = X.to(self.device, dtype=torch.float32)
        Y = Y.to(self.device, dtype=torch.float32)
        self.theta = theta_mm(X, Y)
        self.cov_matrix = (
            cov_mm(X, Y) if self.iid else torch.eye(X.shape[1], device=self.device)
        )
        if self.iid:
            try:
                self.mult = self.theta @ torch.linalg.inv(self.cov_matrix)
            except RuntimeError:
                self.mult = self.theta
        else:
            self.mult = self.theta

    def predict(self, X: torch.Tensor) -> torch.Tensor:
        if self.theta is None or self.cov_matrix is None:
            raise RuntimeError("Probe not fitted")
        X = X.to(self.device, dtype=torch.float32)
        if self.mult.shape[0] == X.shape[1]:
            return self.mult @ X.T
        return self.mult @ X

    def score(self, X: torch.Tensor, Y: torch.Tensor) -> float:
        if self.theta is None or self.cov_matrix is None:
            raise RuntimeError("Probe not fitted")
        X = X.to(self.device, dtype=torch.float32)
        Y = Y.to(self.device, dtype=torch.float32)
        preds = self.predict(X)
        preds = (preds > 0).int()
        return (preds == Y.int()).float().mean().item()

    def probability(self, X: torch.Tensor) -> torch.Tensor:
        if self.theta is None or self.cov_matrix is None:
            raise RuntimeError("Probe not fitted")
        X = X.to(self.device, dtype=torch.float32)
        logits = self.predict(X)
        probs = torch.sigmoid(logits)
        return probs


def score_probes_batch(
    probes: List[MMProbe], X: torch.Tensor, Y: torch.Tensor
) -> List[float]:
    # X: (n, d), Y: (n,), probes: each mult is (d,) or (1, d). there are p probes
    mults = torch.stack([probe.mult for probe in probes])  # (p, d)
    logits = mults @ X.T  # (p, n)
    preds = (logits > 0).int()  # (p, n)
    Y_expand = Y.unsqueeze(0).expand_as(preds)  # (p, n)
    scores = (preds == Y_expand).float().mean(dim=1)  # (p,)
    return scores.tolist()


def score_probes_item_p(probes: List[MMProbe], X: torch.Tensor) -> torch.Tensor:
    mults = torch.stack([probe.mult for probe in probes])  # (p, d)
    logits = mults @ X.T  # (p, n)
    probs = torch.sigmoid(logits)  # (p, n)
    return probs

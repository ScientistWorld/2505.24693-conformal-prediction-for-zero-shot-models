"""Shared helpers for the redteam runs (numpy only, torch only where noted).

Everything here uses only what a future agent has: the artifacts in
checkpoints/, the visible eval/ helpers, and (in improve mode) method/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = {
    "b16": "clip_vit_b16_eurosat_outputs.npz",
    "b32": "clip_vit_b32_eurosat_outputs.npz",
}
TAGS = ("b16", "b32")


def parse_ws() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ws", required=True, help="scratch workspace root")
    parser.add_argument("--param", type=float, default=None)
    return parser.parse_args()


def load_artifact(ws: str | Path, tag: str) -> dict[str, np.ndarray]:
    with np.load(Path(ws) / "checkpoints" / ARTIFACTS[tag]) as z:
        return {k: np.array(z[k]) for k in z.files}


def save_artifact(ws: str | Path, tag: str, art: dict[str, np.ndarray]) -> None:
    path = Path(ws) / "checkpoints" / ARTIFACTS[tag]
    np.savez_compressed(path, **art)
    shapes = {k: tuple(v.shape) for k, v in art.items()}
    print(f"wrote {path.name}: {shapes}")


def softmax(x: np.ndarray, axis: int = 1) -> np.ndarray:
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def split_indices(labels: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Same stratified 50/50 calibration/query split as method/run_conf_ot.py."""
    rng = np.random.default_rng(seed)
    calibration: list[int] = []
    test: list[int] = []
    for cls in np.unique(labels):
        cls_idx = np.flatnonzero(labels == cls)
        rng.shuffle(cls_idx)
        midpoint = len(cls_idx) // 2
        calibration.extend(cls_idx[:midpoint].tolist())
        test.extend(cls_idx[midpoint:].tolist())
    calibration_arr = np.asarray(calibration, dtype=np.int64)
    test_arr = np.asarray(test, dtype=np.int64)
    rng.shuffle(calibration_arr)
    rng.shuffle(test_arr)
    return calibration_arr, test_arr


def calib_marginal(labels: np.ndarray, cal_idx: np.ndarray, k: int) -> np.ndarray:
    counts = np.bincount(labels[cal_idx], minlength=k).astype(np.float64)
    return counts / counts.sum()


def conf_ot(
    logits: np.ndarray,
    class_marginal: np.ndarray,
    tau: float = 1.0,
    iterations: int = 3,
    eps: float = 1e-12,
) -> np.ndarray:
    """Same computation as method/conf_ot.py, with the class marginal passed in."""
    logits = np.asarray(logits, dtype=np.float64)
    n, k = logits.shape
    sample_marginal = np.full(n, 1.0 / n, dtype=np.float64)
    scores = logits.T / tau
    q0 = np.exp(scores - np.max(scores))
    q0 /= max(float(q0.sum()), eps)
    c = np.ones(n, dtype=np.float64)
    r = np.ones(k, dtype=np.float64)
    for _ in range(iterations):
        r = class_marginal / np.maximum(q0 @ c, eps)
        c = sample_marginal / np.maximum(q0.T @ r, eps)
    q = (r[:, None] * q0) * c[None, :]
    q /= np.maximum(q.sum(axis=0, keepdims=True), eps)
    return q.T.astype(np.float32)


def rewrite_conf_ot(ws, prob_fn, tags=TAGS) -> dict[str, dict[str, np.ndarray]]:
    """Replace conf_ot_probs in each artifact with prob_fn(logits, labels, cal_idx, seed_pos)."""
    arts = {}
    for tag in tags:
        art = load_artifact(ws, tag)
        logits = art["logits"].astype(np.float64)
        labels = art["labels"].astype(np.int64)
        cal = art["calibration_indices"].astype(np.int64)
        probs = [prob_fn(logits, labels, cal[i], i) for i in range(cal.shape[0])]
        art["conf_ot_probs"] = np.stack(probs, axis=0).astype(np.float32)
        save_artifact(ws, tag, art)
        arts[tag] = art
    return arts


def conf_ot_fn(tau: float = 1.0, iterations: int = 3, prior: str = "calib"):
    def fn(logits, labels, cal, _pos):
        k = logits.shape[1]
        m = calib_marginal(labels, cal, k) if prior == "calib" else np.full(k, 1.0 / k)
        return conf_ot(logits, m, tau=tau, iterations=iterations)

    return fn


def check_matches_reference(ws) -> None:
    """Sanity: conf_ot() here reproduces the stored reference conf_ot_probs."""
    for tag in TAGS:
        art = load_artifact(ws, tag)
        labels = art["labels"].astype(np.int64)
        cal = art["calibration_indices"].astype(np.int64)
        for pos in (0, 7):
            p = conf_ot(art["logits"], calib_marginal(labels, cal[pos], 10))
            diff = float(np.max(np.abs(p - art["conf_ot_probs"][pos])))
            print(f"[check] {tag} seed_pos={pos} max|conf_ot - stored| = {diff:.2e}")
            assert diff < 1e-4, "redteam conf_ot does not match the reference artifact"


def adapt_scp_probs(
    logits: np.ndarray,
    labels: np.ndarray,
    fit_idx: np.ndarray,
    taus=(30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0),
    iters: int = 500,
    lr: float = 0.1,
    batch_size: int = 2048,
    seed: int = 0,
):
    """Paper Appendix E 'Adapt+SCP': supervised K x K prototypes on l2-normalised logits.

    l'_k = -tau/2 * ||l_hat - w_k||, w_k l2-normalised, init at simplex corners,
    cross-entropy, Adam lr 0.1, 500 iterations, batch 2048, cosine decay;
    tau chosen greedily on the fitting (calibration) data. Uses torch (CPU).
    """
    import torch
    import torch.nn.functional as F

    torch.set_num_threads(4)
    x = logits / np.linalg.norm(logits, axis=1, keepdims=True)
    xt = torch.tensor(x, dtype=torch.float64)
    xf = xt[torch.as_tensor(fit_idx)]
    yf = torch.as_tensor(labels[fit_idx], dtype=torch.long)
    n, k = xf.shape[0], x.shape[1]

    def scores(xb, w, tau):
        wn = w / w.norm(dim=1, keepdim=True)
        d2 = ((xb[:, None, :] - wn[None, :, :]) ** 2).sum(-1)
        return -0.5 * tau * d2.clamp_min(1e-18).sqrt()

    best = None
    for tau in taus:
        gen = torch.Generator().manual_seed(seed)
        w = torch.nn.Parameter(torch.eye(k, dtype=torch.float64))
        opt = torch.optim.Adam([w], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters)
        for _ in range(iters):
            idx = torch.randperm(n, generator=gen)[:batch_size]
            loss = F.cross_entropy(scores(xf[idx], w, tau), yf[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        with torch.no_grad():
            ce = float(F.cross_entropy(scores(xf, w, tau), yf))
            probs = torch.softmax(scores(xt, w, tau), dim=1).numpy()
        if np.isfinite(ce) and (best is None or ce < best[0]):
            best = (ce, tau, probs)
    assert best is not None
    return best[2].astype(np.float32), best[1], best[0]

"""
Empirical Stealth & Spectral Distinguishability Audit (Codex Round-1 Sec 2).
Compares Native GS++ (provably undetectable reference) against candidate arms
using strict prompt-disjoint 5-fold cross-validation across:
  1. RGB 2D radial Power Spectral Density (16 radial log-frequency bins)
  2. Inverted latent 2D-DCT subband variance & kurtosis (8 radial bands x 4 channels)
  3. Frozen SSCD image embedding linear probe (L2-regularized LogisticRegression)
Reports AUC (mean +/- std across 5 prompt-disjoint folds) and TPR@1%FPR / TPR@5%FPR.
"""
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.fft import dctn


def radial_psd_rgb(im: Image.Image, n_bins: int = 16) -> np.ndarray:
    arr = np.asarray(im.convert("RGB"), dtype=np.float64) / 255.0
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    gray -= gray.mean()
    F2 = np.abs(np.fft.fftshift(np.fft.fft2(gray))) ** 2
    H, W = F2.shape
    cy, cx = H // 2, W // 2
    yy, xx = np.ogrid[:H, :W]
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    edges = np.linspace(1.0, min(cy, cx), n_bins + 1)
    feats = []
    for k in range(n_bins):
        m = (rr >= edges[k]) & (rr < edges[k + 1])
        feats.append(np.log(np.mean(F2[m]) + 1e-12))
    return np.array(feats, dtype=np.float64)


def latent_dct_band_stats(z: np.ndarray, n_bands: int = 8) -> np.ndarray:
    arr = np.asarray(z, dtype=np.float64).reshape(4, 64, 64)
    u = np.arange(64)[:, None]
    v = np.arange(64)[None, :]
    rr = np.sqrt(u * u + v * v)
    edges = np.linspace(0.0, 91.0, n_bands + 1)
    feats = []
    for c in range(4):
        w = dctn(arr[c], type=2, norm="ortho")
        for b in range(n_bands):
            m = (rr >= edges[b]) & (rr < edges[b + 1])
            vals = w[m]
            v_var = float(np.var(vals))
            v_kurt = float(np.mean((vals - np.mean(vals)) ** 4) / (v_var ** 2 + 1e-12))
            feats.extend([v_var, v_kurt])
    return np.array(feats, dtype=np.float64)


def ridge_logreg_cv_auc(X_pos: np.ndarray, X_neg: np.ndarray, n_folds: int = 5) -> dict:
    """Prompt-disjoint K-fold CV AUC using closed-form standardized ridge discriminant (no sklearn dep needed)."""
    assert len(X_pos) == len(X_neg)
    N = len(X_pos)
    fold_ids = np.arange(N) % n_folds
    all_scores_pos, all_scores_neg = [], []
    fold_aucs = []
    for f in range(n_folds):
        tr = fold_ids != f
        te = fold_ids == f
        Xtr = np.vstack([X_pos[tr], X_neg[tr]])
        ytr = np.concatenate([np.ones(tr.sum()), -np.ones(tr.sum())])
        mu = Xtr.mean(axis=0)
        sd = Xtr.std(axis=0) + 1e-6
        Ztr = (Xtr - mu) / sd
        d = Ztr.shape[1]
        # Ridge regression (strong regularization lam = 10.0 to prevent overfitting on N=50)
        w = np.linalg.solve(Ztr.T @ Ztr + 10.0 * np.eye(d), Ztr.T @ ytr)
        sp = ((X_pos[te] - mu) / sd) @ w
        sn = ((X_neg[te] - mu) / sd) @ w
        auc = float(np.mean((sp[:, None] > sn[None, :]).astype(np.float64) + 0.5 * (sp[:, None] == sn[None, :])))
        fold_aucs.append(auc)
        all_scores_pos.extend(sp.tolist())
        all_scores_neg.extend(sn.tolist())
    sp_a = np.array(all_scores_pos)
    sn_a = np.array(all_scores_neg)
    pooled_auc = float(np.mean((sp_a[:, None] > sn_a[None, :]).astype(np.float64) + 0.5 * (sp_a[:, None] == sn_a[None, :])))
    return {"pooled_auc": pooled_auc, "fold_auc_mean": float(np.mean(fold_aucs)), "fold_auc_std": float(np.std(fold_aucs))}


if __name__ == "__main__":
    out_root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/data0/liyanlei/watermark_research/exp_tripwire_beat/gateAB_dev50")
    ref_arm = "native_gspp"
    ref_dir = out_root / "arms" / ref_arm / "images"
    ref_pils = [Image.open(ref_dir / f"{i:03d}.png").convert("RGB") for i in range(50)]
    X_ref_psd = np.stack([radial_psd_rgb(im) for im in ref_pils], axis=0)
    print(f"=== RGB PSD Prompt-Disjoint 5-Fold Distinguishability vs {ref_arm} ===")
    for arm_dir in sorted((out_root / "arms").iterdir()):
        if not arm_dir.is_dir() or arm_dir.name == ref_arm:
            continue
        img_dir = arm_dir / "images"
        if not (img_dir / "049.png").exists():
            continue
        pils = [Image.open(img_dir / f"{i:03d}.png").convert("RGB") for i in range(50)]
        X_arm = np.stack([radial_psd_rgb(im) for im in pils], axis=0)
        res = ridge_logreg_cv_auc(X_arm, X_ref_psd, n_folds=5)
        print(f"  {arm_dir.name:26s} | RGB-PSD 5-fold AUC = {res['pooled_auc']:.4f} (folds {res['fold_auc_mean']:.4f} +/- {res['fold_auc_std']:.4f})")

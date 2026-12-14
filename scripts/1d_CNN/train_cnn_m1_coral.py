#!/usr/bin/env python
"""CNN M1 + Noise-Region Mean+CORAL: 4-channel phased-array waveform classifier.

Training set (classification):
  - Positive (label=1): all training Sim [sample_start, sample_end)
  - Negative (label=0): all training Sim [noise_start, noise_end)  (1 - neg_data_frac)
                      + sampled training LT data [sample_start, sample_end) (neg_data_frac)

Domain alignment (Mean + Deep CORAL, when --coral-weight > 0):
  - Aligns 64-D penultimate features of training Sim [noise_start, noise_end)
    and training Data [noise_start, noise_end) via single concatenated forward pass
    (shared BatchNorm statistics).

Validation / Test:
  - Evaluates both [sample_start, sample_end) and [noise_start, noise_end),
    monitoring val_noise_auc (Data vs Sim on noise window) during model selection.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import hashlib
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

DEFAULT_ROOT = "/users/PAS2608/youwei/RNO_G/Deep_learning_RNOG/TS_ML"
N_SAMPLES = 2048
READ_BLOCK = 4096


def log(*a):
    print(*a, flush=True)


# ====================================================================== arguments
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=["cache", "preflight", "train", "all"], default="all")
    p.add_argument("--root", type=Path, default=Path(DEFAULT_ROOT))
    p.add_argument("--data-dir", type=Path, default=None, help="LT data dir (default: <root>/ml_dataset/data/station23_2022_LT)")
    p.add_argument("--ft-dir", type=Path, default=None, help="Optional forced-trigger data dir")
    p.add_argument("--sim-dir", type=Path, default=None, help="Sim dir (default: <root>/ml_dataset/sim/nc_cr_proxy_full_set_new_with_cwfilter)")
    p.add_argument("--model-dir", type=Path, default=None, help="default: <root>/models_newsim_filtered (holds split_table.csv.gz)")
    p.add_argument("--cache-dir", type=Path, default=None, help="default: <root>/ml_dataset/cache/pa4_newsim3")
    p.add_argument("--out-dir", type=Path, default=None, help="default: <model-dir>/cnn_m1_new4")
    p.add_argument("--channels", type=int, nargs="+", default=[0, 1, 2, 3], help="PA_CHS in build_ml_run_h5.py")
    p.add_argument("--seed", type=int, default=23)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--sample-start", type=int, default=500, help="first sample (inclusive) of signal/training window")
    p.add_argument("--sample-end", type=int, default=1000, help="last sample (exclusive) of signal/training window")
    p.add_argument("--noise-start", type=int, default=0, help="first sample (inclusive) of noise-only window")
    p.add_argument("--noise-end", type=int, default=500, help="last sample (exclusive) of noise-only window")
    p.add_argument("--neg-data-frac", type=float, default=0.15,
                   help="fraction of negative training set from real LT [sample_start, sample_end); "
                        "remaining (1 - f) is all training Sim [noise_start, noise_end). Must be in [0, 1).")
    # --- CORAL alignment arguments ---
    p.add_argument("--coral-weight", type=float, default=1.0,
                   help="weight for noise-region (Mean + CORAL) alignment loss (0 = disabled)")
    p.add_argument("--mean-weight", type=float, default=1.0,
                   help="relative weight of first-order mean MSE inside alignment loss")
    p.add_argument("--coral-batch-size", type=int, default=128,
                   help="batch size per domain for noise-region CORAL estimation (>= 2 * feat_dim = 128 recommended)")
    p.add_argument("--domain-gap-penalty", type=float, default=0.5,
                   help="penalty weight on |val_noise_auc - 0.5| in best-checkpoint selection criterion")
    # ---------------------------------
    p.add_argument("--max-shift", type=int, default=100,
                   help="augmentation: joint circular time shift inside the window, +- samples (0 = off)")
    p.add_argument("--amp-jitter", type=float, default=0.05, help="augmentation: joint gain jitter, +- fraction")
    p.add_argument("--target-bkg-eff", type=float, default=1e-2, help="keep equal to the BDT notebook")
    p.add_argument("--num-workers", type=int, default=None, help="DataLoader workers (default: cpus-1, max 12)")
    p.add_argument("--cache-workers", type=int, default=None, help="cache-build processes (default: cpus, max 16)")
    p.add_argument("--rebuild-cache", action="store_true")
    p.add_argument("--resume", action="store_true", help="continue from <out-dir>/last.pt if it exists")
    p.add_argument("--debug", action="store_true", help="small subset, 3 epochs, separate cache/out dirs")
    p.add_argument("--debug-n", type=int, default=5000, help="events per (split, source_type) in a debug run")
    a = p.parse_args(argv)

    for name, s, e in [("signal", a.sample_start, a.sample_end), ("noise", a.noise_start, a.noise_end)]:
        if not (0 <= s < e <= N_SAMPLES):
            p.error(f"need 0 <= {name}-start < {name}-end <= {N_SAMPLES}, got {s}, {e}")
        if e - s < 64:
            p.error(f"{name} window must be at least 64 samples long")
    if (a.sample_end - a.sample_start) != (a.noise_end - a.noise_start):
        p.error("signal window length and noise window length must match so batches have uniform length")
    if not (0.0 <= a.neg_data_frac < 1.0):
        p.error(f"--neg-data-frac must be in [0, 1), got {a.neg_data_frac}")
    if a.coral_weight < 0 or a.mean_weight < 0 or a.domain_gap_penalty < 0:
        p.error("--coral-weight, --mean-weight, and --domain-gap-penalty must be non-negative")
    if a.coral_batch_size < 16:
        p.error("--coral-batch-size must be at least 16")

    a.full_window = (a.sample_start == 0 and a.sample_end == N_SAMPLES)
    user_out_dir = a.out_dir is not None

    a.n_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    a.data_dir = a.data_dir or a.root / "ml_dataset/data/station23_2022_LT"
    a.sim_dir = a.sim_dir or a.root / "ml_dataset/sim/nc_cr_proxy_full_set_new_with_cwfilter"
    a.model_dir = a.model_dir or a.root / "models_newsim_filtered"
    a.cache_dir = a.cache_dir or a.root / "ml_dataset/cache/pa4_newsim3"
    a.out_dir = a.out_dir or a.model_dir / "cnn_m1_new4"
    a.split_table = a.model_dir / "split_table.csv.gz"
    if a.num_workers is None:
        a.num_workers = min(max(a.n_cpus - 1, 0), 12)
    if a.cache_workers is None:
        a.cache_workers = max(min(a.n_cpus, 16), 1)
    if not user_out_dir:
        suffix = f"_w{a.sample_start}-{a.sample_end}" if not a.full_window else ""
        pct = int(round(a.neg_data_frac * 100))
        suffix += f"_simneg_lt{pct}pct"
        if a.coral_weight > 0:
            suffix += f"_coral{a.coral_weight:g}_m{a.mean_weight:g}"
        if a.ft_dir is not None:
            suffix += "_LT_FT"
        if suffix:
            a.out_dir = a.out_dir.with_name(f"{a.out_dir.name}{suffix}")
    if a.debug:
        a.epochs = min(a.epochs, 3)
        a.cache_dir = a.cache_dir.with_name(a.cache_dir.name + "_debug")
        a.out_dir = a.out_dir.with_name(a.out_dir.name + "_debug")
    return a


# ====================================================================== events / splits
def _discover_ft_events(ft_dir, seed):
    """Scan forced-trigger HDF5 shards and split by file into train/val/test (70/15/15)."""
    files = sorted(list(ft_dir.glob("*.h5")) + list(ft_dir.glob("*.hdf5")))
    if not files:
        raise FileNotFoundError(f"No .h5/.hdf5 files found in --ft-dir {ft_dir}")

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(files))
    n = len(files)
    if n >= 3:
        n_tr = max(1, int(round(0.70 * n)))
        n_va = max(1, int(round(0.15 * n)))
        if n_tr + n_va >= n:
            n_tr = max(1, n - 2)
            n_va = 1
        splits = {files[i]: "train" for i in order[:n_tr]}
        splits.update({files[i]: "val" for i in order[n_tr:n_tr + n_va]})
        splits.update({files[i]: "test" for i in order[n_tr + n_va:]})
    else:
        splits = {f: "train" for f in files}

    rows = []
    for f in files:
        with h5py.File(f, "r") as h5:
            n_ev = int(h5["waveforms"].shape[0])
        rows.append(pd.DataFrame({
            "file": f.name,
            "event_index": np.arange(n_ev, dtype=np.int64),
            "source_type": np.int64(2),
            "label": np.int64(0),
            "split": splits[f],
            "path": str(f),
        }))
    return pd.concat(rows, ignore_index=True)


def load_split_table(a):
    if not a.split_table.exists():
        raise FileNotFoundError(f"{a.split_table} not found. Run the BDT notebook first (it writes the split table).")
    st = pd.read_csv(a.split_table)
    path_map = {0: str(a.data_dir), 1: str(a.sim_dir)}
    if a.ft_dir is not None:
        path_map[2] = str(a.ft_dir)
    st["path"] = st["source_type"].map(path_map) + "/" + st["file"]

    if a.ft_dir is not None and 2 not in set(st["source_type"].unique()):
        ft_df = _discover_ft_events(a.ft_dir, a.seed)
        log(f"added {len(ft_df):,} forced-trigger events from {a.ft_dir}")
        st = pd.concat([st, ft_df], ignore_index=True)

    st = st.sort_values(["source_type", "file", "event_index"]).reset_index(drop=True)
    if a.debug:
        st = st.groupby(["split", "source_type"], group_keys=False).head(a.debug_n).reset_index(drop=True)
    st["lgE"] = st["file"].str.extract(r"lgE(\d+(?:\.\d+)?)")[0].astype(float)

    missing = [p for p in st["path"].unique() if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} shard files are missing, e.g. {missing[:3]}.")
    log(f"{len(st):,} events from {st['path'].nunique():,} files")
    log("split x source_type (0=LT, 1=Sim, 2=FT):")
    log(pd.crosstab(st["split"], st["source_type"]))
    log("split x label (0=noise, 1=sim):")
    log(pd.crosstab(st["split"], st["label"]))
    return st


# ====================================================================== PA-channel cache
def read_pa(path, evt_idx, channels):
    evt_idx = np.asarray(evt_idx)
    out = np.empty((len(evt_idx), len(channels), N_SAMPLES), np.float32)
    with h5py.File(path, "r") as h5:
        ds = h5["waveforms"]
        chunk = (getattr(ds, "chunks", None) or (64,))[0]
        blocks = evt_idx // chunk
        for b in np.unique(blocks):
            sel = np.flatnonzero(blocks == b)
            lo, hi = int(b) * chunk, min((int(b) + 1) * chunk, ds.shape[0])
            blk = ds[lo:hi]
            out[sel] = blk[evt_idx[sel] - lo][:, channels, :]
    return out


def estimate_scale(st, channels, n_files=4, n_events=256):
    files = st[(st["split"] == "train") & (st["label"] == 0)].groupby("path")
    chunks = []
    for i, (path, g) in enumerate(files):
        if i >= n_files:
            break
        x = read_pa(path, g["event_index"].to_numpy()[:n_events], channels)
        chunks.append(np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0))
    x = np.concatenate(chunks)
    scale = np.empty(x.shape[1], np.float64)
    for c in range(x.shape[1]):
        v = x[:, c, :].ravel()
        scale[c] = 1.4826 * np.median(np.abs(v - np.median(v)))
    if not np.all(scale > 0):
        raise ValueError(f"bad scale estimate {scale}")
    return scale


def _cache_one_file(task):
    path, rows, evt_idx, wave_path, scale, channels = task
    mm = np.load(wave_path, mmap_mode="r+")
    n_bad = 0
    for s in range(0, len(evt_idx), READ_BLOCK):
        x = read_pa(path, evt_idx[s:s + READ_BLOCK], channels)
        n_bad += int((~np.isfinite(x)).sum())
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0) / scale[None, :, None]
        mm[rows[s:s + READ_BLOCK]] = np.clip(x, -6e4, 6e4).astype(np.float16)
    mm.flush()
    return len(rows), n_bad


def fingerprint(st, channels):
    h = hashlib.md5()
    h.update(pd.util.hash_pandas_object(st[["source_type", "path", "event_index"]], index=False).values.tobytes())
    stats = []
    for p in sorted(st["path"].unique()):
        s = os.stat(p)
        stats.append((p, s.st_size, s.st_mtime_ns))
    h.update(repr(stats).encode())
    h.update(repr(list(channels)).encode())
    return h.hexdigest()


def cache_status(st, cache_dir, channels):
    wave_path, marker = cache_dir / "pa4_wave.npy", cache_dir / "cache_meta.json"
    if not (marker.exists() and wave_path.exists()):
        return None
    meta = json.loads(marker.read_text())
    if meta.get("fingerprint") == fingerprint(st, channels) and meta["n_events"] == len(st):
        return wave_path, np.array(meta["scale"])
    return None


def build_cache(st, a):
    cache_dir = a.cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    existing = None if a.rebuild_cache else cache_status(st, cache_dir, a.channels)
    if existing is not None:
        log(f"reusing cache {existing[0]} ({len(st):,} events)")
        return existing

    t0 = time.time()
    wave_path = cache_dir / "pa4_wave.npy"
    scale = estimate_scale(st, a.channels)
    log("per-channel scale (robust std, calibrated units):", scale)
    np.lib.format.open_memmap(wave_path, mode="w+", dtype=np.float16,
                              shape=(len(st), len(a.channels), N_SAMPLES)).flush()

    tasks = [(path, g.index.to_numpy(), g["event_index"].to_numpy(), str(wave_path), scale, a.channels)
             for path, g in st.groupby("path", sort=False)]
    n_done = n_bad = 0
    if a.cache_workers > 1:
        with ProcessPoolExecutor(a.cache_workers, mp_context=mp.get_context("fork")) as ex:
            results = ex.map(_cache_one_file, tasks)
            for i, (n, bad) in enumerate(results, 1):
                n_done, n_bad = n_done + n, n_bad + bad
                if i % 50 == 0 or i == len(tasks):
                    log(f"  {i}/{len(tasks)} files, {n_done:,} events, {time.time() - t0:.0f} s")
    else:
        for i, task in enumerate(tasks, 1):
            n, bad = _cache_one_file(task)
            n_done, n_bad = n_done + n, n_bad + bad
            if i % 50 == 0 or i == len(tasks):
                log(f"  {i}/{len(tasks)} files, {n_done:,} events, {time.time() - t0:.0f} s")

    if n_done != len(st):
        raise RuntimeError(f"cached {n_done} events but expected {len(st)}")
    log(f"non-finite samples replaced by 0: {n_bad:,}")
    (cache_dir / "cache_meta.json").write_text(json.dumps({
        "fingerprint": fingerprint(st, a.channels), "n_events": len(st), "scale": scale.tolist(),
        "channels": a.channels, "n_samples": N_SAMPLES, "dtype": "float16"}))
    log(f"cache built in {time.time() - t0:.0f} s")
    return wave_path, scale


# ====================================================================== pre-flight & waveform plots
def plot_sample_waveforms_with_regions(st, wave, a, out_path):
    """Plot full 0-2048 waveforms for each available source_type with marked noise & signal regions."""
    rng = np.random.default_rng(a.seed)
    sources = [(0, "LT data (noise)"), (2, "Forced trigger (noise)"), (1, "Simulation (signal)")]
    active = [(code, label) for code, label in sources if (st["source_type"] == code).any()]

    fig, axes = plt.subplots(len(active), 3, figsize=(16, 3.6 * len(active)), sharex=True)
    if len(active) == 1:
        axes = axes[None, :]

    x_axis = np.arange(N_SAMPLES)
    for r_i, (src, name) in enumerate(active):
        pool = st.index[(st["split"] == "test") & (st["source_type"] == src)].to_numpy()
        if len(pool) < 3:
            pool = st.index[st["source_type"] == src].to_numpy()
        chosen = np.sort(rng.choice(pool, size=min(3, len(pool)), replace=False))
        for k, ax in enumerate(axes[r_i]):
            if k >= len(chosen):
                ax.axis("off")
                continue
            ev = wave[chosen[k], :, :].astype(np.float32)
            ax.axvspan(a.noise_start, a.noise_end, color="tab:blue", alpha=0.14,
                       label=f"Noise region ({a.noise_start}-{a.noise_end})")
            ax.axvspan(a.sample_start, a.sample_end, color="tab:orange", alpha=0.18,
                       label=f"Signal / Train region ({a.sample_start}-{a.sample_end})")
            for boundary in (a.noise_start, a.noise_end, a.sample_start, a.sample_end):
                if 0 < boundary < N_SAMPLES:
                    ax.axvline(boundary, color="k", ls="--", lw=0.9, alpha=0.6)
            for c in range(ev.shape[0]):
                ax.plot(x_axis, ev[c] + 12 * c, lw=0.65, label=f"ch{a.channels[c]}")
            ax.set_title(f"{name} | row {chosen[k]}", fontsize=9)
            ax.set_xlim(0, N_SAMPLES)
            if k == 0:
                ax.set_ylabel("norm. amplitude + offset")

    for ax in axes[-1]:
        ax.set_xlabel("sample index")
    axes[0, 0].legend(fontsize=7, loc="upper right", ncol=2)
    fig.suptitle(
        f"Sample waveforms (full 0-{N_SAMPLES}) | Noise region [{a.noise_start}, {a.noise_end}) "
        f"| Signal/Train region [{a.sample_start}, {a.sample_end})",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def preflight(st, wave_path, a):
    a.out_dir.mkdir(parents=True, exist_ok=True)
    wave = np.load(wave_path, mmap_mode="r")
    log(f"cache: {wave.shape} {wave.dtype} {wave.nbytes / 1e9:.2f} GB")

    for code, name in [(0, "data_LT"), (2, "data_FT"), (1, "sim")]:
        sub = st[st["source_type"] == code]
        if len(sub) == 0:
            continue
        row = sub.iloc[0]
        with h5py.File(row["path"], "r") as h5:
            dt = h5["trace_delta_t"][int(row["event_index"]), :][a.channels]
        log(f"{name}: trace_delta_t (PA ch) = {np.round(dt, 4)} -> window = {dt[0] * N_SAMPLES:.1f}")

    rng = np.random.default_rng(a.seed)
    rows = {}
    for lab in (0, 1):
        pool = st.index[(st["split"] == "train") & (st["label"] == lab)].to_numpy()
        rows[lab] = np.sort(rng.choice(pool, size=min(4000, len(pool)), replace=False))
    t0, t1 = a.sample_start, a.sample_end
    rms = {lab: np.sqrt((np.asarray(wave[r, :, t0:t1], dtype=np.float32) ** 2).mean(axis=2)) for lab, r in rows.items()}

    tab = pd.DataFrame({
        "channel": a.channels,
        "median_rms_bkg": np.median(rms[0], axis=0), "median_rms_sig": np.median(rms[1], axis=0),
        "p90_rms_bkg": np.percentile(rms[0], 90, axis=0), "p90_rms_sig": np.percentile(rms[1], 90, axis=0),
    })
    tab["median_ratio_sig/bkg"] = tab["median_rms_sig"] / tab["median_rms_bkg"]
    log(f"\nper-event RMS in window [{t0}, {t1}) in units of the background noise scale:")
    log(tab.round(3).to_string(index=False))
    tab.to_csv(a.out_dir / "preflight_rms.csv", index=False)

    plot_sample_waveforms_with_regions(st, wave, a, a.out_dir / "sample_waveforms_regions.png")


# ====================================================================== metrics
def sig_eff_at(y, s, target):
    fpr, tpr, thr = roc_curve(y, s)
    i = max(np.searchsorted(fpr, target, side="right") - 1, 0)
    return float(tpr[i]), float(thr[i])


def eff_table(y, s, targets=(1e-1, 1e-2, 1e-3, 1e-4)):
    fpr, tpr, thr = roc_curve(y, s)
    n_bkg = int((y == 0).sum())
    rows = []
    for t in targets:
        i = max(np.searchsorted(fpr, t, side="right") - 1, 0)
        rows.append({"bkg_eff_target": t, "bkg_eff": fpr[i], "sig_eff": tpr[i], "threshold": thr[i],
                     "expected_bkg_events": t * n_bkg})
    return pd.DataFrame(rows)


def report(name, y, s):
    auc = roc_auc_score(y, s)
    log(f"{name}: N={len(y):,} (sig {int((y == 1).sum()):,}, bkg {int((y == 0).sum()):,})  ROC AUC = {auc:.4f}")
    log(eff_table(y, s).to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    return float(auc)


# ====================================================================== training
def train_stage(a, st, wave_path, scale):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    log("device:", device, torch.cuda.get_device_name(0) if use_cuda else "")
    a.out_dir.mkdir(parents=True, exist_ok=True)

    class PAWaveDataset(Dataset):
        def __init__(self, path, rows, labels, t0, t1):
            self.path = str(path)
            self.rows = np.asarray(rows, dtype=np.int64)
            self.labels = np.asarray(labels, dtype=np.float32)
            self.t0 = np.broadcast_to(np.asarray(t0, dtype=np.int64), self.rows.shape).copy()
            self.t1 = np.broadcast_to(np.asarray(t1, dtype=np.int64), self.rows.shape).copy()
            self._mm = None

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, i):
            if self._mm is None:
                self._mm = np.load(self.path, mmap_mode="r")
            x = np.asarray(self._mm[self.rows[i], :, self.t0[i]:self.t1[i]], dtype=np.float32)
            return torch.from_numpy(x), torch.tensor(self.labels[i])

    class ResBlock(nn.Module):
        def __init__(self, c_in, c_out, stride, k=7):
            super().__init__()
            self.conv1 = nn.Conv1d(c_in, c_out, k, stride=stride, padding=k // 2, bias=False)
            self.bn1 = nn.BatchNorm1d(c_out)
            self.conv2 = nn.Conv1d(c_out, c_out, k, padding=k // 2, bias=False)
            self.bn2 = nn.BatchNorm1d(c_out)
            self.act = nn.GELU()
            if stride == 1 and c_in == c_out:
                self.skip = nn.Identity()
            else:
                self.skip = nn.Sequential(nn.Conv1d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm1d(c_out))

        def forward(self, x):
            y = self.act(self.bn1(self.conv1(x)))
            y = self.bn2(self.conv2(y))
            return self.act(y + self.skip(x))

    class WaveCNN(nn.Module):
        def __init__(self, in_ch=4, widths=(32, 64, 128, 128), stem_k=15, k=7, dropout=0.3):
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv1d(in_ch, widths[0], stem_k, padding=stem_k // 2, bias=False),
                nn.BatchNorm1d(widths[0]), nn.GELU()
            )
            blocks, c_prev = [], widths[0]
            for w in widths:
                blocks.append(ResBlock(c_prev, w, stride=2, k=k))
                c_prev = w
            self.stages = nn.Sequential(*blocks)
            # Split head so Mean+CORAL operates on the 64-D bottleneck before dropout
            self.proj = nn.Sequential(nn.Linear(2 * c_prev, 64), nn.GELU())
            self.drop = nn.Dropout(dropout)
            self.fc = nn.Linear(64, 1)

        def forward(self, x, return_feat=False):
            h = self.stages(self.stem(x))
            h = torch.cat([h.amax(dim=-1), h.mean(dim=-1)], dim=1)
            feat = self.proj(h)
            logits = self.fc(self.drop(feat)).squeeze(1)
            if return_feat:
                return logits, feat
            return logits

    def mean_coral_loss(feat_sim, feat_data, mean_weight=1.0):
        """First-order mean MSE + second-order Deep CORAL loss in float32."""
        fs = feat_sim.float()
        fd = feat_data.float()
        ns, d = fs.shape
        nd = fd.shape[0]

        mu_s = fs.mean(dim=0)
        mu_d = fd.mean(dim=0)
        loss_mean = F.mse_loss(mu_s, mu_d)

        fs_c = fs - mu_s
        fd_c = fd - mu_d
        cov_s = (fs_c.T @ fs_c) / max(ns - 1, 1)
        cov_d = (fd_c.T @ fd_c) / max(nd - 1, 1)
        loss_coral = ((cov_s - cov_d) ** 2).sum() / (4.0 * d * d)

        return mean_weight * loss_mean + loss_coral, loss_mean.detach(), loss_coral.detach()

    def infinite_loader(loader):
        """Memory-safe infinite iterator over a PyTorch DataLoader (re-shuffles each pass)."""
        while True:
            for batch in loader:
                yield batch

    def augment(x):
        B, C, T = x.shape
        if a.max_shift > 0:
            shift = torch.randint(-a.max_shift, a.max_shift + 1, (B,), device=x.device)
            idx = (torch.arange(T, device=x.device)[None, :] - shift[:, None]) % T
            x = x.gather(2, idx[:, None, :].expand(B, C, T))
        gain = 1 + a.amp_jitter * (2 * torch.rand(B, 1, 1, device=x.device) - 1)
        return x * gain

    @torch.no_grad()
    def predict_logits(model, loader):
        model.eval()
        out = []
        for x, _ in loader:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_cuda):
                logits = model(x.to(device, non_blocking=True))
            out.append(logits.float().cpu().numpy())
        return np.concatenate(out)

    # ---------------------------------------------------------------- data
    split_idx = {s: st.index[st["split"] == s].to_numpy() for s in ("train", "val", "test")}
    n_win = a.sample_end - a.sample_start

    # Build mixed training set:
    #   Pos (label=1): all training Sim [sample_start, sample_end)
    #   Neg (label=0): all training Sim [noise_start, noise_end) + (f / (1-f)) * N_sim real LT [sample_start, sample_end)
    rng = np.random.default_rng(a.seed)
    tr_sim_idx = st.index[(st["split"] == "train") & (st["source_type"] == 1)].to_numpy()
    tr_lt_pool = st.index[(st["split"] == "train") & (st["source_type"] == 0)].to_numpy()
    tr_data_noise_pool = st.index[(st["split"] == "train") & (st["label"] == 0)].to_numpy()  # LT (+ FT if provided)
    n_sim_tr = len(tr_sim_idx)
    if n_sim_tr == 0:
        raise ValueError("No training simulation events (source_type == 1) found.")
    if a.coral_weight > 0 and len(tr_data_noise_pool) < a.coral_batch_size:
        raise ValueError(f"Not enough training data noise events ({len(tr_data_noise_pool)}) for --coral-batch-size {a.coral_batch_size}")

    n_lt_target = int(round(n_sim_tr * (a.neg_data_frac / (1.0 - a.neg_data_frac)))) if a.neg_data_frac > 0 else 0
    if n_lt_target > len(tr_lt_pool):
        log(f"WARNING: requested {n_lt_target:,} LT events for --neg-data-frac={a.neg_data_frac:.3f}, "
            f"but only {len(tr_lt_pool):,} available; using all available LT events.")
        n_lt_target = len(tr_lt_pool)
    tr_lt_idx = np.sort(rng.choice(tr_lt_pool, size=n_lt_target, replace=False)) if n_lt_target > 0 else np.empty(0, np.int64)

    tr_rows = np.concatenate([tr_sim_idx, tr_sim_idx, tr_lt_idx])
    tr_labels = np.concatenate([
        np.ones(n_sim_tr, dtype=np.float32),
        np.zeros(n_sim_tr, dtype=np.float32),
        np.zeros(len(tr_lt_idx), dtype=np.float32),
    ])
    tr_t0 = np.concatenate([
        np.full(n_sim_tr, a.sample_start, dtype=np.int64),
        np.full(n_sim_tr, a.noise_start, dtype=np.int64),
        np.full(len(tr_lt_idx), a.sample_start, dtype=np.int64),
    ])
    tr_t1 = np.concatenate([
        np.full(n_sim_tr, a.sample_end, dtype=np.int64),
        np.full(n_sim_tr, a.noise_end, dtype=np.int64),
        np.full(len(tr_lt_idx), a.sample_end, dtype=np.int64),
    ])

    actual_lt_frac = len(tr_lt_idx) / (n_sim_tr + len(tr_lt_idx))
    log(f"training composition | window length={n_win} | out dir: {a.out_dir}")
    log(f"  Pos (label=1): {n_sim_tr:,} Sim [{a.sample_start}, {a.sample_end})")
    log(f"  Neg (label=0): {n_sim_tr:,} Sim [{a.noise_start}, {a.noise_end}) ({1 - actual_lt_frac:.2%}) "
        f"+ {len(tr_lt_idx):,} LT [{a.sample_start}, {a.sample_end}) ({actual_lt_frac:.2%})")
    log(f"  Noise-region CORAL: weight={a.coral_weight:g}, mean_weight={a.mean_weight:g}, "
        f"coral_bs={a.coral_batch_size}, domain_gap_penalty={a.domain_gap_penalty:g} "
        f"| Sim noise pool={len(tr_sim_idx):,}, Data noise pool={len(tr_data_noise_pool):,}")

    y_val_arr = st.loc[split_idx["val"], "label"].to_numpy()
    y_te_arr = st.loc[split_idx["test"], "label"].to_numpy()

    datasets = {
        "train": PAWaveDataset(wave_path, tr_rows, tr_labels, tr_t0, tr_t1),
        "val": PAWaveDataset(wave_path, split_idx["val"], y_val_arr, a.sample_start, a.sample_end),
        "val_noise": PAWaveDataset(wave_path, split_idx["val"], y_val_arr, a.noise_start, a.noise_end),
        "test": PAWaveDataset(wave_path, split_idx["test"], y_te_arr, a.sample_start, a.sample_end),
        "test_noise": PAWaveDataset(wave_path, split_idx["test"], y_te_arr, a.noise_start, a.noise_end),
    }
    for s in ("train", "val", "test"):
        if len(np.unique(datasets[s].labels)) < 2:
            raise ValueError(f"{s} split has fewer than two classes")

    # Split worker budget cleanly when CORAL noise loaders are active
    if a.coral_weight > 0 and a.num_workers > 0:
        noise_workers = min(2, max(1, a.num_workers // 4))
        main_workers = max(1, a.num_workers - 2 * noise_workers)
    else:
        noise_workers = 0
        main_workers = a.num_workers

    def make_loader(ds, shuffle, batch_size=None, workers=None, persistent=True):
        w = main_workers if workers is None else workers
        bs = (a.batch_size if shuffle else 4 * a.batch_size) if batch_size is None else batch_size
        kw = dict(num_workers=w, pin_memory=use_cuda, persistent_workers=(persistent and w > 0))
        if w > 0:
            kw["prefetch_factor"] = 4
        return DataLoader(ds, batch_size=bs, shuffle=shuffle, drop_last=shuffle, **kw)

    loaders = {
        "train": make_loader(datasets["train"], True, workers=main_workers),
        "val": make_loader(datasets["val"], False, workers=main_workers),
        "val_noise": make_loader(datasets["val_noise"], False, workers=main_workers),
        "test": make_loader(datasets["test"], False, workers=main_workers, persistent=False),
        "test_noise": make_loader(datasets["test_noise"], False, workers=main_workers, persistent=False),
    }

    sim_noise_iter = data_noise_iter = None
    if a.coral_weight > 0:
        ds_sim_noise = PAWaveDataset(
            wave_path, tr_sim_idx, np.zeros(len(tr_sim_idx), dtype=np.float32),
            a.noise_start, a.noise_end
        )
        ds_data_noise = PAWaveDataset(
            wave_path, tr_data_noise_pool, np.zeros(len(tr_data_noise_pool), dtype=np.float32),
            a.noise_start, a.noise_end
        )
        loader_sim_noise = make_loader(ds_sim_noise, True, batch_size=a.coral_batch_size, workers=noise_workers)
        loader_data_noise = make_loader(ds_data_noise, True, batch_size=a.coral_batch_size, workers=noise_workers)
        sim_noise_iter = infinite_loader(loader_sim_noise)
        data_noise_iter = infinite_loader(loader_data_noise)

    # ---------------------------------------------------------------- model / optimizer
    model = WaveCNN(in_ch=len(a.channels), dropout=a.dropout).to(device)
    log(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(loaders["train"]),
                                                pct_start=0.2)

    y_tr, y_val = datasets["train"].labels, datasets["val"].labels
    n_pos, n_neg = float((y_tr == 1).sum()), float((y_tr == 0).sum())
    w_pos, w_neg = len(y_tr) / (2 * n_pos), len(y_tr) / (2 * n_neg)
    use_sig_eff = (y_val == 0).sum() * a.target_bkg_eff >= 10

    # ---------------------------------------------------------------- resume
    ckpt_path = a.out_dir / "last.pt"
    history, best, best_epoch, best_state, bad_epochs, start_epoch = [], -np.inf, 0, None, 0, 1
    if a.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        history, best, best_epoch = ck["history"], ck["best"], ck["best_epoch"]
        best_state, bad_epochs, start_epoch = ck["best_state"], ck["bad_epochs"], ck["epoch"] + 1
        log(f"resumed from {ckpt_path} at epoch {start_epoch}")

    # ---------------------------------------------------------------- train loop
    t_start = time.time()
    for epoch in range(start_epoch, a.epochs + 1):
        if bad_epochs >= a.patience:
            break
        model.train()
        t0 = time.time()
        loss_sum = torch.zeros((), device=device)
        cls_sum = torch.zeros((), device=device)
        align_sum = torch.zeros((), device=device)
        n_seen = 0

        for x_cls, y_cls in loaders["train"]:
            x_cls = augment(x_cls.to(device, non_blocking=True))
            y_cls = y_cls.to(device, non_blocking=True)

            if a.coral_weight > 0:
                x_sn, _ = next(sim_noise_iter)
                x_dn, _ = next(data_noise_iter)
                x_sn = augment(x_sn.to(device, non_blocking=True))
                x_dn = augment(x_dn.to(device, non_blocking=True))

                b_cls, b_sn = x_cls.size(0), x_sn.size(0)
                x_all = torch.cat([x_cls, x_sn, x_dn], dim=0)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_cuda):
                    logits_all, feats_all = model(x_all, return_feat=True)

                logits_cls = logits_all[:b_cls]
                feat_sn = feats_all[b_cls:b_cls + b_sn]
                feat_dn = feats_all[b_cls + b_sn:]
                loss_align, _, _ = mean_coral_loss(feat_sn, feat_dn, mean_weight=a.mean_weight)
            else:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_cuda):
                    logits_cls = model(x_cls)
                loss_align = torch.zeros((), device=device)

            w = y_cls * w_pos + (1 - y_cls) * w_neg
            loss_cls = (F.binary_cross_entropy_with_logits(logits_cls.float(), y_cls, reduction="none") * w).sum() / w.sum()
            loss = loss_cls + a.coral_weight * loss_align

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            bs = len(y_cls)
            loss_sum += loss.detach() * bs
            cls_sum += loss_cls.detach() * bs
            align_sum += loss_align.detach() * bs
            n_seen += bs

        s_val = predict_logits(model, loaders["val"])
        s_val_noise = predict_logits(model, loaders["val_noise"])
        auc = float(roc_auc_score(y_val, s_val))
        val_noise_auc = float(roc_auc_score(y_val, s_val_noise))
        domain_gap = abs(val_noise_auc - 0.5)
        eff, _ = sig_eff_at(y_val, s_val, a.target_bkg_eff)

        base_crit = float(eff + 1e-3 * auc) if use_sig_eff else auc
        crit = float(base_crit - a.domain_gap_penalty * domain_gap)

        rec = {
            "epoch": epoch,
            "train_loss": float(loss_sum) / n_seen,
            "train_cls_loss": float(cls_sum) / n_seen,
            "train_align_loss": float(align_sum) / n_seen,
            "val_auc": auc,
            "val_sig_eff": eff,
            "val_noise_auc": val_noise_auc,
            "val_crit": crit,
            "lr": float(sched.get_last_lr()[0]),
            "sec": time.time() - t0,
        }
        history.append(rec)

        improved = crit > best
        if improved:
            best, best_epoch, bad_epochs = crit, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1

        log(
            f"epoch {epoch:3d} | cls {rec['train_cls_loss']:.4f} | align {rec['train_align_loss']:.4f} | "
            f"val AUC {auc:.4f} | val eff@{a.target_bkg_eff:g} {eff:.4f} | "
            f"val noise AUC {val_noise_auc:.4f} | {rec['sec']:.0f} s {'*' if improved else ''}"
        )

        tmp = ckpt_path.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "history": history, "best": float(best), "best_epoch": best_epoch, "best_state": best_state,
                    "bad_epochs": bad_epochs, "epoch": epoch}, tmp)
        os.replace(tmp, ckpt_path)
        if bad_epochs >= a.patience:
            log(f"early stopping (no improvement for {a.patience} epochs)")
            break

    model.load_state_dict(best_state)
    hist = pd.DataFrame(history)
    log(f"\nbest epoch: {best_epoch} | training time {time.time() - t_start:.0f} s")

    # ---------------------------------------------------------------- validation & test
    s_val = predict_logits(model, loaders["val"])
    s_val_noise = predict_logits(model, loaders["val_noise"])
    auc_val = report("VALIDATION", y_val, s_val)
    auc_val_noise = float(roc_auc_score(y_val, s_val_noise))
    log(f"VALIDATION (noise window [{a.noise_start}-{a.noise_end}]): Data vs Sim AUC = {auc_val_noise:.4f}")
    _, thr_val = sig_eff_at(y_val, s_val, a.target_bkg_eff)
    if not np.isfinite(thr_val):
        thr_val = float(s_val[y_val == 0].max()) + 1e-6

    y_te = datasets["test"].labels
    s_te = predict_logits(model, loaders["test"])
    auc_te = report("TEST (signal window)", y_te, s_te)

    s_te_noise = predict_logits(model, loaders["test_noise"])

    # Split scores by class for the 3 diagnostic comparisons
    data_sig_win = s_te[y_te == 0]
    sim_sig_win = s_te[y_te == 1]
    data_noise_win = s_te_noise[y_te == 0]
    sim_noise_win = s_te_noise[y_te == 1]

    auc_data_vs_sim_sig = float(roc_auc_score(
        np.concatenate([np.zeros(len(data_sig_win)), np.ones(len(sim_sig_win))]),
        np.concatenate([data_sig_win, sim_sig_win]),
    ))
    auc_sim_noise_vs_sig = float(roc_auc_score(
        np.concatenate([np.zeros(len(sim_noise_win)), np.ones(len(sim_sig_win))]),
        np.concatenate([sim_noise_win, sim_sig_win]),
    ))
    auc_data_vs_sim_noise = float(roc_auc_score(
        np.concatenate([np.zeros(len(data_noise_win)), np.ones(len(sim_noise_win))]),
        np.concatenate([data_noise_win, sim_noise_win]),
    ))

    log("\n--- Signal vs Noise / Data vs Sim Diagnostics (TEST SET) ---")
    log(f"1) Data [{a.sample_start}-{a.sample_end}] vs Sim [{a.sample_start}-{a.sample_end}] AUC = {auc_data_vs_sim_sig:.4f}")
    log(f"2) Sim  [{a.noise_start}-{a.noise_end}]   vs Sim [{a.sample_start}-{a.sample_end}] AUC = {auc_sim_noise_vs_sig:.4f}")
    log(f"3) Data [{a.noise_start}-{a.noise_end}]   vs Sim [{a.noise_start}-{a.noise_end}]   AUC = {auc_data_vs_sim_noise:.4f}")

    # ---------------------------------------------------------------- 3-panel diagnostic plot
    all_scores = np.concatenate([s_te, s_te_noise])
    lo, hi = np.percentile(all_scores, [0.1, 99.9])
    bins = np.linspace(lo, hi, 100)

    fig, axes = plt.subplots(1, 3, figsize=(17, 5), sharey=True)

    # 1. Data 500-1000 vs Sim 500-1000
    axes[0].hist(data_sig_win, bins=bins, histtype="step", lw=2, density=True,
                 label=f"Data ({a.sample_start}-{a.sample_end})")
    axes[0].hist(sim_sig_win, bins=bins, histtype="step", lw=2, density=True,
                 label=f"Sim ({a.sample_start}-{a.sample_end})")
    axes[0].axvline(thr_val, ls="--", c="k", lw=1, label="val threshold")
    axes[0].set(yscale="log", xlabel="CNN logit", ylabel="density",
                title=f"1. Data vs Sim ({a.sample_start}-{a.sample_end})\nAUC = {auc_data_vs_sim_sig:.4f}")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    # 2. Sim 0-500 vs Sim 500-1000
    axes[1].hist(sim_noise_win, bins=bins, histtype="step", lw=2, density=True,
                 label=f"Sim ({a.noise_start}-{a.noise_end}) [noise]")
    axes[1].hist(sim_sig_win, bins=bins, histtype="step", lw=2, density=True,
                 label=f"Sim ({a.sample_start}-{a.sample_end}) [signal]")
    axes[1].axvline(thr_val, ls="--", c="k", lw=1, label="val threshold")
    axes[1].set(yscale="log", xlabel="CNN logit",
                title=f"2. Sim ({a.noise_start}-{a.noise_end}) vs Sim ({a.sample_start}-{a.sample_end})\nAUC = {auc_sim_noise_vs_sig:.4f}")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    # 3. Data 0-500 vs Sim 0-500
    axes[2].hist(data_noise_win, bins=bins, histtype="step", lw=2, density=True,
                 label=f"Data ({a.noise_start}-{a.noise_end})")
    axes[2].hist(sim_noise_win, bins=bins, histtype="step", lw=2, density=True,
                 label=f"Sim ({a.noise_start}-{a.noise_end})")
    axes[2].axvline(thr_val, ls="--", c="k", lw=1, label="val threshold")
    axes[2].set(yscale="log", xlabel="CNN logit",
                title=f"3. Data vs Sim ({a.noise_start}-{a.noise_end}) [noise-only]\nAUC = {auc_data_vs_sim_noise:.4f}")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.25)

    fig.suptitle(
        f"Test Set CNN+CORAL Score Diagnostics "
        f"(Pos: Sim {a.sample_start}-{a.sample_end} | Neg: {1 - actual_lt_frac:.0%} Sim {a.noise_start}-{a.noise_end} "
        f"+ {actual_lt_frac:.0%} LT {a.sample_start}-{a.sample_end} | CORAL w={a.coral_weight:g}, mean={a.mean_weight:g})",
        fontsize=10.5,
    )
    fig.tight_layout()
    fig.savefig(a.out_dir / "test_validation_diagnostics.png", dpi=130)
    plt.close(fig)

    wave = np.load(wave_path, mmap_mode="r")
    plot_sample_waveforms_with_regions(st, wave, a, a.out_dir / "sample_waveforms_regions.png")

    # ---------------------------------------------------------------- save
    te = st.loc[split_idx["test"]].assign(logit_sig_win=s_te, logit_noise_win=s_te_noise)
    te["passed"] = te["logit_sig_win"] >= thr_val
    bkg_eff_te = float(te.loc[te["label"] == 0, "passed"].mean())
    sig_eff_te = float(te.loc[te["label"] == 1, "passed"].mean())

    torch.save({"state_dict": best_state, "scale": np.asarray(scale).tolist(), "channels": a.channels,
                "n_samples": n_win, "window": [a.sample_start, a.sample_end], "polarity_flip": False,
                "neg_data_frac": a.neg_data_frac,
                "coral_weight": a.coral_weight, "mean_weight": a.mean_weight,
                "arch": {"widths": [32, 64, 128, 128], "stem_k": 15, "k": 7, "dropout": a.dropout, "split_head": True}},
               a.out_dir / "cnn_m1_best.pt")
    hist.to_csv(a.out_dir / "history.csv", index=False)
    te[["file", "event_index", "source_type", "label", "split", "logit_sig_win", "logit_noise_win"]].to_csv(
        a.out_dir / "predictions_test.csv.gz", index=False)
    meta = {
        "debug": a.debug, "seed": a.seed, "channels": a.channels,
        "train_window": [a.sample_start, a.sample_end],
        "noise_window": [a.noise_start, a.noise_end],
        "neg_data_frac_requested": a.neg_data_frac,
        "neg_data_frac_actual": actual_lt_frac,
        "coral_weight": a.coral_weight,
        "mean_weight": a.mean_weight,
        "coral_batch_size": a.coral_batch_size,
        "domain_gap_penalty": a.domain_gap_penalty,
        "n_train_pos_sim": int(n_sim_tr),
        "n_train_neg_sim": int(n_sim_tr),
        "n_train_neg_lt": int(len(tr_lt_idx)),
        "target_bkg_eff": a.target_bkg_eff,
        "threshold_logit_from_val": float(thr_val),
        "val_auc": auc_val,
        "val_noise_auc": auc_val_noise,
        "test_auc_data_vs_sim_sig_win": auc_data_vs_sim_sig,
        "test_auc_sim_noise_vs_sim_sig": auc_sim_noise_vs_sig,
        "test_auc_data_vs_sim_noise_win": auc_data_vs_sim_noise,
        "test_bkg_eff_at_threshold": bkg_eff_te,
        "test_sig_eff_at_threshold": sig_eff_te,
        "best_epoch": best_epoch,
        "data_dir": str(a.data_dir),
        "ft_dir": str(a.ft_dir) if a.ft_dir else None,
        "sim_dir": str(a.sim_dir),
    }
    (a.out_dir / "cnn_m1_meta.json").write_text(json.dumps(meta, indent=2))
    log("saved to", a.out_dir)


# ====================================================================== main
def main(argv=None):
    a = parse_args(argv)
    t0 = time.time()
    log(f"stage={a.stage} debug={a.debug} cpus={a.n_cpus} dataloader_workers={a.num_workers} "
        f"cache_workers={a.cache_workers}")
    st = load_split_table(a)

    if a.stage in ("cache", "all"):
        wave_path, scale = build_cache(st, a)
        preflight(st, wave_path, a)

    if a.stage in ("preflight", "train", "all"):
        info = cache_status(st, a.cache_dir, a.channels)
        if info is None:
            raise SystemExit(f"No valid cache in {a.cache_dir} for this dataset/config. Run --stage cache first.")
        if a.stage == "preflight":
            preflight(st, info[0], a)

    if a.stage in ("train", "all"):
        train_stage(a, st, *info)

    log(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
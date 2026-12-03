#!/usr/bin/env python
"""CNN M1: 4-channel phased-array waveform classifier (batch-job version of cnn_m1_pa4.ipynb).

Stages
------
  cache  CPU only. Extract the PA channels from the HDF5 shards into a normalized float16
         memmap, then write the pre-flight checks (noise level by class, example traces).
  train  GPU. Train the CNN from the cache, evaluate on val/test, compare with the BDT, save.
  all    cache, then train (default).

Prerequisite: the BDT notebook must have written models/split_table.csv.gz, using the same
data / sim directories, so the CNN sees exactly the same train/val/test events.

Time window (noise-leakage test)
--------------------------------
  --sample-start / --sample-end select which samples [start, end) of the 2048-sample trace the CNN
  sees. The cache always stores the full trace, so changing the window needs NO cache rebuild.
  In the simulation the pulse sits at ~500-700, so e.g.
      --sample-start 0   --sample-end 500    noise only (pulse not visible)
      --sample-start 1000 --sample-end 2000  late window (weaker reflection pulse only)
  If the classes can still be separated from such a window, the noise pattern differs between
  data and simulation. Each window gets its own default output dir (<out-dir>_w<start>-<end>).
  Polarity is NOT randomized: the CNN is polarity-aware. Time-shift augmentation is applied
  inside the selected window only (so no pulse can leak in from outside the window).

Examples
--------
  python train_cnn_m1.py --stage cache
  python train_cnn_m1.py --stage train                                   # full trace
  python train_cnn_m1.py --stage train --sample-start 0 --sample-end 500 # noise-only test
  python train_cnn_m1.py --stage train --resume        # continue after a time-out
  python train_cnn_m1.py --stage preflight --sample-start 0 --sample-end 500  # example plots of the window the CNN sees
  python train_cnn_m1.py --stage all --debug           # fast end-to-end check
"""
import os

# Must be set before numpy is imported: avoid thread oversubscription in workers.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import hashlib
import json
import multiprocessing as mp
import sys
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
READ_BLOCK = 4096          # events per read call inside a cache worker (bounds memory)


def log(*a):
    print(*a, flush=True)


# ====================================================================== arguments
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=["cache", "preflight", "train", "all"], default="all")
    p.add_argument("--root", type=Path, default=Path(DEFAULT_ROOT))
    p.add_argument("--data-dir", type=Path, default=None, help="default: <root>/ml_dataset/data/station23_2022_LT")
    p.add_argument("--sim-dir", type=Path, default=None, help="default: <root>/ml_dataset/sim/nc_cr_proxy_full_set")
    p.add_argument("--model-dir", type=Path, default=None, help="default: <root>/models (holds split_table.csv.gz)")
    p.add_argument("--cache-dir", type=Path, default=None, help="default: <root>/ml_dataset/cache/pa4")
    p.add_argument("--out-dir", type=Path, default=None, help="default: <model-dir>/cnn_m1")
    p.add_argument("--channels", type=int, nargs="+", default=[0, 1, 2, 3], help="PA_CHS in build_ml_run_h5.py")
    p.add_argument("--seed", type=int, default=23)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--sample-start", type=int, default=0, help="first sample (inclusive) of the window fed to the CNN")
    p.add_argument("--sample-end", type=int, default=N_SAMPLES, help="last sample (exclusive) of the window fed to the CNN")
    p.add_argument("--max-shift", type=int, default=100,
                   help="augmentation: joint circular time shift inside the window, +- samples (0 = off)")
    p.add_argument("--amp-jitter", type=float, default=0.05, help="augmentation: joint gain jitter, +- fraction")
    p.add_argument("--target-bkg-eff", type=float, default=1e-2, help="keep equal to the BDT notebook")
    p.add_argument("--num-workers", type=int, default=None, help="DataLoader workers (default: cpus-1, max 12)")
    p.add_argument("--cache-workers", type=int, default=None, help="cache-build processes (default: cpus, max 16)")
    p.add_argument("--rebuild-cache", action="store_true")
    p.add_argument("--resume", action="store_true", help="continue from <out-dir>/last.pt if it exists")
    p.add_argument("--debug", action="store_true", help="small subset, 3 epochs, separate cache/out dirs")
    p.add_argument("--debug-n", type=int, default=5000, help="events per (split, label) in a debug run")
    a = p.parse_args(argv)

    if not (0 <= a.sample_start < a.sample_end <= N_SAMPLES):
        p.error(f"need 0 <= --sample-start < --sample-end <= {N_SAMPLES}, got {a.sample_start}, {a.sample_end}")
    if a.sample_end - a.sample_start < 64:
        p.error("window must be at least 64 samples long (the CNN downsamples by 16)")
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
    if not user_out_dir and not a.full_window:
        a.out_dir = a.out_dir.with_name(f"{a.out_dir.name}_w{a.sample_start}-{a.sample_end}")
    if a.debug:
        a.epochs = min(a.epochs, 3)
        a.cache_dir = a.cache_dir.with_name(a.cache_dir.name + "_debug")
        a.out_dir = a.out_dir.with_name(a.out_dir.name + "_debug")
    return a


# ====================================================================== events / splits
def load_split_table(a):
    if not a.split_table.exists():
        raise FileNotFoundError(f"{a.split_table} not found. Run the BDT notebook first (it writes the split table).")
    st = pd.read_csv(a.split_table)
    st = st.sort_values(["source_type", "file", "event_index"]).reset_index(drop=True)
    if a.debug:
        st = st.groupby(["split", "label"], group_keys=False).head(a.debug_n).reset_index(drop=True)
    st["path"] = st["source_type"].map({0: str(a.data_dir), 1: str(a.sim_dir)}) + "/" + st["file"]
    st["lgE"] = st["file"].str.extract(r"lgE(\d+(?:\.\d+)?)")[0].astype(float)

    missing = [p for p in st["path"].unique() if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} shard files from the split table are missing, e.g. {missing[:3]}. "
                                "--data-dir / --sim-dir must match the BDT notebook.")
    log(f"{len(st):,} events from {st['path'].nunique():,} files")
    log(pd.crosstab(st["split"], st["label"]))
    return st


# ====================================================================== PA-channel cache
def read_pa(path, evt_idx, channels):
    # Read selected events and channels from one shard; decompresses each needed chunk once.
    evt_idx = np.asarray(evt_idx)
    out = np.empty((len(evt_idx), len(channels), N_SAMPLES), np.float32)
    with h5py.File(path, "r") as h5:
        ds = h5["waveforms"]
        chunk = (getattr(ds, "chunks", None) or (64,))[0]
        blocks = evt_idx // chunk
        for b in np.unique(blocks):
            sel = np.flatnonzero(blocks == b)
            lo, hi = int(b) * chunk, min((int(b) + 1) * chunk, ds.shape[0])
            blk = ds[lo:hi]                                    # [<=chunk, 24, 2048]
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
    x = np.concatenate(chunks)                                 # [N, C, T]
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
    # Changes if the events, the shard paths (directory), the shard contents (size / mtime) or the
    # channel list change, so a regenerated or moved dataset never silently reuses an old cache.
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
    # Returns (wave_path, scale) if a valid cache exists for this split table and data, else None.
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


# ====================================================================== pre-flight checks
def preflight(st, wave_path, a):
    a.out_dir.mkdir(parents=True, exist_ok=True)
    wave = np.load(wave_path, mmap_mode="r")
    log(f"cache: {wave.shape} {wave.dtype} {wave.nbytes / 1e9:.2f} GB")

    for name, row in [("data", st[st["source_type"] == 0].iloc[0]), ("sim", st[st["source_type"] == 1].iloc[0])]:
        with h5py.File(row["path"], "r") as h5:
            dt = h5["trace_delta_t"][int(row["event_index"]), :][a.channels]
        log(f"{name}: trace_delta_t (PA ch) = {np.round(dt, 4)} -> window = {dt[0] * N_SAMPLES:.1f} (same units as dt)")

    rng = np.random.default_rng(a.seed)
    rows = {}
    for lab in (0, 1):
        pool = st.index[(st["split"] == "train") & (st["label"] == lab)].to_numpy()
        rows[lab] = np.sort(rng.choice(pool, size=min(4000, len(pool)), replace=False))
    t0, t1 = a.sample_start, a.sample_end         # the window the CNN actually sees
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
    if ((tab["median_ratio_sig/bkg"] < 0.8) | (tab["median_ratio_sig/bkg"] > 1.25)).any():
        log("\nWARNING: median noise level differs by >20% between data and simulation. "
            "The CNN can exploit this; consider matching the noise before trusting the result.")

    fig, axes = plt.subplots(2, 3, figsize=(15, 6), sharex=True)
    for r_i, (lab, name) in enumerate([(0, "background (data)"), (1, "signal (sim)")]):
        for k, ax in enumerate(axes[r_i]):
            ev = wave[rows[lab][k], :, t0:t1].astype(np.float32)
            for c in range(ev.shape[0]):
                ax.plot(np.arange(t0, t1), ev[c] + 12 * c, lw=0.7, label=f"ch{a.channels[c]}")
            ax.set_title(f"{name}, cache row {rows[lab][k]}", fontsize=9)
    for ax in axes[1]:
        ax.set_xlabel("sample")
    axes[0, 0].legend(fontsize=7, loc="upper right")
    fig.suptitle(f"CNN input (normalized, before augmentation), window [{t0}, {t1})", fontsize=10)
    fig.tight_layout()
    fig.savefig(a.out_dir / "preflight_examples.png", dpi=120)
    plt.close(fig)


# ====================================================================== metrics (no torch needed)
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
    if not use_cuda:
        log("WARNING: no GPU found; training on CPU will be very slow.")
    a.out_dir.mkdir(parents=True, exist_ok=True)

    class PAWaveDataset(Dataset):
        # Reads normalized PA waveforms from the float16 memmap cache.
        def __init__(self, path, rows, labels, t0, t1):
            self.path, self.rows, self.labels = str(path), np.asarray(rows), np.asarray(labels, np.float32)
            self.t0, self.t1 = t0, t1                 # sample window [t0, t1)
            self._mm = None

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, i):
            if self._mm is None:                      # opened lazily, once per worker process
                self._mm = np.load(self.path, mmap_mode="r")
            x = np.asarray(self._mm[self.rows[i], :, self.t0:self.t1], dtype=np.float32)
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
            self.stem = nn.Sequential(nn.Conv1d(in_ch, widths[0], stem_k, padding=stem_k // 2, bias=False),
                                      nn.BatchNorm1d(widths[0]), nn.GELU())
            blocks, c_prev = [], widths[0]
            for w in widths:
                blocks.append(ResBlock(c_prev, w, stride=2, k=k))
                c_prev = w
            self.stages = nn.Sequential(*blocks)
            self.head = nn.Sequential(nn.Linear(2 * c_prev, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, 1))

        def forward(self, x):                         # x: [B, C, T]
            h = self.stages(self.stem(x))             # [B, 128, T/16]
            h = torch.cat([h.amax(dim=-1), h.mean(dim=-1)], dim=1)
            return self.head(h).squeeze(1)            # logits

    def augment(x):
        # Joint (all-channel) time shift and gain jitter, done on the GPU. No polarity flip.
        # The shift is circular inside the already-cropped window, so nothing from outside leaks in.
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
    log(f"input window: samples [{a.sample_start}, {a.sample_end}) = {n_win} samples | polarity flip: off | out dir: {a.out_dir}")
    datasets = {s: PAWaveDataset(wave_path, idx, st.loc[idx, "label"].to_numpy(), a.sample_start, a.sample_end)
                for s, idx in split_idx.items()}
    for s, d in datasets.items():
        if len(np.unique(d.labels)) < 2:
            raise ValueError(f"{s} split has fewer than two classes")

    def make_loader(split, shuffle):
        kw = dict(num_workers=a.num_workers, pin_memory=use_cuda, persistent_workers=a.num_workers > 0)
        if a.num_workers > 0:
            kw["prefetch_factor"] = 4
        return DataLoader(datasets[split], batch_size=a.batch_size if shuffle else 4 * a.batch_size,
                          shuffle=shuffle, drop_last=shuffle, **kw)

    loaders = {"train": make_loader("train", True), "val": make_loader("val", False), "test": make_loader("test", False)}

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
    if not use_sig_eff:
        log("val has <10 expected bkg events at the target efficiency -> early stopping on AUC only")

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
    elif a.resume:
        log(f"--resume given but {ckpt_path} not found; starting fresh")

    # ---------------------------------------------------------------- train loop
    t_start = time.time()
    if bad_epochs >= a.patience or start_epoch > a.epochs:
        log("training already finished in the checkpoint; going straight to evaluation")
    for epoch in range(start_epoch, a.epochs + 1):
        if bad_epochs >= a.patience:
            break
        model.train()
        t0, loss_sum, n_seen = time.time(), torch.zeros((), device=device), 0
        for x, y in loaders["train"]:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            x = augment(x)
            w = y * w_pos + (1 - y) * w_neg
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_cuda):
                logits = model(x)
            loss = (F.binary_cross_entropy_with_logits(logits.float(), y, reduction="none") * w).sum() / w.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            loss_sum += loss.detach() * len(y)
            n_seen += len(y)

        s_val = predict_logits(model, loaders["val"])
        auc = float(roc_auc_score(y_val, s_val))
        eff, _ = sig_eff_at(y_val, s_val, a.target_bkg_eff)
        crit = float(eff + 1e-3 * auc) if use_sig_eff else auc
        history.append({"epoch": epoch, "train_loss": float(loss_sum) / n_seen, "val_auc": auc, "val_sig_eff": eff,
                        "lr": float(sched.get_last_lr()[0]), "sec": time.time() - t0})
        improved = crit > best
        if improved:
            best, best_epoch, bad_epochs = crit, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
        log(f"epoch {epoch:3d} | loss {history[-1]['train_loss']:.4f} | val AUC {auc:.4f} | "
            f"val sig eff@{a.target_bkg_eff:g} {eff:.4f} | {history[-1]['sec']:.0f} s {'*' if improved else ''}")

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
    log(f"\nbest epoch: {best_epoch} (selection criterion) | training time this run {time.time() - t_start:.0f} s")

    # ---------------------------------------------------------------- validation
    s_val = predict_logits(model, loaders["val"])
    auc_val = report("VALIDATION", y_val, s_val)
    _, thr_val = sig_eff_at(y_val, s_val, a.target_bkg_eff)
    if not np.isfinite(thr_val):
        thr_val = float(s_val[y_val == 0].max()) + 1e-6
        log("WARNING: val has too few bkg events for this target; using the highest bkg logit as threshold")
    log(f"\nthreshold (logit) for bkg eff {a.target_bkg_eff:g}: {thr_val:.4f}")

    # ---------------------------------------------------------------- test (used only here)
    y_te = datasets["test"].labels
    s_te = predict_logits(model, loaders["test"])
    auc_te = report("TEST", y_te, s_te)

    te = st.loc[split_idx["test"]].assign(logit=s_te)
    te["passed"] = te["logit"] >= thr_val
    bkg_eff_te = float(te.loc[te["label"] == 0, "passed"].mean())
    sig_eff_te = float(te.loc[te["label"] == 1, "passed"].mean())
    n_sig_te = int((te["label"] == 1).sum())
    sig_err = float(np.sqrt(sig_eff_te * (1 - sig_eff_te) / n_sig_te))
    log(f"\nAt the validation threshold: bkg eff = {bkg_eff_te:.4g}, sig eff = {sig_eff_te:.4g} +- {sig_err:.4f} (binomial)")

    bdt_path = a.model_dir / "bdt_baseline_meta.json"
    if bdt_path.exists():
        bdt = json.loads(bdt_path.read_text())
        cmp_ = pd.DataFrame({
            "BDT": [bdt["metrics_test"]["auc"], bdt["test_bkg_eff_at_threshold"], bdt["test_sig_eff_at_threshold"]],
            "CNN M1": [auc_te, bkg_eff_te, sig_eff_te],
        }, index=["test ROC AUC", "test bkg eff at val threshold", "test sig eff at val threshold"])
        log("\nCNN vs BDT (test set):")
        log(cmp_.round(4).to_string())
        if bdt.get("target_bkg_eff") != a.target_bkg_eff:
            log(f"NOTE: BDT used target_bkg_eff={bdt.get('target_bkg_eff')} but CNN uses {a.target_bkg_eff}; "
                "set them equal for a fair comparison.")
        log(f"\nM1 check: CNN sig eff - BDT sig eff = {sig_eff_te - bdt['test_sig_eff_at_threshold']:+.4f} "
            f"(statistical error ~ {sig_err:.4f}; compare at similar realized bkg eff)")
    else:
        log(f"\n{bdt_path} not found; run the BDT notebook to enable the comparison.")

    eff_lgE = (te[te["label"] == 1].dropna(subset=["lgE"]).groupby("lgE")["passed"].agg(["mean", "size"])
               .rename(columns={"mean": "sig_eff", "size": "n_events"}))
    eff_lgE["err"] = np.sqrt(eff_lgE["sig_eff"] * (1 - eff_lgE["sig_eff"]) / eff_lgE["n_events"])
    log("\nsignal efficiency vs lgE (test):")
    log(eff_lgE.round(4).to_string())

    # ---------------------------------------------------------------- plots
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    ax[0, 0].plot(hist["epoch"], hist["train_loss"], label="train loss")
    ax[0, 0].set(xlabel="epoch", ylabel="weighted BCE", title="Training loss")
    ax2 = ax[0, 0].twinx()
    ax2.plot(hist["epoch"], hist["val_auc"], "C1", label="val AUC")
    ax2.plot(hist["epoch"], hist["val_sig_eff"], "C2", label=f"val sig eff @ {a.target_bkg_eff:g}")
    ax2.set_ylabel("validation")
    ax[0, 0].legend(loc="center left")
    ax2.legend(loc="center right")

    lo, hi = np.percentile(s_val, [0.1, 99.9])
    bins = np.linspace(lo, hi, 100)
    for lab, name in [(0, "background"), (1, "signal")]:
        ax[0, 1].hist(s_val[y_val == lab], bins=bins, histtype="step", lw=2, density=True, label=f"{name} (val)")
    ax[0, 1].axvline(thr_val, ls="--", c="k", lw=1, label="threshold")
    ax[0, 1].set(yscale="log", xlabel="CNN logit", ylabel="density",
                 title=f"Validation scores (samples {a.sample_start}-{a.sample_end})")
    ax[0, 1].legend(fontsize=8)

    for name, y, s in [("val", y_val, s_val), ("test", y_te, s_te)]:
        f_, t_, _ = roc_curve(y, s)
        ax[1, 0].plot(f_, t_, lw=2, label=f"{name}: AUC = {roc_auc_score(y, s):.4f}")
    ax[1, 0].set(xscale="log", xlim=(1 / max((y_te == 0).sum(), 10), 1), ylim=(0, 1.02),
                 xlabel="background efficiency", ylabel="signal efficiency", title="ROC")
    ax[1, 0].grid(alpha=0.3, which="both")
    ax[1, 0].legend()

    if len(eff_lgE):
        ax[1, 1].errorbar(eff_lgE.index, eff_lgE["sig_eff"], yerr=eff_lgE["err"], fmt="o-", capsize=3)
    ax[1, 1].set(xlabel="lg(E / eV)", ylabel="signal efficiency", ylim=(0, 1.02),
                 title=f"Test: sig eff vs energy (bkg eff ~ {a.target_bkg_eff:g})")
    ax[1, 1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(a.out_dir / "summary.png", dpi=120)
    plt.close(fig)

    # ---------------------------------------------------------------- save
    torch.save({"state_dict": best_state, "scale": np.asarray(scale).tolist(), "channels": a.channels,
                "n_samples": n_win, "window": [a.sample_start, a.sample_end], "polarity_flip": False,
                "arch": {"widths": [32, 64, 128, 128], "stem_k": 15, "k": 7, "dropout": a.dropout}},
               a.out_dir / "cnn_m1_best.pt")
    hist.to_csv(a.out_dir / "history.csv", index=False)
    for name, part, s in [("val", st.loc[split_idx["val"]], s_val), ("test", st.loc[split_idx["test"]], s_te)]:
        part.assign(logit=s)[["file", "event_index", "source_type", "label", "split", "logit"]].to_csv(
            a.out_dir / f"predictions_{name}.csv.gz", index=False)
    meta = {
        "debug": a.debug, "seed": a.seed, "channels": a.channels,
        "window": [a.sample_start, a.sample_end], "polarity_flip": False, "target_bkg_eff": a.target_bkg_eff,
        "threshold_logit_from_val": float(thr_val), "val_auc": auc_val, "test_auc": auc_te,
        "test_bkg_eff_at_threshold": bkg_eff_te, "test_sig_eff_at_threshold": sig_eff_te,
        "best_epoch": best_epoch,
        "hyperparams": {"batch_size": a.batch_size, "epochs_run": len(hist), "lr": a.lr,
                        "weight_decay": a.weight_decay, "dropout": a.dropout, "max_shift": a.max_shift,
                        "amp_jitter": a.amp_jitter},
        "data_dir": str(a.data_dir), "sim_dir": str(a.sim_dir),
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
            raise SystemExit(f"No valid cache in {a.cache_dir} for this split table / data / channel list "
                             "(missing, or the shards changed). Run with --stage cache first.")
        if a.stage == "preflight" or (a.stage == "train" and not (a.out_dir / "preflight_examples.png").exists()):
            preflight(st, info[0], a)

    if a.stage in ("train", "all"):
        train_stage(a, st, *info)

    log(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

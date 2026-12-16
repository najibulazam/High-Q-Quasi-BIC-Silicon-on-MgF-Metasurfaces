# benchmark/common.py
"""Shared code for the benchmark pipeline: paths, console output, frozen data split, model zoo and metrics.

Every stage script imports this module. Nothing here starts a long job.

Modes (environment variable BENCH_MODE, set by pipeline.py):
    full    the real benchmark, results in benchmark/results/
    smoke   a few minutes on a small subset with tiny epochs, results in benchmark/_smoke/ (never pushed)
"""
import hashlib
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore", message=".*epoch parameter in `scheduler.step\\(\\)`.*")
warnings.filterwarnings("ignore", message=".*enable_nested_tensor is True.*")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.chdir(ROOT)
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

if sys.platform == "win32":
    os.system("")  # enables ANSI colours in the Windows terminal
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
import yaml

# ---------------------------------------------------------------- console output (same style as run_sweep.py)
CLR_RESET = "\033[0m"
CLR_BOLD = "\033[1m"
CLR_CYAN = "\033[1;36m"
CLR_GREEN = "\033[1;32m"
CLR_YELLOW = "\033[1;33m"
CLR_BLUE = "\033[1;34m"
CLR_MAGENTA = "\033[1;35m"
CLR_RED = "\033[1;31m"
CLR_GRAY = "\033[90m"

TAG_COLOURS = {"DONE": CLR_GREEN, "OK": CLR_GREEN, "SAVED": CLR_GREEN, "PUSH": CLR_GREEN, "SKIP": CLR_GRAY,
               "WARN": CLR_YELLOW, "RESUME": CLR_YELLOW, "ERROR": CLR_RED, "FAILED": CLR_RED,
               "TRAIN": CLR_MAGENTA, "EVAL": CLR_MAGENTA, "FIT": CLR_MAGENTA, "DATA": CLR_BLUE, "INFO": CLR_BLUE,
               "CONFIG": CLR_BLUE, "STAGE": CLR_CYAN, "CHECK": CLR_BLUE}


def say(tag, msg):
    c = TAG_COLOURS.get(tag, CLR_BLUE)
    print(f"{c}[{tag}]{CLR_RESET}{' ' * max(1, 8 - len(tag))}{msg}", flush=True)


def sub(msg):
    print(f"  {CLR_GRAY}|--{CLR_RESET} {msg}", flush=True)


def banner(title):
    print(f"{CLR_CYAN}{'=' * 72}{CLR_RESET}", flush=True)
    print(f" {CLR_BOLD}{title}{CLR_RESET}", flush=True)
    print(f"{CLR_CYAN}{'=' * 72}{CLR_RESET}", flush=True)


def rule():
    print(f"{CLR_GRAY}{'-' * 72}{CLR_RESET}", flush=True)


def fail(msg):
    """Stops the stage with a clear message. pipeline.py then stops the whole run."""
    say("ERROR", msg)
    sys.exit(1)


# ---------------------------------------------------------------- config and mode
with open(os.path.join(ROOT, "config.yaml"), "r", encoding="utf-8") as f:
    CONFIG = yaml.safe_load(f)
if "benchmark" not in CONFIG:
    fail("config.yaml has no 'benchmark' section")

MODE = os.environ.get("BENCH_MODE", "full")
SMOKE = MODE == "smoke"
B = dict(CONFIG["benchmark"])
B["data_efficiency"] = dict(B["data_efficiency"])

# training schedules
#   forward: AdamW, linear warm-up then one cosine decay (no restarts), settings tuned per model on validation
#   inverse: the original MetaViT recipe (Adam, SGDR T0 / T_mult 2)
SC = CONFIG["specvit"]
MC = CONFIG["metavit"]
FWD_EPOCHS = int(B["forward_epochs"])
FWD_WARMUP = max(1, int(round(B["forward_warmup_frac"] * FWD_EPOCHS)))
INV_T0, INV_CYCLES, INV_LR = MC["scheduler_T0"], B.get("inverse_cycles", MC["n_cycles"]), MC["learning_rate"]
INV_WARMUP = MC["warmup_epochs"]
BATCH = CONFIG["dataset"]["batch_size"]

if SMOKE:
    B.update(n_samples=600, seeds=[42, 1], bootstrap=50, latency_repeats=5, gp_max_train=200, screen_candidates=4)
    B["data_efficiency"].update(fractions=[0.5], seeds=[42])
    FWD_EPOCHS, FWD_WARMUP, INV_T0, INV_CYCLES, INV_WARMUP = 4, 1, 2, 2, 2

SEEDS = list(B["seeds"])
PRIMARY_SEED = B["primary_seed"]
if PRIMARY_SEED not in SEEDS:
    fail("benchmark.primary_seed must be one of benchmark.seeds")
INV_EPOCHS = sum(INV_T0 * 2 ** i for i in range(INV_CYCLES))

CSV_PATH = os.path.join(ROOT, CONFIG["dataset"]["output_csv"])
N_PTS = CONFIG["simulation"]["wavelength_points"]
GEO_COLS = ["H_um", "Px_um", "Py_um", "R1_um", "R2_um"]
PARAM_NAMES = ["H", "Px", "Py", "R1", "R2"]
# sampling box of run_sweep.py (um)
BOX_LO = np.array([0.78, 4.02, 2.32, 0.31, 1.115])
BOX_HI = np.array([0.82, 4.07, 2.36, 0.46, 1.130])

# ---------------------------------------------------------------- paths
BASE = os.path.join(HERE, "_smoke") if SMOKE else HERE
RES = os.path.join(BASE, "results")              # committed and pushed (full mode)
DIR_DATA = os.path.join(BASE, "data")            # snapshot of the CSV, not committed
DIR_CKPT = os.path.join(BASE, "checkpoints")     # model weights and raw predictions, not committed
DIR_SPLIT = os.path.join(RES, "data")
DIR_HIST = os.path.join(RES, "history")
DIR_CLASSIC = os.path.join(RES, "classical")
DIR_EVAL = os.path.join(RES, "evaluation")
DIR_EFF = os.path.join(RES, "data_efficiency")
DIR_REPORT = os.path.join(RES, "report")
DIR_PRED = os.path.join(DIR_CKPT, "predictions")
DIR_FDTD = os.path.join(RES, "fdtd")
DIR_TUNE = os.path.join(RES, "tuning")            # forward-model settings chosen on validation, tandem surrogate
DIR_STATE = os.path.join(RES, "state")           # one marker per finished stage, written by pipeline.py
DIR_FDTD_WORK = os.path.join(BASE, "fdtd_work")  # private copy of the .fsp, not committed
DIR_LOGS = os.path.join(HERE, "logs")
for d in (RES, DIR_DATA, DIR_CKPT, DIR_SPLIT, DIR_HIST, DIR_CLASSIC, DIR_EVAL, DIR_EFF, DIR_REPORT, DIR_PRED, DIR_FDTD, DIR_STATE, DIR_TUNE):
    os.makedirs(d, exist_ok=True)

SNAPSHOT = os.path.join(DIR_DATA, "snapshot.npz")
SPLIT_FILE = os.path.join(DIR_SPLIT, "split.json")


# ---------------------------------------------------------------- small helpers
def save_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default)
    os.replace(tmp, path)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serialisable: {type(o)}")


def array_sha256(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a, dtype=np.float64)
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def git_push(message, paths=("benchmark/results", "benchmark/logs")):
    """Commit + push from inside a long stage. Never stops the stage; returns True when pushed."""
    import subprocess
    if SMOKE or os.environ.get("BENCH_NO_PUSH") == "1":
        return False
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")

    def git(*a):
        return subprocess.run(["git", *a], capture_output=True, text=True, encoding="utf-8", errors="replace", env=env,
                              timeout=300, cwd=ROOT)
    try:
        git("add", *paths)
        git("commit", "-m", message)
        for _ in range(2):
            p = git("push", "origin", "HEAD")
            if p.returncode == 0:
                say("PUSH", message)
                return True
            if git("pull", "--rebase", "--autostash", "origin", "HEAD").returncode:
                git("rebase", "--abort")
                break
        say("WARN", f"push failed, will retry later: {p.stderr.strip()[-200:]}")
    except Exception as e:
        say("WARN", f"push error: {e}")
    return False


def fmt_time(sec):
    sec = int(sec)
    return f"{sec // 3600:d}h {sec % 3600 // 60:02d}m {sec % 60:02d}s" if sec >= 3600 else f"{sec // 60:d}m {sec % 60:02d}s"


def set_seed(seed):
    import random
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_device():
    import torch
    if torch.cuda.is_available():
        try:
            torch.zeros(1, device="cuda")
            return torch.device("cuda")
        except Exception as e:
            say("WARN", f"CUDA is present but not usable: {e}")
    if not SMOKE and os.environ.get("BENCH_ALLOW_CPU") != "1":
        fail("no usable CUDA GPU. Install the CUDA build of torch (see requirements.txt).")
    return torch.device("cpu")


# ---------------------------------------------------------------- data
class Data:
    """Frozen snapshot + locked split. Scaling is fitted on the training split only.

    train_frac < 1 keeps a nested random subset of the training split (data-efficiency study);
    the subset order is stored in split.json, so 10% is inside 25%, which is inside 50%.
    """

    def __init__(self, train_frac=1.0):
        from sklearn.preprocessing import StandardScaler
        if not (os.path.exists(SPLIT_FILE) and os.path.exists(SNAPSHOT)):
            fail("split or snapshot missing: run stage s1_prepare_data first")
        s = load_json(SPLIT_FILE)
        z = np.load(SNAPSHOT)
        geo, spec, self.wl = z["geo"], z["spec"], z["wl"]
        if array_sha256(geo, spec) != s["data_sha256"]:
            fail("snapshot does not match split.json (data changed after the split was locked)")
        self.rows = {k: np.asarray(s[k], dtype=int) for k in ("train", "val", "test")}
        if train_frac < 1.0:
            order = np.asarray(s["train_order"], dtype=int)
            self.rows["train"] = np.sort(order[: int(round(train_frac * len(order)))])
        self.train_frac = train_frac
        self.X = {k: geo[v] for k, v in self.rows.items()}
        self.Y = {k: spec[v] for k, v in self.rows.items()}
        self.scaler_geo = StandardScaler().fit(self.X["train"])
        self.mu = float(self.Y["train"].mean())
        self.sd = float(self.Y["train"].std())

    def gn(self, split):
        return self.scaler_geo.transform(self.X[split])

    def yn(self, split):
        return (self.Y[split] - self.mu) / (self.sd + 1e-8)

    def g_to_um(self, gn):
        return self.scaler_geo.inverse_transform(gn)

    def g_from_um(self, gu):
        return self.scaler_geo.transform(gu)

    def y_to_raw(self, yn):
        return yn * (self.sd + 1e-8) + self.mu

    def y_from_raw(self, y):
        return (y - self.mu) / (self.sd + 1e-8)

    def tensors(self, split, device):
        import torch
        return (torch.tensor(self.gn(split), dtype=torch.float32, device=device),
                torch.tensor(self.yn(split), dtype=torch.float32, device=device))


# ---------------------------------------------------------------- model zoo
FORWARD_LABELS = {"mlp": "MLP", "resmlp": "ResMLP", "cnn": "1D-CNN decoder", "specvit": "SpecViT (proposed)"}

# name -> (architecture, training mode)
INVERSE_SPECS = {
    "direct_mlp": ("mlp", "direct"),
    "direct_cnn": ("cnn", "direct"),
    "direct_metavit": ("metavit", "direct"),
    "tandem_mlp": ("mlp", "tandem"),
    "tandem_cnn": ("cnn", "tandem"),
    "tandem_metavit": ("metavit", "tandem"),
    "tandem_metavit_no_anchor": ("metavit", "no_anchor"),
    "tandem_metavit_no_warmup": ("metavit", "no_warmup"),
    "mdn": ("mdn", "mdn"),
    "cvae": ("cvae", "cvae"),
}
INVERSE_LABELS = {
    "direct_mlp": "Direct MLP", "direct_cnn": "Direct 1D-CNN", "direct_metavit": "Direct MetaViT",
    "tandem_mlp": "Tandem MLP", "tandem_cnn": "Tandem 1D-CNN", "tandem_metavit": "Tandem MetaViT (proposed)",
    "tandem_metavit_no_anchor": "Tandem MetaViT, no anchor", "tandem_metavit_no_warmup": "Tandem MetaViT, no warm-up",
    "mdn": "MDN (K=5)", "cvae": "cVAE",
    "knn_lookup": "k-NN lookup", "rf_inverse": "Random forest",
}
CLASSICAL_FORWARD = ["poly_ridge", "knn", "random_forest", "extra_trees", "gbrt", "gp"]
CLASSICAL_FORWARD_LABELS = {"poly_ridge": "Polynomial ridge", "knn": "k-NN", "random_forest": "Random forest",
                            "extra_trees": "Extra trees", "gbrt": "Gradient boosting", "gp": "Gaussian process"}
CLASSICAL_INVERSE = ["knn_lookup", "rf_inverse"]

for _m in B["forward_models"]:
    if _m not in FORWARD_LABELS:
        fail(f"unknown forward model in config: {_m}")
for _m in B["inverse_models"]:
    if _m not in INVERSE_SPECS:
        fail(f"unknown inverse model in config: {_m}")
if not set(B["data_efficiency"]["seeds"]) <= set(SEEDS) or not set(B["data_efficiency"]["models"]) <= set(B["forward_models"]):
    fail("data_efficiency seeds / models must be subsets of benchmark.seeds / forward_models (the 100% point is reused)")
if B["proposed_forward"] not in B["forward_models"] or B["proposed_inverse"] not in B["inverse_models"]:
    fail("proposed models must be listed in forward_models / inverse_models")
if B["tandem_surrogate"] != "auto" and B["tandem_surrogate"] not in B["forward_models"]:
    fail("benchmark.tandem_surrogate must be 'auto' or one of benchmark.forward_models")


# ---------------------------------------------------------------- forward settings (tuned on validation)
def forward_grid():
    """Every forward model gets the same tuning grid (same budget), selected on validation loss."""
    import itertools
    T = B["forward_tuning"]
    return [{"lr": float(lr), "fourier": bool(fo), "dropout": float(dr)}
            for lr, fo, dr in itertools.product(T["lr"], T["fourier"], T["dropout"])]


def cfg_name(cfg):
    return f"lr {cfg['lr']:.0e} | fourier {'on' if cfg['fourier'] else 'off'} | dropout {cfg['dropout']}"


def forward_recipe(cfg):
    """Everything that defines a forward training run. A finished run is reused only if its recipe is identical."""
    return {"optimizer": "AdamW", "schedule": "linear warm-up + cosine", "epochs": FWD_EPOCHS, "warmup_epochs": FWD_WARMUP,
            "weight_decay": B["weight_decay"], "batch": BATCH, **cfg}


SELECTED_FILE = os.path.join(DIR_TUNE, "forward_selected.json")
SURROGATE_FILE = os.path.join(DIR_TUNE, "surrogate.json")


def forward_cfg(name):
    """Setting chosen for `name` by the tuning step of s3."""
    if not os.path.exists(SELECTED_FILE):
        fail("forward settings not selected yet: run s3_train_forward.py first")
    sel = load_json(SELECTED_FILE)
    if name not in sel["models"]:
        fail(f"no tuned setting for forward model '{name}': run s3_train_forward.py")
    return sel["models"][name]["cfg"]


def surrogate_arch():
    """Forward architecture used as the frozen surrogate of every tandem network (fixed at the end of s3)."""
    if not os.path.exists(SURROGATE_FILE):
        fail("tandem surrogate not chosen yet: run s3_train_forward.py first")
    return load_json(SURROGATE_FILE)["model"]


def build_forward(name, device, cfg=None):
    from models.baselines import CNNForward, MLPForward, ResMLPForward
    from models.specvit import SpecViT
    cfg = cfg if cfg is not None else forward_cfg(name)
    kw = {"fourier": cfg["fourier"], "dropout": cfg["dropout"]}
    if name == "specvit":
        m = SpecViT(num_parameters=5, spectrum_points=N_PTS, embed_dim=SC["embed_dim"], num_heads=SC["num_heads"],
                    depth=SC["depth"], dim_feedforward=SC["dim_feedforward"], head_hidden=SC["head_hidden"], **kw)
    elif name == "mlp":
        m = MLPForward(5, N_PTS, **kw)
    elif name == "resmlp":
        m = ResMLPForward(5, N_PTS, **kw)
    elif name == "cnn":
        m = CNNForward(5, N_PTS, **kw)
    else:
        raise ValueError(name)
    return m.to(device)


def build_inverse_arch(arch, device):
    from models.baselines import CNNInverse, CVAEInverse, MDNInverse, MLPInverse
    from models.metavit import MetaViT
    if arch == "metavit":
        m = MetaViT(spectrum_points=N_PTS, num_parameters=5, embed_dim=MC["embed_dim"], num_heads=MC["num_heads"],
                    depth=MC["depth"], dim_feedforward=MC["dim_feedforward"], dropout=0.1, segment_size=MC["segment_size"],
                    head_hidden=MC["head_hidden"])
    elif arch == "mlp":
        m = MLPInverse(N_PTS, 5)
    elif arch == "cnn":
        m = CNNInverse(N_PTS, 5)
    elif arch == "mdn":
        m = MDNInverse(N_PTS, 5)
    elif arch == "cvae":
        m = CVAEInverse(N_PTS, 5)
    else:
        raise ValueError(arch)
    return m.to(device)


def tag_name(name, seed, frac=1.0):
    return f"{name}_seed{seed}" if frac >= 1.0 else f"{name}_frac{int(round(frac * 100)):03d}_seed{seed}"


def tune_tag(name, k, seed):
    return f"{name}_tune{k}_seed{seed}"


def ckpt_path(name, seed, frac=1.0, tag=None):
    return os.path.join(DIR_CKPT, (tag or tag_name(name, seed, frac)) + ".pth")


def done_path(name, seed, frac=1.0, tag=None):
    return os.path.join(DIR_HIST, (tag or tag_name(name, seed, frac)) + ".done.json")


def load_weights(model, name, seed, device, frac=1.0):
    import torch
    p = ckpt_path(name, seed, frac)
    if not os.path.exists(p):
        fail(f"checkpoint missing: {p}")
    model.load_state_dict(torch.load(p, map_location=device, weights_only=True))
    model.eval()
    return model


def load_forward(name, seed, device, frac=1.0):
    return load_weights(build_forward(name, device), name, seed, device, frac)


def load_inverse(name, seed, device):
    return load_weights(build_inverse_arch(INVERSE_SPECS[name][0], device), name, seed, device)


def frozen_surrogate(device):
    """Primary-seed forward model of the surrogate architecture (surrogate_arch): frozen, used by every tandem network."""
    m = load_forward(surrogate_arch(), PRIMARY_SEED, device)
    for p in m.parameters():
        p.requires_grad = False
    return m


def predict(model, x, device, bs=1024):
    import torch
    out = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(x), bs):
            out.append(model(torch.as_tensor(x[i:i + bs], dtype=torch.float32, device=device)).float().cpu().numpy())
    return np.concatenate(out)


def n_params(model):
    return int(sum(p.numel() for p in model.parameters()))


# ---------------------------------------------------------------- metrics (wavelengths in um)
def fwhm_q(y, wl):
    i = int(np.argmax(y))
    half = y.min() + 0.5 * (y[i] - y.min())
    j, k = i, i
    while j > 0 and y[j] > half:
        j -= 1
    while k < len(y) - 1 and y[k] > half:
        k += 1
    if y[j] > half or y[k] > half:
        return np.nan, np.nan

    def cross(a, b):
        t = (half - y[a]) / (y[b] - y[a]) if y[b] != y[a] else 0.0
        return wl[a] + t * (wl[b] - wl[a])

    fw = abs(cross(k - 1, k) - cross(j, j + 1))
    return (fw, abs(wl[i]) / fw) if fw > 0 else (np.nan, np.nan)


def per_sample(A, B_, wl):
    """Per-spectrum errors used for statistics and plots. A = reference, B_ = compared."""
    res = A - B_
    ss_tot = ((A - A.mean(1, keepdims=True)) ** 2).sum(1)
    return {"mse": (res ** 2).mean(1), "mae": np.abs(res).mean(1), "r2": 1 - (res ** 2).sum(1) / np.maximum(ss_tot, 1e-12),
            "peak_err_um": np.abs(wl[A.argmax(1)] - wl[B_.argmax(1)]), "amp_err": np.abs(A.max(1) - B_.max(1))}


def spectral_metrics(A, B_, wl, ps=None):
    from sklearn.metrics import r2_score
    ps = ps or per_sample(A, B_, wl)
    fa = np.array([fwhm_q(a, wl) for a in A])
    fb = np.array([fwhm_q(b, wl) for b in B_])
    ok = np.isfinite(fa[:, 1]) & np.isfinite(fb[:, 1])
    out = {"n": int(len(A)), "R2": float(r2_score(A.ravel(), B_.ravel())), "MSE": float(ps["mse"].mean()),
           "RMSE": float(np.sqrt(ps["mse"].mean())), "MAE": float(ps["mae"].mean()),
           "R2_median": float(np.median(ps["r2"])), "R2_p05": float(np.percentile(ps["r2"], 5)), "R2_min": float(ps["r2"].min()),
           "frac_R2_gt_0.90": float(np.mean(ps["r2"] > 0.90)), "frac_R2_gt_0.95": float(np.mean(ps["r2"] > 0.95)),
           "peak_MAE_um": float(ps["peak_err_um"].mean()), "peak_median_um": float(np.median(ps["peak_err_um"])),
           "peak_max_um": float(ps["peak_err_um"].max()), "amp_MAE": float(ps["amp_err"].mean()), "n_Q": int(ok.sum())}
    if ok.any():
        out.update(FWHM_MAE_um=float(np.mean(np.abs(fa[ok, 0] - fb[ok, 0]))), Q_MAE=float(np.mean(np.abs(fa[ok, 1] - fb[ok, 1]))),
                   Q_MAPE_pct=float(100 * np.mean(np.abs(fa[ok, 1] - fb[ok, 1]) / fa[ok, 1])), Q_mean_ref=float(np.mean(fa[ok, 1])))
    return out


def bootstrap_ci(A, B_, wl, n_boot, seed=0):
    """95% percentile CI of global R2 and peak MAE over the test spectra."""
    rng = np.random.RandomState(seed)
    dl = np.abs(wl[A.argmax(1)] - wl[B_.argmax(1)])
    r2, pk = [], []
    for _ in range(n_boot):
        s = rng.randint(0, len(A), len(A))
        a, b = A[s], B_[s]
        r2.append(1 - ((a - b) ** 2).sum() / ((a - a.mean()) ** 2).sum())
        pk.append(dl[s].mean())
    return {"R2_95CI": [float(np.percentile(r2, 2.5)), float(np.percentile(r2, 97.5))],
            "peak_MAE_95CI_um": [float(np.percentile(pk, 2.5)), float(np.percentile(pk, 97.5))]}


def param_metrics(g_true_um, g_pred_um, scaler):
    from sklearn.metrics import r2_score
    tn, pn = scaler.transform(g_true_um), scaler.transform(g_pred_um)
    per = r2_score(tn, pn, multioutput="raw_values")
    mae = np.abs(g_true_um - g_pred_um).mean(0)
    inside = np.all((g_pred_um >= BOX_LO - 1e-9) & (g_pred_um <= BOX_HI + 1e-9), axis=1)
    out = {"param_R2_avg": float(per.mean()), "param_RMSE_std_units": float(np.sqrt(np.mean((tn - pn) ** 2))),
           "in_box_frac": float(inside.mean())}
    for p, r, m in zip(PARAM_NAMES, per, mae):
        out[f"param_R2_{p}"] = float(r)
        out[f"param_MAE_{p}_um"] = float(m)
    return out


def wilcoxon(a, b):
    """Paired two-sided Wilcoxon signed-rank test on per-sample errors; returns p-value and median difference."""
    from scipy.stats import wilcoxon as _w
    d = np.asarray(a) - np.asarray(b)
    if np.allclose(d, 0):
        return {"p_value": 1.0, "median_diff": 0.0}
    try:
        return {"p_value": float(_w(a, b).pvalue), "median_diff": float(np.median(d))}
    except ValueError:
        return {"p_value": None, "median_diff": float(np.median(d))}


def aggregate(rows, skip=("n", "n_Q", "seed")):
    """mean and sample s.d. over seeds for every numeric key."""
    keys = [k for k, v in rows[0].items() if isinstance(v, (int, float)) and not isinstance(v, bool) and k not in skip]
    out = {}
    for k in keys:
        vals = [r[k] for r in rows if r.get(k) is not None]
        if vals:
            out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
    out["n_seeds"] = len(rows)
    return out

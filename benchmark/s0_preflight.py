# benchmark/s0_preflight.py
"""Checks the lab PC before anything long starts. Any problem stops the pipeline.

    python benchmark/s0_preflight.py

Checks: Python packages, CUDA GPU, config, dataset size and columns, free disk, git push access,
and (BENCH_NEED_LUMERICAL=1, FDTD run only) lumapi and the .fsp project.
Writes benchmark/results/environment.json.
"""
import importlib
import platform
import shutil
import subprocess

from common import *


def count_rows(path):
    with open(path, "rb") as f:
        n = sum(1 for _ in f)
    return max(n - 1, 0)


def main():
    banner("[PREFLIGHT] Benchmark environment check")
    env, problems, warns = {"mode": MODE, "time": time.strftime("%Y-%m-%d %H:%M:%S")}, [], []
    env["python"] = platform.python_version()
    env["platform"] = platform.platform()
    env["processor"] = platform.processor()

    # ---- packages
    for pkg in ["numpy", "pandas", "sklearn", "scipy", "matplotlib", "yaml", "torch"]:
        try:
            m = importlib.import_module(pkg)
            env[pkg] = getattr(m, "__version__", "?")
            sub(f"{pkg:<11} {env[pkg]}")
        except Exception as e:
            problems.append(f"python package '{pkg}' missing ({e}). Run: pip install -r requirements.txt")

    # ---- GPU
    try:
        import torch
        env["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
            env["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
            env["cuda_version"] = torch.version.cuda
            x = torch.randn(512, 512, device="cuda")
            _ = (x @ x).sum().item()
            from models.specvit import SpecViT
            m = SpecViT().cuda()
            m(torch.randn(8, 5, device="cuda")).sum().backward()
            say("OK", f"GPU {env['gpu']} ({env['gpu_memory_gb']} GB), CUDA {env['cuda_version']}, test forward/backward passed")
        elif os.environ.get("BENCH_ALLOW_CPU") == "1":
            warns.append("no CUDA GPU, running on CPU because BENCH_ALLOW_CPU=1")
        else:
            problems.append("CUDA GPU not available to torch. Install the CUDA build of torch (see requirements.txt).")
    except Exception as e:
        problems.append(f"GPU test failed: {e}")

    # ---- config
    sub(f"seeds {SEEDS} | primary {PRIMARY_SEED} | forward epochs {FWD_EPOCHS} | inverse epochs {INV_EPOCHS} | batch {BATCH}")
    sub(f"forward tuning grid: {len(forward_grid())} settings per model | tandem surrogate: {B['tandem_surrogate']}")
    sub(f"forward models: {', '.join(B['forward_models'])}")
    sub(f"inverse models: {', '.join(B['inverse_models'])}")
    if abs(sum(B["split"]) - 1.0) > 1e-6:
        problems.append(f"benchmark.split must sum to 1, got {B['split']}")
    if N_PTS % MC["segment_size"]:
        problems.append("wavelength_points must be a multiple of metavit.segment_size")

    # ---- dataset
    env["csv"] = os.path.relpath(CSV_PATH, ROOT)
    if not os.path.exists(CSV_PATH):
        problems.append(f"dataset CSV not found: {CSV_PATH}")
    else:
        n = count_rows(CSV_PATH)
        env["csv_rows"] = n
        need = CONFIG["benchmark"]["n_samples"]
        with open(CSV_PATH, encoding="utf-8") as f:
            header = f.readline().strip().split(",")
        n_r = sum(1 for c in header if c.startswith("r_"))
        n_w = sum(1 for c in header if c.startswith("w_"))
        miss = [c for c in GEO_COLS if c not in header]
        if miss:
            problems.append(f"CSV is missing geometry columns {miss}")
        if n_r != N_PTS or n_w != N_PTS:
            problems.append(f"CSV has {n_r} r_ and {n_w} w_ columns, config says {N_PTS} wavelength points")
        if os.path.exists(SPLIT_FILE):
            say("OK", f"dataset: {n} rows; split already locked, snapshot of {load_json(SPLIT_FILE)['n_snapshot']} rows is used")
        elif n < need:
            problems.append(f"dataset has only {n} rows, benchmark needs {need} (benchmark.n_samples). "
                            f"Let run_sweep.py finish, then start again.")
        else:
            say("OK", f"dataset: {n} rows, the first {need} will be frozen into the snapshot")

    # ---- Lumerical (only for the FDTD run)
    if os.environ.get("BENCH_NEED_LUMERICAL") == "1":
        fsp = os.path.join(ROOT, B["fdtd"]["fsp_file"])
        if not os.path.exists(fsp):
            problems.append(f"Lumerical project not found: {fsp} (config benchmark.fdtd.fsp_file)")
        try:
            from lumerical import import_lumapi
            import_lumapi()
            say("OK", f"lumapi found, project {os.path.basename(fsp)}")
        except Exception as e:
            problems.append(f"lumapi cannot be imported: {e}")

    # ---- disk
    free_gb = shutil.disk_usage(ROOT).free / 1e9
    env["free_disk_gb"] = round(free_gb, 1)
    if free_gb < 10:
        problems.append(f"only {free_gb:.1f} GB free disk (need 10 GB)")
    sub(f"free disk {free_gb:.0f} GB")

    # ---- git
    gitenv = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    try:
        env["git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=ROOT).strip()
        env["git_branch"] = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], text=True, cwd=ROOT).strip()
        sub(f"git {env['git_branch']} @ {env['git_commit'][:8]}")
        if os.environ.get("BENCH_NO_PUSH") != "1":
            p = subprocess.run(["git", "push", "--dry-run", "origin", "HEAD"], capture_output=True, text=True, env=gitenv,
                               timeout=90, cwd=ROOT)
            if p.returncode:
                problems.append("git push is not possible from this PC (results would not reach GitHub): "
                                + p.stderr.strip()[-300:])
            else:
                say("OK", "git push access works")
    except Exception as e:
        problems.append(f"git check failed: {e}")

    env["problems"], env["warnings"] = problems, warns
    save_json(os.path.join(RES, "environment.json"), env)
    for w_ in warns:
        say("WARN", w_)
    if problems:
        rule()
        say("FAILED", "preflight found problems:")
        for p in problems:
            sub(f"{CLR_RED}{p}{CLR_RESET}")
        sys.exit(1)
    say("DONE", "all preflight checks passed")


if __name__ == "__main__":
    main()

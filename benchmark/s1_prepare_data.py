# benchmark/s1_prepare_data.py
"""Freezes the dataset and locks the train / val / test split. Runs once; later runs only verify.

    python benchmark/s1_prepare_data.py

1. Reads the first benchmark.n_samples rows of the sweep CSV (the sweep may still be appending rows).
2. Checks numbers: no NaN, identical wavelength grid in every row, geometry inside the sweep box.
3. Same label audit as utils/data_loader.py (peak within 2% of an edge, or peak R < 0.3, is removed).
4. Random 80/10/10 split (seed from config), stored as row indices with a SHA-256 of the data.
5. Dataset statistics (resonance wavelength, peak R, Q) for the paper.

Outputs: benchmark/data/snapshot.npz (not committed), benchmark/results/data/split.json, data_audit.json
"""
from common import *


def read_snapshot(n):
    import pandas as pd
    say("DATA", f"reading the first {n} rows of {os.path.relpath(CSV_PATH, ROOT)}")
    df = pd.read_csv(CSV_PATH, nrows=n)
    if len(df) < n:
        fail(f"CSV has only {len(df)} complete rows, need {n}")
    r_cols = sorted([c for c in df.columns if c.startswith("r_")], key=lambda c: int(c.split("_")[1]))
    w_cols = sorted([c for c in df.columns if c.startswith("w_")], key=lambda c: int(c.split("_")[1]))
    geo = df[GEO_COLS].to_numpy(dtype=np.float64)
    spec = df[r_cols].to_numpy(dtype=np.float64)
    W = df[w_cols].to_numpy(dtype=np.float64)
    if not np.isfinite(geo).all() or not np.isfinite(spec).all() or not np.isfinite(W).all():
        fail("CSV snapshot contains NaN or Inf values")
    if not np.allclose(W, W[0], rtol=0, atol=1e-9):
        fail("wavelength grid differs between rows")
    return geo, spec, W[0]


def label_audit(spec, edge_margin_frac=0.02, weak_thresh=0.3):
    L = spec.shape[1]
    margin = int(edge_margin_frac * L)
    pk, pv = spec.argmax(1), spec.max(1)
    is_edge = (pk <= margin) | (pk >= L - 1 - margin)
    is_weak = pv < weak_thresh
    keep = ~(is_edge | is_weak)
    return keep, {"n_raw": int(len(spec)), "n_edge": int(is_edge.sum()), "n_weak": int(is_weak.sum()),
                  "n_removed": int((~keep).sum()), "n_kept": int(keep.sum()),
                  "rule": f"peak within {edge_margin_frac:.0%} of a band edge, or peak R < {weak_thresh}"}


def stats(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return {"min": float(x.min()), "p05": float(np.percentile(x, 5)), "median": float(np.median(x)), "mean": float(x.mean()),
            "p95": float(np.percentile(x, 95)), "max": float(x.max()), "n": int(len(x))}


def main():
    banner("[DATA] Snapshot and locked split")
    n = B["n_samples"]

    if os.path.exists(SPLIT_FILE):
        s = load_json(SPLIT_FILE)
        if os.path.exists(SNAPSHOT):
            z = np.load(SNAPSHOT)
            if array_sha256(z["geo"], z["spec"]) == s["data_sha256"]:
                say("SKIP", f"split already locked and snapshot verified ({s['n_train']}/{s['n_val']}/{s['n_test']})")
                return
            fail("snapshot.npz differs from the locked split. Do not edit benchmark/data by hand.")
        say("RESUME", "split exists but snapshot is missing: rebuilding the snapshot from the CSV")
        geo, spec, wl = read_snapshot(s["n_snapshot"])
        if array_sha256(geo, spec) != s["data_sha256"]:
            fail("the first rows of the CSV changed after the split was locked. Restore the original CSV.")
        np.savez(SNAPSHOT, geo=geo, spec=spec, wl=wl)
        say("DONE", "snapshot rebuilt and verified")
        return

    if SMOKE:
        # smoke test: take a random subset of the available rows so the classes of samples are mixed
        geo, spec, wl = read_snapshot(min(n * 4, 4000))
        pick = np.sort(np.random.RandomState(0).choice(len(geo), n, replace=False))
        geo, spec = geo[pick], spec[pick]
    else:
        geo, spec, wl = read_snapshot(n)

    lo, hi = geo.min(0), geo.max(0)
    outside = np.any((geo < BOX_LO - 1e-6) | (geo > BOX_HI + 1e-6), axis=1)
    if outside.any():
        say("WARN", f"{outside.sum()} rows have geometry outside the sweep box")
    for p, a, b in zip(PARAM_NAMES, lo, hi):
        sub(f"{p:<3} {a:.4f} .. {b:.4f} um")
    sub(f"wavelength {wl.min():.4f} .. {wl.max():.4f} um, {len(wl)} points, index 0 = {wl[0]:.4f} um")

    keep, audit = label_audit(spec)
    say("DATA", f"label audit: removed {audit['n_removed']} of {audit['n_raw']} "
                f"(edge {audit['n_edge']}, weak {audit['n_weak']}), kept {audit['n_kept']}")
    dup = len(geo) - len(np.unique(np.round(geo, 9), axis=0))
    if dup:
        say("WARN", f"{dup} duplicate geometries in the snapshot")

    from sklearn.model_selection import train_test_split
    rows = np.where(keep)[0]
    f_tr, f_va, f_te = B["split"]
    tr, rest = train_test_split(rows, test_size=f_va + f_te, random_state=B["split_seed"])
    va, te = train_test_split(rest, test_size=f_te / (f_va + f_te), random_state=B["split_seed"])
    tr, va, te = np.sort(tr), np.sort(va), np.sort(te)
    order = np.random.RandomState(B["split_seed"]).permutation(tr)   # nested subsets for the data-efficiency study

    np.savez(SNAPSHOT, geo=geo, spec=spec, wl=wl)
    split = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "csv": os.path.relpath(CSV_PATH, ROOT), "n_snapshot": int(len(geo)),
             "data_sha256": array_sha256(geo, spec), "audit": audit, "split_fractions": B["split"], "split_seed": B["split_seed"],
             "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
             "train": tr.tolist(), "val": va.tolist(), "test": te.tolist(), "train_order": order.tolist()}
    save_json(SPLIT_FILE, split)
    say("SAVED", f"split locked: train {len(tr)} | val {len(va)} | test {len(te)} -> {os.path.relpath(SPLIT_FILE, ROOT)}")

    # ---- dataset statistics
    k = spec[keep]
    q = np.array([fwhm_q(y, wl) for y in k])
    peak_wl = wl[k.argmax(1)]
    per_split = {}
    for name, idx in (("train", tr), ("val", va), ("test", te)):
        per_split[name] = {"peak_wl_um": stats(wl[spec[idx].argmax(1)]), "peak_R": stats(spec[idx].max(1))}
    out = {"audit": audit, "n_duplicate_geometries": int(dup), "n_outside_box": int(outside.sum()),
           "geometry_um": {p: stats(geo[keep, i]) for i, p in enumerate(PARAM_NAMES)},
           "wavelength_um": {"min": float(wl.min()), "max": float(wl.max()), "points": int(len(wl))},
           "peak_wl_um": stats(peak_wl), "peak_R": stats(k.max(1)), "FWHM_um": stats(q[:, 0]), "Q": stats(q[:, 1]),
           "Q_undefined": int(np.isnan(q[:, 1]).sum()), "per_split": per_split,
           "geometry_peak_correlation": {p: float(np.corrcoef(geo[keep, i], peak_wl)[0, 1]) for i, p in enumerate(PARAM_NAMES)}}
    save_json(os.path.join(DIR_SPLIT, "data_audit.json"), out)
    sub(f"resonance {out['peak_wl_um']['min']:.3f} .. {out['peak_wl_um']['max']:.3f} um (median {out['peak_wl_um']['median']:.3f})")
    sub(f"peak R median {out['peak_R']['median']:.3f} | Q median {out['Q']['median']:.1f} "
        f"({out['Q']['min']:.1f} .. {out['Q']['max']:.1f})")
    say("DONE", "data stage finished")


if __name__ == "__main__":
    main()

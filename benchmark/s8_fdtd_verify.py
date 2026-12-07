# benchmark/s8_fdtd_verify.py
"""Full-wave (FDTD) verification of inverse designs: the final, oracle-free judge of the inverse models.

    python benchmark/s8_fdtd_verify.py

1. Sanity check: a few test geometries are re-simulated; they must reproduce their stored dataset spectra
   (R2 >= benchmark.fdtd.sanity_min_R2). A wrong .fsp stops the stage before any design is simulated.
2. benchmark.fdtd.n_targets test spectra, spread evenly over the resonance range, are given to every model in
   benchmark.fdtd.models (primary seed). Each designed geometry is simulated in Lumerical.
   k-NN lookup needs no simulation: its design is a training geometry whose FDTD spectrum is stored.
3. Metrics: FDTD spectrum of the design against the target; surrogate prediction against FDTD at the design.

Every simulation is saved at once (benchmark/results/fdtd/sims/), so a restart continues where it stopped.
"""
from common import *
from s5_evaluate import screened

DIR_SIMS = os.path.join(DIR_FDTD, "sims")
FC = B["fdtd"]


def pick_targets(Y, n, seed=42):
    """n test spectra, one from each of n equal-count bins of resonance wavelength (deterministic)."""
    order = np.argsort(Y.argmax(1), kind="stable")
    rng = np.random.RandomState(seed)
    return np.array([int(rng.choice(b)) for b in np.array_split(order, n) if len(b)])


def sim_path(model, t):
    return os.path.join(DIR_SIMS, f"{model}__t{t:05d}.json")


def designs(data, device, targets):
    """Geometry (um) of every FDTD model for the chosen test targets."""
    out = {}
    S = data.yn("test")[targets]
    surrogate = frozen_surrogate(device)
    for name in FC["models"]:
        base = name[: -len("_screened")] if name.endswith("_screened") else name
        if base not in INVERSE_SPECS:
            fail(f"unknown FDTD model '{name}' in config benchmark.fdtd.models")
        m = load_inverse(base, PRIMARY_SEED, device)
        gn = screened(m, S, surrogate, device, B["screen_candidates"]) if name != base else predict(m, S, device)
        out[name] = data.g_to_um(gn)
    return out, surrogate


def sanity(runner, data):
    p = os.path.join(DIR_FDTD, "sanity.json")
    if os.path.exists(p) and load_json(p).get("passed"):
        say("SKIP", "sanity check already passed")
        return
    say("CHECK", f"sanity: {FC['sanity_samples']} test geometries must reproduce their stored spectra")
    rows = []
    idx = pick_targets(data.Y["test"], FC["sanity_samples"], seed=7)
    for i in idx:
        t = time.time()
        wl, R = runner.simulate(data.X["test"][i])
        if len(wl) != len(data.wl) or not np.allclose(wl, data.wl, atol=1e-6):
            fail(f"FDTD wavelength grid ({len(wl)} points) differs from the dataset grid ({len(data.wl)} points)")
        y = data.Y["test"][i]
        r2 = float(1 - ((y - R) ** 2).sum() / ((y - y.mean()) ** 2).sum())
        dpk = float(abs(data.wl[y.argmax()] - wl[R.argmax()]))
        rows.append({"test_index": int(i), "R2": r2, "peak_diff_um": dpk, "seconds": time.time() - t})
        sub(f"test #{i}: R2 {r2:.5f} | peak difference {dpk:.4f} um | {time.time() - t:.0f}s")
    passed = all(r["R2"] >= FC["sanity_min_R2"] for r in rows)
    save_json(p, {"passed": passed, "min_R2_required": FC["sanity_min_R2"], "samples": rows})
    if not passed:
        fail("sanity check FAILED: the .fsp does not reproduce the dataset. Check that it is the exact sweep project.")
    say("OK", "sanity check passed: the project reproduces the dataset")


def summarise(data, device, targets, geo, surrogate):
    wl = data.wl
    Yt = data.Y["test"][targets]
    out = {"n_targets": int(len(targets)), "targets_test_index": targets.tolist(), "models": {}}
    per = {}
    for name in FC["models"]:
        recs = [load_json(sim_path(name, int(t))) if os.path.exists(sim_path(name, int(t))) else None for t in targets]
        ok = np.array([r is not None for r in recs])
        if not ok.any():
            continue
        Yf = np.array([r["R"] for r in recs if r is not None])
        A = Yt[ok]
        ps = per_sample(A, Yf, wl)
        Ys = data.y_to_raw(predict(surrogate, data.g_from_um(geo[name][ok]), device))
        gu = geo[name][ok]
        inside = np.all((gu >= BOX_LO - 1e-9) & (gu <= BOX_HI + 1e-9), axis=1)
        out["models"][name] = {"n_done": int(ok.sum()), "design_vs_target": spectral_metrics(A, Yf, wl, ps),
                               "surrogate_vs_fdtd_at_design": spectral_metrics(Yf, Ys, wl), "in_box_frac": float(inside.mean()),
                               "per_target": [{"test_index": int(t), "R2": float(r2), "peak_err_um": float(pe)}
                                              for t, r2, pe in zip(targets[ok], ps["r2"], ps["peak_err_um"])]}
        per[name] = (targets[ok], ps)
    # k-NN lookup: stored FDTD spectrum of the nearest training geometry
    p = os.path.join(DIR_PRED, "classical_knn_lookup.npz")
    if os.path.exists(p):
        nn_idx = np.load(p)["train_index"][targets]
        A, Yf = Yt, data.Y["train"][nn_idx]
        ps = per_sample(A, Yf, wl)
        out["models"]["knn_lookup"] = {"n_done": int(len(targets)), "design_vs_target": spectral_metrics(A, Yf, wl, ps),
                                       "note": "stored dataset spectrum of the nearest training sample, no new simulation",
                                       "per_target": [{"test_index": int(t), "R2": float(r2), "peak_err_um": float(pe)}
                                                      for t, r2, pe in zip(targets, ps["r2"], ps["peak_err_um"])]}
        per["knn_lookup"] = (targets, ps)
    prop = B["proposed_inverse"]
    if prop in per:
        out["wilcoxon_vs_proposed"] = {}
        tp, pp = per[prop]
        for name, (tn, pn) in per.items():
            if name == prop:
                continue
            common_t = np.intersect1d(tp, tn)
            if len(common_t) < 5:
                continue
            a = np.searchsorted(tp, common_t)
            b = np.searchsorted(tn, common_t)
            out["wilcoxon_vs_proposed"][name] = {k: wilcoxon(pp[k][a], pn[k][b]) for k in ("mse", "peak_err_um")}
    save_json(os.path.join(DIR_FDTD, "fdtd_summary.json"), out)
    for name, v in out["models"].items():
        d = v["design_vs_target"]
        sub(f"{name:<18} n {v['n_done']:>3} | R2 {d['R2']:.4f} | median {d['R2_median']:.4f} | >0.9 {d['frac_R2_gt_0.90']:.2f} | "
            f"resonance MAE {d['peak_MAE_um']:.4f} um | Q MAE {d.get('Q_MAE', float('nan')):.1f}")


def main():
    banner("[FDTD] Full-wave verification of inverse designs")
    if SMOKE:
        say("SKIP", "FDTD is not part of the smoke test")
        return
    os.makedirs(DIR_SIMS, exist_ok=True)
    device = get_device()
    data = Data()
    targets = np.sort(pick_targets(data.Y["test"], FC["n_targets"]))
    # targets are sorted by test index so that a resumed run picks up the same list
    geo, surrogate = designs(data, device, targets)
    save_json(os.path.join(DIR_FDTD, "designs.json"), {"targets_test_index": targets.tolist(),
                                                       "designs_um": {k: v.tolist() for k, v in geo.items()},
                                                       "wl_um": data.wl.tolist(),
                                                       "target_R": np.round(data.Y["test"][targets], 7).tolist()})
    jobs = [(int(t), k, name) for k, t in enumerate(targets) for name in FC["models"] if not os.path.exists(sim_path(name, int(t)))]
    total = len(targets) * len(FC["models"])
    say("INFO", f"{len(targets)} targets x {len(FC['models'])} models = {total} simulations, {total - len(jobs)} already done")

    if jobs or not os.path.exists(os.path.join(DIR_FDTD, "sanity.json")):
        from lumerical import FDTDRunner
        runner = FDTDRunner()
        try:
            sanity(runner, data)
            t0 = time.time()
            for i, (t, k, name) in enumerate(jobs, 1):
                g = geo[name][k]
                t1 = time.time()
                wl, R = runner.simulate(g)
                y = data.Y["test"][t]
                r2 = float(1 - ((y - R) ** 2).sum() / ((y - y.mean()) ** 2).sum())
                save_json(sim_path(name, t), {"model": name, "test_index": t, "g_um": [float(v) for v in g],
                                              "in_box": bool(np.all((g >= BOX_LO - 1e-9) & (g <= BOX_HI + 1e-9))),
                                              "R": [round(float(v), 7) for v in R], "R2_vs_target": r2, "seconds": time.time() - t1})
                eta = (time.time() - t0) / i * (len(jobs) - i)
                say("FDTD", f"{i}/{len(jobs)} {name} target #{t}: R2 {r2:.4f} | peak err {abs(data.wl[y.argmax()] - wl[R.argmax()]):.4f} um | "
                            f"{time.time() - t1:.0f}s | ETA {fmt_time(eta)}")
                if i % FC["push_every"] == 0:
                    summarise(data, device, targets, geo, surrogate)
                    git_push(f"benchmark s8: {i}/{len(jobs)} FDTD simulations")
        finally:
            runner.close()
    rule()
    say("EVAL", "FDTD summary")
    summarise(data, device, targets, geo, surrogate)
    say("DONE", "FDTD verification finished")


if __name__ == "__main__":
    main()

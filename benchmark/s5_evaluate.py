# benchmark/s5_evaluate.py
"""Final evaluation on the held-out test split. Run after all training. Never change a model after this.

    python benchmark/s5_evaluate.py

Forward models: spectral accuracy (R2, MSE, per-spectrum R2, resonance wavelength, peak R, FWHM and Q errors),
mean +- s.d. over seeds, 95% bootstrap CI for the primary seed, parameters, FLOPs, latency, training time.

Inverse models: geometry accuracy and the spectrum of the predicted geometry. That spectrum is computed by
three forward "oracles", because a tandem network is trained against one surrogate and would be favoured by it:
    surrogate   tandem surrogate (chosen at the end of s3), primary seed (the one used in tandem training)
    seed_twin   same architecture as the surrogate, another seed (independent training)
    referee     best other forward architecture, primary seed, chosen on VALIDATION loss
The oracle floor (true geometry through each oracle) shows how much error the oracle itself adds.
Also: surrogate-screened MDN / cVAE candidates, robustness to noise on the target spectrum, and paired
Wilcoxon tests of the proposed models against every baseline.

Outputs in benchmark/results/evaluation/.
"""
import copy

from common import *

OUT = DIR_EVAL


def save_npz_if_changed(path, **arrays):
    """Writes only when the content changed, so git does not see a new binary after every rerun."""
    if os.path.exists(path):
        try:
            old = np.load(path)
            if set(old.files) == set(arrays) and all(np.array_equal(old[k], arrays[k]) for k in arrays):
                return
        except Exception:
            pass
    np.savez_compressed(path, **arrays)


# ---------------------------------------------------------------- efficiency
def efficiency(model, in_dim, device):
    import torch
    out = {"n_params": n_params(model)}
    m = copy.deepcopy(model)
    try:
        from torch.utils.flop_counter import FlopCounterMode
        m.train()  # the fused attention fast path of eval mode is not counted, so count in train mode
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            m(torch.randn(1, in_dim, device=device))
        out["flops_per_sample"] = int(fc.get_total_flops())
    except Exception as e:
        out["flops_per_sample"] = None
        say("WARN", f"FLOP count failed: {e}")
    m.eval()
    reps = B["latency_repeats"]

    def timed(mod, x, n, dev):
        with torch.no_grad():
            for _ in range(max(3, n // 10)):
                mod(x)
            ts = []
            for _ in range(n):
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t = time.perf_counter()
                mod(x)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                ts.append(time.perf_counter() - t)
        return float(np.median(ts))

    if device.type == "cuda":
        out["gpu_latency_ms_b1"] = 1000 * timed(m, torch.randn(1, in_dim, device=device), reps, device)
        t = timed(m, torch.randn(1024, in_dim, device=device), max(5, reps // 10), device)
        out["gpu_throughput_per_s_b1024"] = 1024 / t
    mc = copy.deepcopy(m).cpu()
    out["cpu_latency_ms_b1"] = 1000 * timed(mc, torch.randn(1, in_dim), max(5, reps // 4), torch.device("cpu"))
    return out


# ---------------------------------------------------------------- forward
def evaluate_forward(data, device):
    wl, Yt = data.wl, data.Y["test"]
    Gte = data.gn("test")
    res, per, preds = {}, {}, {}
    for name in B["forward_models"]:
        rows = []
        for seed in SEEDS:
            if not os.path.exists(ckpt_path(name, seed)):
                fail(f"missing forward checkpoint {tag_name(name, seed)}: run s3_train_forward.py")
            m = load_forward(name, seed, device)
            Yp = data.y_to_raw(predict(m, Gte, device))
            ps = per_sample(Yt, Yp, wl)
            r = spectral_metrics(Yt, Yp, wl, ps)
            rec = load_json(done_path(name, seed))
            r.update(seed=seed, train_seconds=rec["train_seconds"], best_epoch=rec["best_epoch"], best_val_loss=rec["best_val_loss"])
            rows.append(r)
            if seed == PRIMARY_SEED:
                primary = dict(r, **bootstrap_ci(Yt, Yp, wl, B["bootstrap"]))
                eff = efficiency(m, 5, device)
                per[name], preds[name] = ps, Yp
        res[name] = {"label": FORWARD_LABELS[name], "family": "deep", "per_seed": rows, "aggregate": aggregate(rows),
                     "primary": primary, "efficiency": eff}
        a = res[name]["aggregate"]
        say("EVAL", f"{name:<14} R2 {a['R2']['mean']:.4f} +- {a['R2']['std']:.4f} | peak MAE {a['peak_MAE_um']['mean']:.4f} um | "
                    f"Q MAE {a.get('Q_MAE', {}).get('mean', float('nan')):.1f} | {eff['n_params']:,} params")
    for name in CLASSICAL_FORWARD:
        p = os.path.join(DIR_PRED, f"classical_{name}.npz")
        if not os.path.exists(p):
            fail(f"missing classical prediction {name}: run s2_classical.py")
        Yp = np.load(p)["Y_test"].astype(np.float64)
        info = load_json(os.path.join(DIR_CLASSIC, f"{name}.json"))
        ps = per_sample(Yt, Yp, wl)
        r = dict(spectral_metrics(Yt, Yp, wl, ps), **bootstrap_ci(Yt, Yp, wl, B["bootstrap"]))
        res[name] = {"label": CLASSICAL_FORWARD_LABELS[name], "family": "classical", "primary": r, "best_params": info["best_params"],
                     "efficiency": {"cpu_latency_ms_b1": info["predict_ms_per_sample_cpu"], "fit_seconds": info["fit_seconds"]}}
        per[name], preds[name] = ps, Yp
        say("EVAL", f"{name:<14} R2 {r['R2']:.4f} | peak MAE {r['peak_MAE_um']:.4f} um (classical, val-tuned {info['best_params']})")
    return res, per, preds


# ---------------------------------------------------------------- inverse
def pick_oracles(data, device):
    prop = surrogate_arch()
    oracles = {"surrogate": (prop, PRIMARY_SEED)}
    twin = [s for s in SEEDS if s != PRIMARY_SEED]
    if twin:
        oracles["seed_twin"] = (prop, twin[0])
    others = [m for m in B["forward_models"] if m != prop]
    if others:
        best = min(others, key=lambda m: load_json(done_path(m, PRIMARY_SEED))["best_val_loss"])
        oracles["referee"] = (best, PRIMARY_SEED)
    info = {k: {"model": m, "seed": s, "val_loss": load_json(done_path(m, s))["best_val_loss"]} for k, (m, s) in oracles.items()}
    models = {k: load_forward(m, s, device) for k, (m, s) in oracles.items()}
    return models, info


def through(oracle, gn, data, device):
    return data.y_to_raw(predict(oracle, gn, device))


def screened(model, Ste_n, oracle, device, n):
    """Picks, for every target, the candidate geometry whose surrogate spectrum is closest to the target."""
    import torch
    out = []
    gen = torch.Generator(device=device).manual_seed(0)
    with torch.no_grad():
        for i in range(0, len(Ste_n), 128):
            s = torch.as_tensor(Ste_n[i:i + 128], dtype=torch.float32, device=device)
            c = model.candidates(s, n, generator=gen) if hasattr(model, "latent") else model.candidates(s)
            b, k, p = c.shape
            spec = oracle(c.reshape(b * k, p)).reshape(b, k, -1)
            err = ((spec - s.unsqueeze(1)) ** 2).mean(-1)
            out.append(c[torch.arange(b, device=device), err.argmin(1)].cpu().numpy())
    return np.concatenate(out)


def inverse_record(data, gn, oracles, device, with_ci=False):
    wl, Yt = data.wl, data.Y["test"]
    gu = data.g_to_um(gn)
    r = param_metrics(data.X["test"], gu, data.scaler_geo)
    per = {}
    for k, o in oracles.items():
        Yr = through(o, gn, data, device)
        ps = per_sample(Yt, Yr, wl)
        r[k] = spectral_metrics(Yt, Yr, wl, ps)
        if with_ci:
            r[k].update(bootstrap_ci(Yt, Yr, wl, B["bootstrap"]))
        per[k] = ps
    return r, per, gu


def flat(r):
    """Nested oracle dicts -> flat keys, so that aggregate() can average them."""
    out = {}
    for k, v in r.items():
        if isinstance(v, dict):
            for kk, vv in v.items():
                if isinstance(vv, (int, float)) and not isinstance(vv, bool):
                    out[f"{k}.{kk}"] = vv
        else:
            out[k] = v
    return out


def evaluate_inverse(data, device):
    oracles, oinfo = pick_oracles(data, device)
    say("INFO", "oracles: " + ", ".join(f"{k} = {v['model']} seed {v['seed']}" for k, v in oinfo.items()))
    wl, Yt, Ste = data.wl, data.Y["test"], data.yn("test")
    floor = {}
    for k, o in oracles.items():
        floor[k] = spectral_metrics(Yt, through(o, data.gn("test"), data, device), wl)
        sub(f"oracle floor {k:<10} R2 {floor[k]['R2']:.4f} | peak MAE {floor[k]['peak_MAE_um']:.4f} um")

    res, per, geos = {}, {}, {}
    names = list(B["inverse_models"])
    for name in names:
        rows, rows_scr = [], []
        for seed in SEEDS:
            if not os.path.exists(ckpt_path(name, seed)):
                fail(f"missing inverse checkpoint {tag_name(name, seed)}: run s4_train_inverse.py")
            m = load_inverse(name, seed, device)
            gn = predict(m, Ste, device)
            prim = seed == PRIMARY_SEED
            r, ps, gu = inverse_record(data, gn, oracles, device, with_ci=prim)
            rec = load_json(done_path(name, seed))
            r.update(seed=seed, train_seconds=rec["train_seconds"], best_epoch=rec["best_epoch"])
            rows.append(r)
            if prim:
                primary, eff = r, efficiency(m, N_PTS, device)
                per[name], geos[name] = ps, gu
            if hasattr(m, "candidates"):
                gs = screened(m, Ste, oracles["surrogate"], device, B["screen_candidates"])
                r2, ps2, gu2 = inverse_record(data, gs, oracles, device, with_ci=prim)
                r2["seed"] = seed
                rows_scr.append(r2)
                if prim:
                    primary_scr = r2
                    per[name + "_screened"], geos[name + "_screened"] = ps2, gu2
        res[name] = {"label": INVERSE_LABELS[name], "family": "deep", "arch": INVERSE_SPECS[name][0], "mode": INVERSE_SPECS[name][1],
                     "per_seed": rows, "aggregate": aggregate([flat(x) for x in rows]), "primary": primary, "efficiency": eff}
        if rows_scr:
            res[name + "_screened"] = {"label": INVERSE_LABELS[name] + f", best of {B['screen_candidates']} (surrogate-screened)",
                                       "family": "deep", "per_seed": rows_scr, "aggregate": aggregate([flat(x) for x in rows_scr]),
                                       "primary": primary_scr, "efficiency": eff}
        a = res[name]["aggregate"]
        ref = "referee" if "referee" in oracles else "surrogate"
        say("EVAL", f"{name:<26} param R2 {a['param_R2_avg']['mean']:.3f} | {ref} R2 {a[ref + '.R2']['mean']:.4f} +- "
                    f"{a[ref + '.R2']['std']:.4f} | peak MAE {a[ref + '.peak_MAE_um']['mean']:.4f} um | in box {a['in_box_frac']['mean']:.3f}")

    # classical inverse
    for name in CLASSICAL_INVERSE:
        p = os.path.join(DIR_PRED, f"classical_{name}.npz")
        if not os.path.exists(p):
            fail(f"missing classical prediction {name}: run s2_classical.py")
        z = np.load(p)
        gu = z["G_test_um"].astype(np.float64)
        r, ps, _ = inverse_record(data, data.g_from_um(gu), oracles, device, with_ci=True)
        if name == "knn_lookup":
            # the stored FDTD spectrum of the nearest training sample: an oracle-free check of interpolation difficulty
            r["stored_fdtd_of_neighbour"] = spectral_metrics(Yt, data.Y["train"][z["train_index"]], wl)
        info = load_json(os.path.join(DIR_CLASSIC, f"{name}.json"))
        res[name] = {"label": INVERSE_LABELS[name], "family": "classical", "primary": r,
                     "efficiency": {"cpu_latency_ms_b1": info["predict_ms_per_sample_cpu"]}}
        per[name], geos[name] = ps, gu
        say("EVAL", f"{name:<26} param R2 {r['param_R2_avg']:.3f} (classical)")
    return res, per, geos, oracles, oinfo, floor


def noise_study(data, device, oracles):
    wl, Yt = data.wl, data.Y["test"]
    rng = np.random.RandomState(0)
    base_noise = rng.randn(*Yt.shape)
    out = {}
    for name in B["inverse_models"]:
        m = load_inverse(name, PRIMARY_SEED, device)
        out[name] = []
        for sigma in B["noise_levels"]:
            Yn = Yt + sigma * base_noise
            gn = predict(m, data.y_from_raw(Yn), device)
            row = {"sigma": sigma, "param_R2_avg": param_metrics(data.X["test"], data.g_to_um(gn), data.scaler_geo)["param_R2_avg"]}
            for k, o in oracles.items():
                Yr = through(o, gn, data, device)
                ps = per_sample(Yt, Yr, wl)
                row[f"{k}.R2"] = float(1 - ((Yt - Yr) ** 2).sum() / ((Yt - Yt.mean()) ** 2).sum())
                row[f"{k}.peak_MAE_um"] = float(ps["peak_err_um"].mean())
            out[name].append(row)
    return out


def significance(per, proposed, keys, families):
    out = {}
    for name in per:
        if name == proposed:
            continue
        out[name] = {k: wilcoxon(per[proposed][k], per[name][k]) for k in keys}
        out[name]["family"] = families.get(name, "")
    return out


def main():
    banner("[EVAL] Test-set evaluation")
    device = get_device()
    data = Data()
    say("DATA", f"test split: {len(data.Y['test'])} spectra")

    rule()
    say("STAGE", "forward models")
    fwd, fwd_per, fwd_pred = evaluate_forward(data, device)
    pf = B["proposed_forward"]
    fwd_sig = significance(fwd_per, pf, ["mse", "peak_err_um"], {k: v["family"] for k, v in fwd.items()})
    save_json(os.path.join(OUT, "forward_metrics.json"), {"test_size": int(len(data.Y["test"])), "proposed": pf, "models": fwd,
                                                          "wilcoxon_vs_proposed": fwd_sig})

    rule()
    say("STAGE", "inverse models")
    inv, inv_per, inv_geo, oracles, oinfo, floor = evaluate_inverse(data, device)
    rule()
    say("STAGE", f"noise robustness, sigma = {B['noise_levels']}")
    noise = noise_study(data, device, oracles)
    pi = B["proposed_inverse"]
    sig = {k: significance({n: v[k] for n, v in inv_per.items()}, pi, ["mse", "peak_err_um"], {n: v["family"] for n, v in inv.items()})
           for k in oracles}
    save_json(os.path.join(OUT, "inverse_metrics.json"), {"test_size": int(len(data.Y["test"])), "proposed": pi, "oracles": oinfo,
                                                          "oracle_floor": floor, "models": inv, "noise": noise,
                                                          "wilcoxon_vs_proposed": sig})

    # ---- compact arrays for the report and for figures made later without a GPU
    wl, Yt = data.wl, data.Y["test"]
    order = np.argsort(Yt.argmax(1), kind="stable")
    ex = np.array([order[int(q * (len(order) - 1))] for q in np.linspace(0.05, 0.95, 8)])
    arrays = {"wl": wl.astype(np.float32), "example_index": ex, "Y_true_examples": Yt[ex].astype(np.float32),
              "G_true_um": data.X["test"].astype(np.float32)}
    for n, Yp in fwd_pred.items():
        arrays[f"fwd_{n}"] = Yp[ex].astype(np.float32)
    ref = "referee" if "referee" in oracles else "surrogate"
    for n, gu in inv_geo.items():
        arrays[f"geo_{n}"] = gu.astype(np.float32)
        arrays[f"inv_{n}"] = through(oracles[ref], data.g_from_um(gu[ex]), data, device).astype(np.float32)
    save_npz_if_changed(os.path.join(OUT, "examples.npz"), **arrays)
    ps_arrays = {f"fwd_{n}_{k}": v[k].astype(np.float32) for n, v in fwd_per.items() for k in ("mse", "r2", "peak_err_um")}
    for n, v in inv_per.items():
        for o, d in v.items():
            for k in ("mse", "r2", "peak_err_um"):
                ps_arrays[f"inv_{n}_{o}_{k}"] = d[k].astype(np.float32)
    save_npz_if_changed(os.path.join(OUT, "per_sample.npz"), **ps_arrays)
    say("SAVED", f"-> {os.path.relpath(OUT, ROOT)}")
    say("DONE", "evaluation finished")


if __name__ == "__main__":
    main()

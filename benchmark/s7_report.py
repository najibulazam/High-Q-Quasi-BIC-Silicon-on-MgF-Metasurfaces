# benchmark/s7_report.py
"""Benchmark report: tables (CSV + Markdown), figures (PNG) and report.md. Needs no GPU and no torch,
so it also runs on the laptop after `git pull`:

    python benchmark/s7_report.py

Reads benchmark/results/{data,classical,history,evaluation,data_efficiency,fdtd}; writes benchmark/results/report/.
"""
import csv
import glob

from common import *

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = DIR_REPORT
# categorical palette in fixed order (colour follows the entity, never its rank)
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
FAMILY_COL = {"proposed": PAL[0], "deep": PAL[1], "classical": PAL[2]}
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "lines.linewidth": 2})


def savefig(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), metadata={"Software": None})
    plt.close(fig)
    sub(f"figure {name}.png")


def g(d, *keys, default=np.nan):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def ms(entry, key):
    """mean and s.d. over seeds (deep models) or the single value (classical)."""
    if "aggregate" in entry and key in entry["aggregate"]:
        return entry["aggregate"][key]["mean"], entry["aggregate"][key]["std"]
    v = g(entry["primary"], *key.split("."))
    return v, 0.0


def fmt(m, s, d=4):
    if m is None or not np.isfinite(m):
        return "-"
    return f"{m:.{d}f} +- {s:.{d}f}" if s else f"{m:.{d}f}"


def write_table(name, header, rows):
    with open(os.path.join(OUT, name + ".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    md = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    md += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(md)


def family(name, entry, proposed):
    return "proposed" if name == proposed else entry.get("family", "deep")


def hbar(ax, labels, vals, errs, cols, xlabel, lower_better):
    y = np.arange(len(labels))[::-1]
    ax.barh(y, vals, xerr=errs, color=cols, height=0.7, edgecolor="white", linewidth=1,
            error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 2})
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel(xlabel + ("  (lower is better)" if lower_better else "  (higher is better)"))
    ax.grid(axis="y", visible=False)


def family_legend(ax, y=-0.06):
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=FAMILY_COL[k], label=t) for k, t in
                       (("proposed", "proposed"), ("deep", "deep-learning baseline"), ("classical", "classical ML"))],
              loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, y), bbox_transform=ax.figure.transFigure)


# ---------------------------------------------------------------- forward
def forward_part(md):
    F = load_json(os.path.join(DIR_EVAL, "forward_metrics.json"))
    prop, models = F["proposed"], F["models"]
    order = sorted(models, key=lambda n: -ms(models[n], "R2")[0])
    header = ["Model", "Family", "R2", "Median per-spectrum R2", "Resonance MAE (um)", "Peak R MAE", "FWHM MAE (um)", "Q MAE",
              "Q MAPE (%)", "Params", "FLOPs/sample", "GPU latency b=1 (ms)", "CPU latency b=1 (ms)", "Train time (min)"]
    rows = []
    for n in order:
        e, eff = models[n], models[n].get("efficiency", {})
        tr = ms(e, "train_seconds")[0] / 60 if "aggregate" in e else g(eff, "fit_seconds", default=np.nan) / 60
        rows.append([e["label"], family(n, e, prop), fmt(*ms(e, "R2")), fmt(*ms(e, "R2_median")), fmt(*ms(e, "peak_MAE_um")),
                     fmt(*ms(e, "amp_MAE")), fmt(*ms(e, "FWHM_MAE_um")), fmt(*ms(e, "Q_MAE"), d=2), fmt(*ms(e, "Q_MAPE_pct"), d=2),
                     f"{eff['n_params']:,}" if "n_params" in eff else "-",
                     f"{eff['flops_per_sample']:,}" if eff.get("flops_per_sample") else "-",
                     f"{eff['gpu_latency_ms_b1']:.3f}" if "gpu_latency_ms_b1" in eff else "-",
                     f"{eff['cpu_latency_ms_b1']:.3f}" if "cpu_latency_ms_b1" in eff else "-", f"{tr:.1f}" if np.isfinite(tr) else "-"])
    md.append("## Forward models (geometry -> spectrum), test split\n")
    md.append(f"Test spectra: {F['test_size']}. Deep models: mean +- s.d. over {len(SEEDS)} seeds. "
              "Classical models: one fit, hyper-parameters chosen on validation.\n")
    md.append(write_table("forward_table", header, rows) + "\n")

    sig = F["wilcoxon_vs_proposed"]
    srows = [[models[n]["label"], f"{g(sig[n], 'mse', 'p_value'):.2e}" if g(sig[n], "mse", "p_value") is not None else "-",
              f"{g(sig[n], 'mse', 'median_diff'):+.2e}", f"{g(sig[n], 'peak_err_um', 'p_value'):.2e}"
              if g(sig[n], "peak_err_um", "p_value") is not None else "-", f"{g(sig[n], 'peak_err_um', 'median_diff'):+.4f}"]
             for n in order if n in sig]
    md.append(f"Paired Wilcoxon signed-rank test, {models[prop]['label']} against each model (primary seed, per-spectrum errors). "
              "Negative median difference = the proposed model has the smaller error.\n")
    md.append(write_table("forward_significance", ["Model", "p (MSE)", "median diff MSE", "p (resonance error)",
                                                   "median diff resonance (um)"], srows) + "\n")

    # accuracy bars
    labels = [models[n]["label"] for n in order]
    cols = [FAMILY_COL[family(n, models[n], prop)] for n in order]
    fig, axs = plt.subplots(1, 2, figsize=(10, 0.32 * len(order) + 1.2), sharey=True)
    hbar(axs[0], labels, [ms(models[n], "R2")[0] for n in order], [ms(models[n], "R2")[1] for n in order], cols, "test R2", False)
    lo = min(ms(models[n], "R2")[0] for n in order)
    axs[0].set_xlim(max(0.0, lo - 0.02), 1.0)
    hbar(axs[1], labels, [ms(models[n], "peak_MAE_um")[0] for n in order], [ms(models[n], "peak_MAE_um")[1] for n in order], cols,
         "resonance-wavelength MAE (um)", True)
    family_legend(axs[1])
    fig.suptitle("Forward surrogate benchmark (test split, error bar = s.d. over seeds)", x=0.01, ha="left")
    savefig(fig, "fig_forward_accuracy")

    # accuracy vs latency
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for n in order:
        e = models[n]
        lat = g(e, "efficiency", "cpu_latency_ms_b1")
        if not np.isfinite(lat):
            continue
        ax.scatter(lat, ms(e, "peak_MAE_um")[0], s=60, color=FAMILY_COL[family(n, e, prop)], edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(e["label"], (lat, ms(e, "peak_MAE_um")[0]), xytext=(5, 3), textcoords="offset points", fontsize=7, color=INK)
    ax.set_xscale("log")
    ax.set_xlabel("CPU latency per spectrum, batch 1 (ms, log)")
    ax.set_ylabel("resonance-wavelength MAE (um)")
    ax.set_title("Accuracy against inference cost", loc="left")
    family_legend(ax)
    savefig(fig, "fig_forward_cost")

    # error distribution
    ps = np.load(os.path.join(DIR_EVAL, "per_sample.npz"))
    fig, ax = plt.subplots(figsize=(6, 4))
    show = [prop] + [n for n in order if n != prop][:7]
    for i, n in enumerate(show):
        x = np.sort(ps[f"fwd_{n}_peak_err_um"])
        ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=PAL[i], label=models[n]["label"], lw=2 if n == prop else 1.4)
    ax.set_xscale("symlog", linthresh=1e-3)
    ax.set_xlabel("resonance-wavelength error per test spectrum (um, symlog)")
    ax.set_ylabel("fraction of test spectra")
    ax.set_title("Cumulative error distribution (primary seed)", loc="left")
    ax.legend(fontsize=7, loc="lower right")
    savefig(fig, "fig_forward_error_cdf")

    # example spectra
    ex = np.load(os.path.join(DIR_EVAL, "examples.npz"))
    wl = ex["wl"]
    deep = [n for n in B["forward_models"]]
    best_classic = max([n for n in models if models[n]["family"] == "classical"], key=lambda n: ms(models[n], "R2")[0], default=None)
    show = [prop] + [n for n in deep if n != prop] + ([best_classic] if best_classic else [])
    fig, axs = plt.subplots(2, 4, figsize=(12, 5.2), sharey=True)
    for k, ax in enumerate(axs.ravel()):
        ax.plot(wl, ex["Y_true_examples"][k], color=INK, lw=2.4, label="FDTD (test)")
        for i, n in enumerate(show):
            ax.plot(wl, ex[f"fwd_{n}"][k], color=PAL[i], lw=1.3, ls="--" if i else "-", label=models[n]["label"])
        pk = wl[ex["Y_true_examples"][k].argmax()]
        ax.set_xlim(pk - 0.15, pk + 0.15)
        ax.set_title(f"test #{int(ex['example_index'][k])}, peak {pk:.3f} um", fontsize=8, loc="left")
        if k >= 4:
            ax.set_xlabel("wavelength (um)")
    axs[0, 0].set_ylabel("reflectance")
    axs[1, 0].set_ylabel("reflectance")
    fig.subplots_adjust(hspace=0.5)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), fontsize=7, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Forward predictions near the resonance, 8 test spectra spread over the resonance range", x=0.01, ha="left")
    savefig(fig, "fig_forward_examples")
    return F


# ---------------------------------------------------------------- inverse
def inverse_part(md):
    I = load_json(os.path.join(DIR_EVAL, "inverse_metrics.json"))
    prop, models, oracles = I["proposed"], I["models"], list(I["oracles"])
    ref = "referee" if "referee" in oracles else "surrogate"
    order = sorted(models, key=lambda n: -ms(models[n], f"{ref}.R2")[0])

    md.append("## Inverse models (spectrum -> geometry), test split\n")
    md.append("The spectrum of every predicted geometry is computed by forward oracles: " + "; ".join(
        f"**{k}** = {v['model']} seed {v['seed']}" for k, v in I["oracles"].items()) + ". The tandem networks were trained "
        "through the *surrogate*, so the *referee* (another architecture, chosen on validation loss) is the fair judge. "
        "Oracle floor (true geometry through the oracle): " + "; ".join(
        f"{k} R2 {v['R2']:.4f}, resonance MAE {v['peak_MAE_um']:.4f} um" for k, v in I["oracle_floor"].items()) + ".\n")
    header = ["Model", "Family", f"R2 ({ref})", f"Resonance MAE um ({ref})", f"Q MAE ({ref})", "R2 (surrogate)", "Param R2",
              "In sampling box", "Params", "GPU latency b=1 (ms)"]
    rows = []
    for n in order:
        e, eff = models[n], models[n].get("efficiency", {})
        rows.append([e["label"], family(n, e, prop), fmt(*ms(e, f"{ref}.R2")), fmt(*ms(e, f"{ref}.peak_MAE_um")),
                     fmt(*ms(e, f"{ref}.Q_MAE"), d=2), fmt(*ms(e, "surrogate.R2")), fmt(*ms(e, "param_R2_avg"), d=3),
                     fmt(*ms(e, "in_box_frac"), d=3), f"{eff['n_params']:,}" if "n_params" in eff else "-",
                     f"{eff['gpu_latency_ms_b1']:.3f}" if "gpu_latency_ms_b1" in eff else "-"])
    md.append(write_table("inverse_table", header, rows) + "\n")

    prow = []
    for n in order:
        e = models[n]
        prow.append([e["label"]] + [fmt(*ms(e, f"param_R2_{p}"), d=3) for p in PARAM_NAMES]
                    + [fmt(*ms(e, f"param_MAE_{p}_um"), d=4) for p in PARAM_NAMES])
    md.append("Geometry recovery per parameter (R2 on standardised geometry, MAE in um). A low parameter R2 with a high "
              "spectral R2 means another geometry gives the same spectrum (non-uniqueness), not a failure.\n")
    md.append(write_table("inverse_parameters", ["Model"] + [f"R2 {p}" for p in PARAM_NAMES] + [f"MAE {p} (um)" for p in PARAM_NAMES],
                          prow) + "\n")

    sig = I["wilcoxon_vs_proposed"][ref]
    srows = [[models[n]["label"], f"{g(sig[n], 'mse', 'p_value'):.2e}" if g(sig[n], "mse", "p_value") is not None else "-",
              f"{g(sig[n], 'mse', 'median_diff'):+.2e}",
              f"{g(sig[n], 'peak_err_um', 'p_value'):.2e}" if g(sig[n], "peak_err_um", "p_value") is not None else "-",
              f"{g(sig[n], 'peak_err_um', 'median_diff'):+.4f}"] for n in order if n in sig]
    md.append(f"Paired Wilcoxon test, {models[prop]['label']} against each model, spectra through the {ref}.\n")
    md.append(write_table("inverse_significance", ["Model", "p (MSE)", "median diff MSE", "p (resonance error)",
                                                   "median diff resonance (um)"], srows) + "\n")

    nrows = []
    for n, lst in I["noise"].items():
        nrows.append([models[n]["label"]] + [f"{r[f'{ref}.R2']:.4f}" for r in lst])
    md.append(f"Robustness: R2 ({ref}) when Gaussian noise of s.d. sigma (absolute reflectance) is added to the target spectrum.\n")
    md.append(write_table("inverse_noise", ["Model"] + [f"sigma={s}" for s in B["noise_levels"]], nrows) + "\n")

    # bars
    labels = [models[n]["label"] for n in order]
    cols = [FAMILY_COL[family(n, models[n], prop)] for n in order]
    fig, axs = plt.subplots(1, 3, figsize=(13, 0.32 * len(order) + 1.3), sharey=True)
    hbar(axs[0], labels, [ms(models[n], f"{ref}.R2")[0] for n in order], [ms(models[n], f"{ref}.R2")[1] for n in order], cols,
         f"spectral R2 ({ref})", False)
    axs[0].set_xlim(max(0.0, min(ms(models[n], f"{ref}.R2")[0] for n in order) - 0.02), 1.0)
    hbar(axs[1], labels, [ms(models[n], f"{ref}.peak_MAE_um")[0] for n in order],
         [ms(models[n], f"{ref}.peak_MAE_um")[1] for n in order], cols, "resonance MAE (um)", True)
    hbar(axs[2], labels, [ms(models[n], "param_R2_avg")[0] for n in order], [ms(models[n], "param_R2_avg")[1] for n in order], cols,
         "geometry R2", False)
    family_legend(axs[2])
    fig.suptitle(f"Inverse design benchmark (test split, spectra through the {ref}, error bar = s.d. over seeds)", x=0.01, ha="left")
    savefig(fig, "fig_inverse_accuracy")

    # oracle comparison: one small panel per oracle (avoids many hues on one chart)
    fig, axs = plt.subplots(1, len(oracles), figsize=(4.2 * len(oracles), 0.32 * len(order) + 1.3), sharey=True)
    axs = np.atleast_1d(axs)
    for ax, o in zip(axs, oracles):
        hbar(ax, labels, [ms(models[n], f"{o}.R2")[0] for n in order], [ms(models[n], f"{o}.R2")[1] for n in order], cols,
             f"R2 through {o}", False)
        ax.axvline(I["oracle_floor"][o]["R2"], color=INK2, ls=":", lw=1)
        ax.set_xlim(max(0.0, min(ms(models[n], f"{o}.R2")[0] for n in order) - 0.02), 1.0)
        ax.set_title(f"{o}: {I['oracles'][o]['model']} seed {I['oracles'][o]['seed']} (dotted = floor)", fontsize=8, loc="left")
    family_legend(axs[-1])
    savefig(fig, "fig_inverse_oracles")

    # noise
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    keyset = [prop] + [n for n in I["noise"] if n != prop and not n.endswith(("no_anchor", "no_warmup"))][:7]
    for i, n in enumerate(keyset):
        lst = I["noise"][n]
        ax.plot([r["sigma"] for r in lst], [r[f"{ref}.R2"] for r in lst], color=PAL[i], marker=MARKERS[i], ms=6,
                lw=2.2 if n == prop else 1.4, label=models[n]["label"])
    ax.set_xlabel("noise s.d. added to the target spectrum (absolute reflectance)")
    ax.set_ylabel(f"spectral R2 ({ref})")
    ax.set_title("Robustness of inverse design to measurement noise", loc="left")
    ax.legend(fontsize=7)
    savefig(fig, "fig_inverse_noise")

    # parity of geometry: proposed vs its direct counterpart
    ex = np.load(os.path.join(DIR_EVAL, "examples.npz"))
    gt = ex["G_true_um"]
    comp = [m for m in [prop, "direct_metavit"] if f"geo_{m}" in ex.files]
    fig, axs = plt.subplots(len(comp), 5, figsize=(13, 2.7 * len(comp)), squeeze=False)
    for r_, m in enumerate(comp):
        gp = ex[f"geo_{m}"]
        for j, p in enumerate(PARAM_NAMES):
            ax = axs[r_, j]
            ax.scatter(gt[:, j], gp[:, j], s=4, alpha=0.5, color=PAL[r_], edgecolor="none")
            ax.plot([BOX_LO[j], BOX_HI[j]], [BOX_LO[j], BOX_HI[j]], color=INK2, lw=1, ls="--")
            ax.set_title(f"{models[m]['label']}: {p}", fontsize=8, loc="left")
            ax.set_xlabel("true (um)", fontsize=7)
            if j == 0:
                ax.set_ylabel("predicted (um)", fontsize=7)
    savefig(fig, "fig_inverse_parity")

    # examples through the referee
    wl = ex["wl"]
    show = [prop] + [n for n in ["direct_metavit", "tandem_mlp", "mdn_screened", "knn_lookup"] if f"inv_{n}" in ex.files]
    fig, axs = plt.subplots(2, 4, figsize=(12, 5.2), sharey=True)
    for k, ax in enumerate(axs.ravel()):
        ax.plot(wl, ex["Y_true_examples"][k], color=INK, lw=2.4, label="target (FDTD, test)")
        for i, n in enumerate(show):
            ax.plot(wl, ex[f"inv_{n}"][k], color=PAL[i], lw=1.3, ls="--" if i else "-", label=models[n]["label"])
        pk = wl[ex["Y_true_examples"][k].argmax()]
        ax.set_xlim(pk - 0.15, pk + 0.15)
        ax.set_title(f"test #{int(ex['example_index'][k])}", fontsize=8, loc="left")
    fig.subplots_adjust(hspace=0.5)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), fontsize=7, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(f"Spectra of the designed geometries (through the {ref}) against the target", x=0.01, ha="left")
    savefig(fig, "fig_inverse_examples")
    return I


# ---------------------------------------------------------------- learning curves and training curves
def efficiency_part(md):
    p = os.path.join(DIR_EFF, "learning_curves.json")
    if not os.path.exists(p):
        return
    L = load_json(p)
    md.append("## Data efficiency (forward models)\n")
    header = ["Model"] + [f"{int(round(100 * float(f)))}% R2" for f in L["fractions"]] + [f"{int(round(100 * float(f)))}% resonance MAE (um)"
                                                                                       for f in L["fractions"]]
    rows = []
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for i, (m, d) in enumerate(L["models"].items()):
        fr = sorted(d, key=float)
        n = [d[f]["n_train"] for f in fr]
        r2 = [d[f]["aggregate"]["R2"] for f in fr]
        pk = [d[f]["aggregate"]["peak_MAE_um"] for f in fr]
        rows.append([FORWARD_LABELS[m]] + [fmt(x["mean"], x["std"]) for x in r2] + [fmt(x["mean"], x["std"]) for x in pk])
        for ax, vals in ((axs[0], r2), (axs[1], pk)):
            ax.errorbar(n, [v["mean"] for v in vals], yerr=[v["std"] for v in vals], color=PAL[i], marker=MARKERS[i], ms=6, capsize=2,
                        lw=2.2 if m == B["proposed_forward"] else 1.4, label=FORWARD_LABELS[m])
    for ax, lab in ((axs[0], "test R2"), (axs[1], "resonance MAE (um)")):
        ax.set_xscale("log")
        ax.set_xlabel("training spectra (log)")
        ax.set_ylabel(lab)
    axs[0].legend(fontsize=7)
    fig.suptitle("Learning curves (mean +- s.d. over seeds)", x=0.01, ha="left")
    savefig(fig, "fig_learning_curves")
    md.append(write_table("data_efficiency", header, rows) + "\n")


def fdtd_part(md):
    p = os.path.join(DIR_FDTD, "fdtd_summary.json")
    if not os.path.exists(p):
        return
    Fd = load_json(p)
    prop = B["proposed_inverse"]
    labels = dict(INVERSE_LABELS, **{n + "_screened": INVERSE_LABELS.get(n, n) + ", surrogate-screened" for n in INVERSE_SPECS})
    names = sorted(Fd["models"], key=lambda n: -Fd["models"][n]["design_vs_target"]["R2"])
    md.append("## FDTD verification of inverse designs\n")
    sp = os.path.join(DIR_FDTD, "sanity.json")
    if os.path.exists(sp):
        sn = load_json(sp)
        md.append(f"Sanity check: {len(sn['samples'])} test geometries re-simulated, minimum R2 "
                  f"{min(r['R2'] for r in sn['samples']):.5f} against the stored dataset spectra.\n")
    md.append(f"{Fd['n_targets']} test targets spread evenly over the resonance range; every design simulated in Lumerical "
              "(primary seed). This is the oracle-free result.\n")
    header = ["Model", "Simulated", "R2 (FDTD vs target)", "Median per-target R2", "Targets with R2 > 0.9", "Resonance MAE (um)",
              "Resonance max (um)", "Q MAE", "Surrogate vs FDTD at design, R2", "In sampling box"]
    rows = []
    for n in names:
        v = Fd["models"][n]
        d, sv = v["design_vs_target"], v.get("surrogate_vs_fdtd_at_design", {})
        rows.append([labels.get(n, n), v["n_done"], f"{d['R2']:.4f}", f"{d['R2_median']:.4f}", f"{d['frac_R2_gt_0.90']:.2f}",
                     f"{d['peak_MAE_um']:.4f}", f"{d['peak_max_um']:.4f}", f"{d['Q_MAE']:.2f}" if "Q_MAE" in d else "-",
                     f"{sv['R2']:.4f}" if sv else "-", f"{v['in_box_frac']:.2f}" if "in_box_frac" in v else "-"])
    md.append(write_table("fdtd_table", header, rows) + "\n")
    sig = Fd.get("wilcoxon_vs_proposed", {})
    if sig:
        srows = [[labels.get(n, n), f"{g(v, 'mse', 'p_value'):.2e}" if g(v, "mse", "p_value") is not None else "-",
                  f"{g(v, 'peak_err_um', 'p_value'):.2e}" if g(v, "peak_err_um", "p_value") is not None else "-"] for n, v in sig.items()]
        md.append("Paired Wilcoxon test on the FDTD targets, proposed against each model.\n")
        md.append(write_table("fdtd_significance", ["Model", "p (MSE)", "p (resonance error)"], srows) + "\n")

    # distribution of per-target R2
    fig, ax = plt.subplots(figsize=(6.5, 0.45 * len(names) + 1.2))
    for i, n in enumerate(names):
        r2 = [x["R2"] for x in Fd["models"][n].get("per_target", [])]
        if not r2:
            continue
        col = FAMILY_COL["proposed"] if n == prop else (FAMILY_COL["classical"] if n == "knn_lookup" else FAMILY_COL["deep"])
        y = len(names) - 1 - i
        ax.scatter(np.clip(r2, 0, 1), y + np.random.RandomState(i).uniform(-0.15, 0.15, len(r2)), s=14, color=col, alpha=0.7,
                   edgecolor="none")
        ax.plot([np.median(np.clip(r2, 0, 1))] * 2, [y - 0.3, y + 0.3], color=INK, lw=2)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([labels.get(n, n) for n in names][::-1])
    ax.set_xlabel("per-target R2, FDTD spectrum of the design vs target (clipped at 0; bar = median)")
    ax.set_title("FDTD verification", loc="left")
    ax.set_xlim(-0.03, 1.03)
    family_legend(ax, y=-0.16)
    savefig(fig, "fig_fdtd_r2")

    # overlays for 8 targets
    show = [n for n in [prop, "direct_metavit"] if n in Fd["models"] and n != "knn_lookup"]
    targets = Fd["targets_test_index"]
    pick = [targets[int(q * (len(targets) - 1))] for q in np.linspace(0, 1, 8)]
    dz = load_json(os.path.join(DIR_FDTD, "designs.json"))
    wl = np.array(dz["wl_um"])
    tgt = dict(zip(dz["targets_test_index"], dz["target_R"]))
    fig, axs = plt.subplots(2, 4, figsize=(12, 5.2), sharey=True)
    for k, (ax, t) in enumerate(zip(axs.ravel(), pick)):
        y = np.array(tgt[t])
        ax.plot(wl, y, color=INK, lw=2.4, label="target (test)")
        for i, n in enumerate(show):
            sp_ = os.path.join(DIR_FDTD, "sims", f"{n}__t{t:05d}.json")
            if os.path.exists(sp_):
                ax.plot(wl, load_json(sp_)["R"], color=PAL[i], lw=1.4, ls="--" if i else "-", label=f"FDTD of {labels.get(n, n)}")
        pk = wl[y.argmax()]
        ax.set_xlim(pk - 0.15, pk + 0.15)
        ax.set_title(f"test #{t}", fontsize=8, loc="left")
    fig.subplots_adjust(hspace=0.5)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), fontsize=7, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Full-wave spectra of the designed geometries against the target", x=0.01, ha="left")
    savefig(fig, "fig_fdtd_examples")


def training_curves():
    import pandas as pd
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for i, m in enumerate(B["forward_models"]):
        p = os.path.join(DIR_HIST, f"{tag_name(m, PRIMARY_SEED)}.csv")
        if os.path.exists(p):
            h = pd.read_csv(p)
            axs[0].plot(h["epoch"], h["val_loss"], color=PAL[i], lw=1.2, label=FORWARD_LABELS[m])
    inv_show = [B["proposed_inverse"]] + [n for n in ["direct_metavit", "tandem_mlp", "tandem_cnn", "direct_mlp"] if n in B["inverse_models"]]
    for i, m in enumerate(inv_show):
        p = os.path.join(DIR_HIST, f"{tag_name(m, PRIMARY_SEED)}.csv")
        if os.path.exists(p):
            h = pd.read_csv(p)
            axs[1].plot(h["epoch"], h["val_spec_R2_surrogate"].clip(lower=0), color=PAL[i], lw=1.2, label=INVERSE_LABELS[m])
    axs[0].set_yscale("log")
    axs[0].set_xlabel("epoch")
    axs[0].set_ylabel("validation MSE (normalised spectrum)")
    axs[0].set_title("Forward training", loc="left")
    axs[1].set_xlabel("epoch")
    axs[1].set_ylabel("validation spectral R2 (surrogate)")
    axs[1].set_title("Inverse training", loc="left")
    for ax in axs:
        ax.legend(fontsize=7)
    savefig(fig, "fig_training_curves")


def tuning_part(md):
    sel = load_json(SELECTED_FILE)
    md.append("## Forward-model tuning (validation split, primary seed)\n")
    rows = []
    for m in B["forward_models"]:
        e = sel["models"][m]
        for r in e["grid"]:
            rows.append([FORWARD_LABELS[m], f"{r['cfg']['lr']:.0e}", "on" if r["cfg"]["fourier"] else "off", f"{r['cfg']['dropout']:.2f}",
                         f"{r['best_val_loss']:.5f}", str(r["best_epoch"]), "selected" if r["tag"] == e["tag"] else ""])
    md.append(write_table("forward_tuning", ["Model", "lr", "Fourier", "dropout", "val loss", "best epoch", ""], rows) + "\n")


def main():
    banner("[REPORT] Benchmark tables and figures")
    for p in glob.glob(os.path.join(OUT, "*")):
        os.remove(p)
    md = ["# Benchmark report: Silicon-on-MgF2 quasi-BIC metasurface\n",
          f"Generated {time.strftime('%Y-%m-%d %H:%M')}. All numbers are on the held-out test split; models and "
          "hyper-parameters were fixed before the test split was evaluated.\n"]
    s = load_json(SPLIT_FILE)
    a = load_json(os.path.join(DIR_SPLIT, "data_audit.json"))
    env_p = os.path.join(RES, "environment.json")
    env = load_json(env_p) if os.path.exists(env_p) else {}
    md.append("## Data and protocol\n")
    md.append(f"- Snapshot: first {s['n_snapshot']} sweep rows; label audit removed {s['audit']['n_removed']}; "
              f"split train / val / test = {s['n_train']} / {s['n_val']} / {s['n_test']} (seed {s['split_seed']}).\n"
              f"- Resonance {a['peak_wl_um']['min']:.3f} - {a['peak_wl_um']['max']:.3f} um, peak R median {a['peak_R']['median']:.3f}, "
              f"Q median {a['Q']['median']:.1f} ({a['Q']['min']:.1f} - {a['Q']['max']:.1f}).\n"
              f"- Deep models: seeds {SEEDS}, batch {BATCH}, best checkpoint on validation loss.\n"
              f"- Forward models: {FWD_EPOCHS} epochs, AdamW, {FWD_WARMUP} warm-up epochs then cosine decay. Every model got the same "
              f"tuning grid ({len(forward_grid())} settings: learning rate x Fourier input encoding x dropout), primary seed, "
              f"selected on validation loss; table below.\n"
              f"- Inverse models: {INV_EPOCHS} epochs (+ {INV_WARMUP} warm-up epochs for tandem modes), Adam + SGDR. "
              f"Tandem surrogate: {FORWARD_LABELS.get(surrogate_arch(), surrogate_arch())} ({load_json(SURROGATE_FILE)['rule']}).\n"
              f"- Hardware: {env.get('gpu', 'n/a')}, torch {env.get('torch', 'n/a')}, git {str(env.get('git_commit', 'n/a'))[:8]}.\n")
    tuning_part(md)
    forward_part(md)
    inverse_part(md)
    efficiency_part(md)
    fdtd_part(md)
    training_curves()
    figs = sorted(os.path.basename(p) for p in glob.glob(os.path.join(OUT, "*.png")))
    md.append("## Figures\n")
    md += [f"![{f}]({f})\n" for f in figs]
    with open(os.path.join(OUT, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    say("SAVED", f"report -> {os.path.relpath(os.path.join(OUT, 'report.md'), ROOT)}")
    say("DONE", "report finished")


if __name__ == "__main__":
    main()

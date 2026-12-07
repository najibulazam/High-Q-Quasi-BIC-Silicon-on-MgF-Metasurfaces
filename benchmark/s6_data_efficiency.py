# benchmark/s6_data_efficiency.py
"""Data-efficiency study: forward models trained on nested subsets of the training split.

    python benchmark/s6_data_efficiency.py

Fractions, seeds and models come from config benchmark.data_efficiency. The 100% point is the main run of s3.
Validation and test splits are the same for every fraction. Finished runs are skipped.
Output: benchmark/results/data_efficiency/learning_curves.json
"""
from common import *
from trainer import train_forward


def main():
    banner("[DATA-EFF] Forward models on smaller training sets")
    de = B["data_efficiency"]
    jobs = [(f, m, s) for f in de["fractions"] for s in de["seeds"] for m in de["models"]]
    t0 = time.time()
    for i, (f, m, s) in enumerate(jobs, 1):
        rule()
        say("STAGE", f"data-efficiency run {i}/{len(jobs)}: {m}, {int(round(100 * f))}% of the training split, seed {s}")
        train_forward(m, s, frac=f)

    rule()
    say("EVAL", "test metrics of every fraction")
    device = get_device()
    out = {"fractions": sorted(set(de["fractions"]) | {1.0}), "seeds": de["seeds"], "models": {}}
    for m in de["models"]:
        out["models"][m] = {}
        for f in out["fractions"]:
            data = Data(train_frac=f)
            rows = []
            for s in de["seeds"]:
                if not os.path.exists(ckpt_path(m, s, f)):
                    fail(f"missing checkpoint {tag_name(m, s, f)} (for 100% run s3_train_forward.py)")
                Yp = data.y_to_raw(predict(load_forward(m, s, device, f), data.gn("test"), device))
                r = spectral_metrics(data.Y["test"], Yp, data.wl)
                r.update(seed=s, n_train=int(len(data.Y["train"])))
                rows.append(r)
            out["models"][m][str(f)] = {"n_train": rows[0]["n_train"], "per_seed": rows, "aggregate": aggregate(rows)}
            a = out["models"][m][str(f)]["aggregate"]
            sub(f"{m:<8} {int(round(100 * f)):>3}% (n={rows[0]['n_train']:>5}) R2 {a['R2']['mean']:.4f} +- {a['R2']['std']:.4f} | "
                f"peak MAE {a['peak_MAE_um']['mean']:.4f} um")
    save_json(os.path.join(DIR_EFF, "learning_curves.json"), out)
    say("DONE", f"data-efficiency stage finished ({fmt_time(time.time() - t0)})")


if __name__ == "__main__":
    main()

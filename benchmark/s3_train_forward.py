# benchmark/s3_train_forward.py
"""Trains every forward model (geometry -> spectrum) for every seed. Finished runs are skipped.

    python benchmark/s3_train_forward.py
    python benchmark/s3_train_forward.py --model specvit --seed 42      # one run only (tuned setting)

1. Tuning: every forward model is trained with every setting of benchmark.forward_tuning (primary seed).
   The setting with the lowest validation loss is kept (benchmark/results/tuning/forward_selected.json).
   Every model gets the same grid, so no model is tuned more than another. The test split is never used.
2. The selected primary-seed run becomes the main primary-seed run; the other seeds are trained with that setting.
3. Tandem surrogate: benchmark.tandem_surrogate, or with 'auto' the model with the lowest mean validation loss
   over seeds (benchmark/results/tuning/surrogate.json).
"""
import argparse
import shutil

from common import *
from trainer import train_forward


def tune(models):
    grid = forward_grid()
    sel = load_json(SELECTED_FILE) if os.path.exists(SELECTED_FILE) else {"models": {}}
    n, i = len(models) * len(grid), 0
    for m in models:
        rows = []
        for k, cfg in enumerate(grid):
            i += 1
            rule()
            say("STAGE", f"tuning run {i}/{n}: {m}, setting {k + 1}/{len(grid)} ({cfg_name(cfg)})")
            rec = train_forward(m, PRIMARY_SEED, cfg=cfg, tag=tune_tag(m, k, PRIMARY_SEED))
            rows.append({"k": k, "cfg": cfg, "best_val_loss": rec["best_val_loss"], "best_epoch": rec["best_epoch"],
                         "train_seconds": rec["train_seconds"], "tag": rec["tag"]})
        best = min(rows, key=lambda r: r["best_val_loss"])
        sel["models"][m] = {"cfg": best["cfg"], "tag": best["tag"], "best_val_loss": best["best_val_loss"], "grid": rows}
        sel["grid"] = grid
        sel["recipe"] = {k: v for k, v in forward_recipe(grid[0]).items() if k not in grid[0]}
        save_json(SELECTED_FILE, sel)
        rule()
        say("OK", f"{m}: selected {cfg_name(best['cfg'])} (val loss {best['best_val_loss']:.5f})")
        for r in rows:
            sub(f"{cfg_name(r['cfg'])} -> val loss {r['best_val_loss']:.5f} at epoch {r['best_epoch']}")
        promote(m, best["tag"])


def promote(m, tag):
    """The selected tuning run is the main primary-seed run: copy it instead of training it again."""
    main = tag_name(m, PRIMARY_SEED)
    src_done = os.path.join(DIR_HIST, tag + ".done.json")
    rec = load_json(src_done)
    if os.path.exists(done_path(m, PRIMARY_SEED)) and load_json(done_path(m, PRIMARY_SEED)).get("copied_from") == tag \
            and load_json(done_path(m, PRIMARY_SEED)).get("recipe") == rec["recipe"] and os.path.exists(ckpt_path(m, PRIMARY_SEED)):
        return
    shutil.copyfile(os.path.join(DIR_CKPT, tag + ".pth"), ckpt_path(m, PRIMARY_SEED))
    shutil.copyfile(os.path.join(DIR_HIST, tag + ".csv"), os.path.join(DIR_HIST, main + ".csv"))
    rec.update(tag=main, copied_from=tag)
    save_json(done_path(m, PRIMARY_SEED), rec)
    sub(f"{tag} -> {main}")


def choose_surrogate():
    rows = {}
    for m in B["forward_models"]:
        v = [load_json(done_path(m, s))["best_val_loss"] for s in SEEDS if os.path.exists(done_path(m, s))]
        if len(v) == len(SEEDS):
            rows[m] = float(np.mean(v))
    if B["tandem_surrogate"] == "auto":
        if len(rows) != len(B["forward_models"]):
            fail("cannot choose the tandem surrogate: not every forward model is trained for every seed")
        pick, rule_ = min(rows, key=rows.get), "lowest mean validation loss over seeds"
    else:
        pick, rule_ = B["tandem_surrogate"], "fixed in config benchmark.tandem_surrogate"
    old = load_json(SURROGATE_FILE)["model"] if os.path.exists(SURROGATE_FILE) else None
    if old and old != pick and any(os.path.exists(os.path.join(DIR_HIST, f"{n}_seed{s}.done.json"))
                                   for n in INVERSE_SPECS for s in SEEDS):
        fail(f"the tandem surrogate would change from {old} to {pick}, but inverse models were already trained with {old}. "
             f"Delete benchmark/results/history/*tandem* and the inverse checkpoints first, or set benchmark.tandem_surrogate: {old}")
    save_json(SURROGATE_FILE, {"model": pick, "seed": PRIMARY_SEED, "rule": rule_, "mean_val_loss": rows,
                               "cfg": forward_cfg(pick)})
    say("OK", f"tandem surrogate: {pick} (primary seed {PRIMARY_SEED}, {rule_})")
    for m, v in sorted(rows.items(), key=lambda x: x[1]):
        sub(f"{m:<8} mean val loss {v:.5f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(FORWARD_LABELS))
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    banner("[FORWARD] Forward-model tuning and training")
    t0 = time.time()
    if a.model:
        train_forward(a.model, a.seed if a.seed is not None else PRIMARY_SEED)
        return

    grid = forward_grid()
    say("CONFIG", f"{FWD_EPOCHS} epochs ({FWD_WARMUP} warm-up), AdamW + cosine, batch {BATCH}, "
                  f"{len(grid)} settings per model, seeds {SEEDS}")
    tune(B["forward_models"])

    jobs = [(m, s) for s in SEEDS if s != PRIMARY_SEED for m in B["forward_models"]]
    for i, (m, seed) in enumerate(jobs, 1):
        rule()
        say("STAGE", f"seed run {i}/{len(jobs)}")
        train_forward(m, seed)
    rule()
    choose_surrogate()
    say("DONE", f"forward stage finished ({fmt_time(time.time() - t0)})")


if __name__ == "__main__":
    main()

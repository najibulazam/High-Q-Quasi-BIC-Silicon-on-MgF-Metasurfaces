# benchmark/s4_train_inverse.py
"""Trains every inverse model (spectrum -> geometry) for every seed. Finished runs are skipped.

    python benchmark/s4_train_inverse.py
    python benchmark/s4_train_inverse.py --model tandem_metavit --seed 42      # one run only

All tandem networks are trained through the SAME frozen surrogate (forward model chosen at the end of s3, primary seed),
so the only difference between them is the inverse architecture or the loss.
"""
import argparse

from common import *
from trainer import train_inverse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(INVERSE_SPECS))
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    banner("[INVERSE] Inverse-model training")
    if not os.path.exists(ckpt_path(surrogate_arch(), PRIMARY_SEED)):
        fail("the frozen surrogate is missing: run s3_train_forward.py first")
    say("CONFIG", f"tandem surrogate: {surrogate_arch()} (seed {PRIMARY_SEED})")

    jobs = [(B["proposed_inverse"], PRIMARY_SEED)]
    for seed in SEEDS:
        for m in B["inverse_models"]:
            if (m, seed) not in jobs:
                jobs.append((m, seed))
    if a.model:
        jobs = [(a.model, a.seed if a.seed is not None else PRIMARY_SEED)]

    t0 = time.time()
    for i, (m, seed) in enumerate(jobs, 1):
        rule()
        say("STAGE", f"inverse run {i}/{len(jobs)}")
        train_inverse(m, seed)
    rule()
    say("DONE", f"inverse stage finished: {len(jobs)} runs ({fmt_time(time.time() - t0)})")


if __name__ == "__main__":
    main()

# benchmark/s3_train_forward.py
"""Trains every forward model (geometry -> spectrum) for every seed. Finished runs are skipped.

    python benchmark/s3_train_forward.py
    python benchmark/s3_train_forward.py --model specvit --seed 42      # one run only

The proposed model with the primary seed is trained first: it becomes the frozen surrogate for tandem training.
"""
import argparse

from common import *
from trainer import train_forward


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(FORWARD_LABELS))
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    banner("[FORWARD] Forward-model training")

    jobs = [(B["proposed_forward"], PRIMARY_SEED)]
    for seed in SEEDS:
        for m in B["forward_models"]:
            if (m, seed) not in jobs:
                jobs.append((m, seed))
    if a.model:
        jobs = [(a.model, a.seed if a.seed is not None else PRIMARY_SEED)]

    t0 = time.time()
    for i, (m, seed) in enumerate(jobs, 1):
        rule()
        say("STAGE", f"forward run {i}/{len(jobs)}")
        train_forward(m, seed)
    rule()
    say("DONE", f"forward stage finished: {len(jobs)} runs ({fmt_time(time.time() - t0)})")


if __name__ == "__main__":
    main()

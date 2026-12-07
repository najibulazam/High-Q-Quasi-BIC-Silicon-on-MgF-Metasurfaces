# benchmark/run2_forward.py
"""RUN 2 of 5: forward-model training (MLP, ResMLP, 1D-CNN, SpecViT) for every seed. Needs run1.

    python benchmark/run2_forward.py

Options: --no-smoke (skip the smoke test), --no-push (keep results local).
On an error the run stops; send the logs with:  python benchmark/push_logs.py
"""
from pipeline import Pipeline, usage_and_flags

if __name__ == "__main__":
    no_smoke, no_push = usage_and_flags(__doc__)
    Pipeline("run2", ["s3"], requires=["s1", "s2"], need_lumerical=False, no_smoke=no_smoke, no_push=no_push).run()

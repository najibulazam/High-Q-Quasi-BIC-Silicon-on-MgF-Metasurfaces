# benchmark/s2_classical.py
"""Classical machine-learning baselines (CPU). Hyper-parameters are chosen on the validation split only.

    python benchmark/s2_classical.py

Forward (geometry -> spectrum). The spectrum is compressed with PCA fitted on the training spectra
(components for 99.99% of the variance, at most 200), the regressors predict the PCA scores:
    poly_ridge      polynomial features + ridge regression
    knn             k-nearest neighbours in standardised geometry
    random_forest   random forest
    extra_trees     extremely randomised trees
    gbrt            histogram gradient boosting, one model per PCA score
    gp              Gaussian process, ARD Matern 5/2 kernel (fitted on at most benchmark.gp_max_train samples).
                    All PCA scores share one scale (not normalised one by one) and the length-scale lower bound is
                    tuned on validation: otherwise the marginal likelihood falls into a white-noise solution
                    (length scales ~0.02, validation R2 ~0.06 on this data).

Inverse (spectrum -> geometry):
    knn_lookup      geometry of the nearest training spectrum (a look-up table)
    rf_inverse      random forest on the PCA scores of the spectrum

Test predictions are stored for s5_evaluate.py; this stage reports only validation numbers.
"""
import itertools

from common import *


def val_mse(pred, true):
    return float(np.mean((pred - true) ** 2))


def time_predict(fn, x):
    t = time.perf_counter()
    y = fn(x)
    return y, 1000 * (time.perf_counter() - t) / len(x)


class SharedScale:
    """Centres every output and divides all of them by ONE common scale, so the large PCA scores dominate the fit."""

    def __init__(self, model):
        self.model = model

    def fit(self, X, Z):
        self.mu, self.sd = Z.mean(0), float(Z.std())
        self.model.fit(X, (Z - self.mu) / self.sd)
        self.kernel_ = self.model.kernel_
        return self

    def predict(self, X):
        return self.model.predict(X) * self.sd + self.mu


def forward_candidates(seed):
    from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
    from sklearn.linear_model import Ridge
    from sklearn.multioutput import MultiOutputRegressor
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    def poly(deg, alpha):
        return make_pipeline(PolynomialFeatures(deg), StandardScaler(), Ridge(alpha=alpha))

    def gp(lb):
        k = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=2.0 * np.ones(5), length_scale_bounds=(lb, 1e2), nu=2.5) \
            + WhiteKernel(1e-4, (1e-8, 1.0))
        return SharedScale(GaussianProcessRegressor(kernel=k, normalize_y=False, n_restarts_optimizer=0, random_state=seed))

    return {
        "poly_ridge": [({"degree": d, "alpha": a}, lambda d=d, a=a: poly(d, a)) for d, a in itertools.product([2, 3, 4, 5], [1e-6, 1e-4, 1e-2])],
        "knn": [({"k": k}, lambda k=k: KNeighborsRegressor(n_neighbors=k, weights="distance")) for k in [1, 3, 5, 10, 20]],
        "random_forest": [({"min_samples_leaf": l, "max_features": f},
                           lambda l=l, f=f: RandomForestRegressor(300, min_samples_leaf=l, max_features=f, n_jobs=-1, random_state=seed))
                          for l, f in itertools.product([1, 3], [1.0, 0.6])],
        "extra_trees": [({"min_samples_leaf": l, "max_features": f},
                         lambda l=l, f=f: ExtraTreesRegressor(300, min_samples_leaf=l, max_features=f, n_jobs=-1, random_state=seed))
                        for l, f in itertools.product([1, 3], [1.0, 0.6])],
        "gbrt": [({"learning_rate": lr, "max_iter": 500},
                  lambda lr=lr: MultiOutputRegressor(HistGradientBoostingRegressor(learning_rate=lr, max_iter=500, early_stopping=False,
                                                                                   random_state=seed), n_jobs=-1))
                 for lr in [0.05, 0.1]],
        "gp": [({"kernel": "C*Matern52(ARD)+White", "length_scale_min": lb}, lambda lb=lb: gp(lb)) for lb in [0.1, 0.3]],
    }


def main():
    banner("[CLASSICAL] Classical ML baselines (CPU)")
    from sklearn.decomposition import PCA
    seed = PRIMARY_SEED
    data = Data()
    Gtr, Gva, Gte = data.gn("train"), data.gn("val"), data.gn("test")
    Ytr, Yva, Yte = data.Y["train"], data.Y["val"], data.Y["test"]

    pca = PCA(n_components=min(200, Ytr.shape[0] - 1, Ytr.shape[1]), random_state=seed).fit(Ytr)
    ncomp = int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), 0.9999) + 1)
    ncomp = min(ncomp, pca.n_components_)
    pca = PCA(n_components=ncomp, random_state=seed).fit(Ytr)
    Ztr = pca.transform(Ytr)
    if pca.explained_variance_ratio_.sum() < 0.9999:
        say("WARN", f"200 PCA components keep only {100 * pca.explained_variance_ratio_.sum():.3f}% of the variance")
    ceiling = val_mse(pca.inverse_transform(pca.transform(Yva)), Yva)
    say("INFO", f"PCA: {ncomp} components keep {100 * pca.explained_variance_ratio_.sum():.4f}% variance "
                f"(val reconstruction MSE {ceiling:.2e}, the floor of every PCA-based model)")
    save_json(os.path.join(DIR_CLASSIC, "pca.json"), {"n_components": ncomp, "explained": float(pca.explained_variance_ratio_.sum()),
                                                       "val_reconstruction_MSE": ceiling})

    # ---------------- forward
    for name, grid in forward_candidates(seed).items():
        out_json = os.path.join(DIR_CLASSIC, f"{name}.json")
        out_pred = os.path.join(DIR_PRED, f"classical_{name}.npz")
        if os.path.exists(out_json) and os.path.exists(out_pred):
            say("SKIP", f"{name} already fitted")
            continue
        say("FIT", f"{CLR_BOLD}{name}{CLR_RESET}: {len(grid)} setting(s), selected on validation MSE")
        Xfit, Zfit = Gtr, Ztr
        if name == "gp" and len(Gtr) > B["gp_max_train"]:
            pick = np.sort(np.random.RandomState(seed).choice(len(Gtr), B["gp_max_train"], replace=False))
            Xfit, Zfit = Gtr[pick], Ztr[pick]
            sub(f"GP fitted on {len(pick)} of {len(Gtr)} training samples")
        best = None
        for params, make in grid:
            t0 = time.time()
            m = make().fit(Xfit, Zfit)
            fit_s = time.time() - t0
            v = val_mse(pca.inverse_transform(m.predict(Gva)), Yva)
            sub(f"{params} -> val MSE {v:.3e} ({fit_s:.1f}s)")
            if best is None or v < best[0]:
                best = (v, params, m, fit_s)
        v, params, m, fit_s = best
        Yp, ms = time_predict(lambda x: pca.inverse_transform(m.predict(x)), Gte)
        np.savez_compressed(out_pred, Y_test=Yp.astype(np.float32))
        rec = {"model": name, "kind": "forward", "best_params": params, "val_MSE": v, "fit_seconds": fit_s,
               "predict_ms_per_sample_cpu": ms, "n_train_used": int(len(Xfit)), "pca_components": ncomp}
        if name == "gp":
            rec["kernel"] = str(m.kernel_)
        save_json(out_json, rec)
        say("DONE", f"{name}: best {params}, val MSE {v:.3e}")

    # ---------------- inverse
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.neighbors import NearestNeighbors
    Str, Sva, Ste = data.yn("train"), data.yn("val"), data.yn("test")

    name = "knn_lookup"
    if not os.path.exists(os.path.join(DIR_CLASSIC, f"{name}.json")) or not os.path.exists(os.path.join(DIR_PRED, f"classical_{name}.npz")):
        say("FIT", f"{CLR_BOLD}{name}{CLR_RESET}: nearest training spectrum (Euclidean)")
        nn_ = NearestNeighbors(n_neighbors=1).fit(Str)
        v = val_mse(Gtr[nn_.kneighbors(Sva, return_distance=False)[:, 0]], Gva)
        t = time.perf_counter()
        idx = nn_.kneighbors(Ste, return_distance=False)[:, 0]
        ms = 1000 * (time.perf_counter() - t) / len(Ste)
        np.savez_compressed(os.path.join(DIR_PRED, f"classical_{name}.npz"), G_test_um=data.X["train"][idx], train_index=idx)
        save_json(os.path.join(DIR_CLASSIC, f"{name}.json"), {"model": name, "kind": "inverse", "val_param_MSE_std": v,
                                                               "predict_ms_per_sample_cpu": ms})
        say("DONE", f"{name}: val geometry MSE {v:.4f} (standardised units)")
    else:
        say("SKIP", f"{name} already fitted")

    name = "rf_inverse"
    if not os.path.exists(os.path.join(DIR_CLASSIC, f"{name}.json")) or not os.path.exists(os.path.join(DIR_PRED, f"classical_{name}.npz")):
        say("FIT", f"{CLR_BOLD}{name}{CLR_RESET}: random forest on {ncomp} PCA scores of the spectrum")
        Ptr, Pva, Pte = pca.transform(Ytr), pca.transform(Yva), pca.transform(Yte)
        best = None
        for leaf, feat in itertools.product([1, 3], [1.0, 0.6]):
            t0 = time.time()
            m = RandomForestRegressor(300, min_samples_leaf=leaf, max_features=feat, n_jobs=-1, random_state=seed).fit(Ptr, Gtr)
            v = val_mse(m.predict(Pva), Gva)
            sub(f"leaf {leaf}, max_features {feat} -> val geometry MSE {v:.4f} ({time.time() - t0:.1f}s)")
            if best is None or v < best[0]:
                best = (v, {"min_samples_leaf": leaf, "max_features": feat}, m, time.time() - t0)
        v, params, m, fit_s = best
        gp_, ms = time_predict(m.predict, Pte)
        np.savez_compressed(os.path.join(DIR_PRED, f"classical_{name}.npz"), G_test_um=data.g_to_um(gp_))
        save_json(os.path.join(DIR_CLASSIC, f"{name}.json"), {"model": name, "kind": "inverse", "best_params": params,
                                                               "val_param_MSE_std": v, "fit_seconds": fit_s,
                                                               "predict_ms_per_sample_cpu": ms})
        say("DONE", f"{name}: best {params}, val geometry MSE {v:.4f}")
    else:
        say("SKIP", f"{name} already fitted")
    say("DONE", "classical stage finished")


if __name__ == "__main__":
    main()

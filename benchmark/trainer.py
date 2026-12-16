# benchmark/trainer.py
"""One training loop for every deep model, so that all models get the same optimiser, schedule and budget.

Forward models : AdamW, linear warm-up then one cosine decay to lr/1000, MSE on normalised spectra.
                 Learning rate, Fourier input encoding and dropout come from the tuning grid (benchmark.forward_tuning);
                 a finished run is reused only when its recipe is identical.
Inverse models : Adam (lr from config.metavit), SGDR (T0, T_mult 2), loss depends on the mode:
    direct      MSE on standardised geometry only
    tandem      warm-up on geometry, then ||S(g_hat) - s||^2 + w * ||g_hat - g||^2 through the frozen surrogate S
    no_anchor   tandem without the geometry term after warm-up
    no_warmup   tandem from the first epoch
    mdn         negative log-likelihood of the Gaussian mixture
    cvae        reconstruction + beta * KL

The checkpoint with the lowest validation loss is kept (for tandem modes only after warm-up).
The test split is never touched here. Data stays on the GPU; batches are index slices.
"""
import csv

from common import *


def _sgdr(opt, T0):
    import torch
    return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=T0, T_mult=2, eta_min=1e-6)


def _warmup_cosine(opt, epochs, warmup, floor=1e-3):
    import math
    import torch

    def f(e):
        if e < warmup:
            return (e + 1) / warmup
        t = (e - warmup) / max(1, epochs - warmup)
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def _batches(n, bs, gen, device, shuffle=True):
    import torch
    idx = torch.randperm(n, generator=gen).to(device) if shuffle else torch.arange(n, device=device)
    for i in range(0, n, bs):
        yield idx[i:i + bs]


def _check(loss, name, epoch):
    if not np.isfinite(loss):
        fail(f"{name}: loss became {loss} at epoch {epoch}. Training diverged.")


def train_forward(name, seed, frac=1.0, cfg=None, tag=None):
    """Trains forward model `name` with setting `cfg` (default: the tuned setting); returns the done-record.
    Skips the run if it already finished with the same recipe. `tag` names tuning runs."""
    import torch
    cfg = cfg if cfg is not None else forward_cfg(name)
    recipe = forward_recipe(cfg)
    tag = tag or tag_name(name, seed, frac)
    done = os.path.join(DIR_HIST, tag + ".done.json")
    ckpt = os.path.join(DIR_CKPT, tag + ".pth")
    if os.path.exists(done) and os.path.exists(ckpt):
        old = load_json(done)
        if old.get("recipe") == recipe:
            say("SKIP", f"{tag} already trained ({cfg_name(cfg)})")
            return old
        say("RESUME", f"{tag} was trained with another recipe, training again")

    set_seed(seed)
    device = get_device()
    data = Data(train_frac=frac)
    Gtr, Ytr = data.tensors("train", device)
    Gva, Yva = data.tensors("val", device)
    model = build_forward(name, device, cfg)
    npar = n_params(model)
    epochs = FWD_EPOCHS
    say("TRAIN", f"{CLR_BOLD}{tag}{CLR_RESET} | {cfg_name(cfg)} | {epochs} epochs | {npar:,} params | "
                 f"train {len(Gtr)} | val {len(Gva)} | {device}")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=B["weight_decay"])
    sch = _warmup_cosine(opt, epochs, FWD_WARMUP)
    gen = torch.Generator().manual_seed(seed)
    mse = torch.nn.MSELoss()
    best, best_epoch, t0 = float("inf"), -1, time.time()
    hist = os.path.join(DIR_HIST, tag + ".csv")
    with open(hist, "w", newline="") as hf:
        w = csv.writer(hf)
        w.writerow(["epoch", "train_loss", "val_loss", "val_R2", "val_peak_MAE_pts", "lr"])
        for epoch in range(epochs):
            model.train()
            tl = 0.0
            for b in _batches(len(Gtr), BATCH, gen, device):
                opt.zero_grad(set_to_none=True)
                loss = mse(model(Gtr[b]), Ytr[b])
                loss.backward()
                opt.step()
                tl += loss.item() * len(b)
            tl /= len(Gtr)
            _check(tl, tag, epoch + 1)
            sch.step()

            model.eval()
            with torch.no_grad():
                pv = torch.cat([model(Gva[b]) for b in _batches(len(Gva), 1024, None, device, shuffle=False)])
                vl = mse(pv, Yva).item()
                ss_res = ((pv - Yva) ** 2).sum().item()
                ss_tot = ((Yva - Yva.mean()) ** 2).sum().item()
                pk = (pv.argmax(1) - Yva.argmax(1)).abs().float().mean().item()
            r2 = 1 - ss_res / ss_tot
            w.writerow([epoch + 1, f"{tl:.6e}", f"{vl:.6e}", f"{r2:.6f}", f"{pk:.4f}", f"{opt.param_groups[0]['lr']:.3e}"])
            if vl < best:
                best, best_epoch = vl, epoch + 1
                torch.save(model.state_dict(), ckpt)
            if (epoch + 1) % 100 == 0 or epoch == 0 or epoch + 1 == epochs:
                hf.flush()
                sub(f"epoch {epoch + 1:>5}/{epochs} | train {tl:.5f} | val {vl:.5f} | val R2 {r2:.4f} | peak {pk:.2f} pts | "
                    f"best {best:.5f} @ {best_epoch} | {fmt_time(time.time() - t0)}")

    rec = {"model": name, "kind": "forward", "tag": tag, "seed": seed, "train_frac": frac, "n_train": int(len(Gtr)),
           "recipe": recipe, "best_val_loss": best, "best_epoch": best_epoch, "epochs": epochs, "n_params": npar,
           "train_seconds": time.time() - t0, "device": str(device)}
    save_json(done, rec)
    say("DONE", f"{tag}: best val {best:.6f} at epoch {best_epoch} ({fmt_time(time.time() - t0)})")
    return rec


def train_inverse(name, seed):
    import torch
    arch, mode = INVERSE_SPECS[name]
    tag = tag_name(name, seed)
    done = done_path(name, seed)
    if os.path.exists(done) and os.path.exists(ckpt_path(name, seed)):
        say("SKIP", f"{tag} already trained")
        return load_json(done)

    tandem_like = mode in ("tandem", "no_anchor", "no_warmup")
    warmup = INV_WARMUP if mode in ("tandem", "no_anchor") else 0
    rec_w = MC["recon_weight"] if tandem_like else 0.0
    par_w = 0.0 if mode == "no_anchor" else (MC["param_weight"] if tandem_like else 1.0)
    epochs = INV_EPOCHS + warmup   # the SGDR schedule after warm-up is always complete

    set_seed(seed)
    device = get_device()
    data = Data()
    Gtr, Ytr = data.tensors("train", device)
    Gva, Yva = data.tensors("val", device)
    surrogate = frozen_surrogate(device)
    model = build_inverse_arch(arch, device)
    npar = n_params(model)
    say("TRAIN", f"{CLR_BOLD}{tag}{CLR_RESET} | arch {arch} | mode {mode} | {epochs} epochs | warm-up {warmup} | "
                 f"rec {rec_w} | par {par_w} | {npar:,} params | {device}")

    opt = torch.optim.Adam(model.parameters(), lr=INV_LR, weight_decay=B["weight_decay"])
    sch = _sgdr(opt, INV_T0)
    gen = torch.Generator().manual_seed(seed)
    mse = torch.nn.MSELoss()

    def objective(s, g, in_warm):
        """Returns (loss to minimise, g_hat or None)."""
        if mode == "mdn":
            return model.loss(s, g), None
        if mode == "cvae":
            return model.loss(s, g), None
        gh = model(s)
        par = mse(gh, g)
        if mode == "direct" or in_warm:
            return par, gh
        return rec_w * mse(surrogate(gh), s) + par_w * par, gh

    best, best_epoch, t0 = float("inf"), -1, time.time()
    hist = os.path.join(DIR_HIST, tag + ".csv")
    with open(hist, "w", newline="") as hf:
        w = csv.writer(hf)
        w.writerow(["epoch", "phase", "train_loss", "val_loss", "val_param_R2", "val_spec_R2_surrogate", "val_peak_MAE_pts", "lr"])
        for epoch in range(epochs):
            in_warm = epoch < warmup
            model.train()
            tl = 0.0
            for b in _batches(len(Gtr), BATCH, gen, device):
                opt.zero_grad(set_to_none=True)
                loss, _ = objective(Ytr[b], Gtr[b], in_warm)
                loss.backward()
                opt.step()
                tl += loss.item() * len(b)
            tl /= len(Gtr)
            _check(tl, tag, epoch + 1)
            if not in_warm:
                sch.step(epoch - warmup + 1)

            model.eval()
            with torch.no_grad():
                vl, gps = 0.0, []
                for b in _batches(len(Gva), 1024, None, device, shuffle=False):
                    l, _ = objective(Yva[b], Gva[b], in_warm)
                    vl += l.item() * len(b)
                    gps.append(model(Yva[b]))
                vl /= len(Gva)
                gp = torch.cat(gps)
                rs = surrogate(gp)
                par_r2 = float(np.mean(1 - ((gp - Gva) ** 2).sum(0).cpu().numpy() / ((Gva - Gva.mean(0)) ** 2).sum(0).cpu().numpy()))
                spec_r2 = 1 - ((rs - Yva) ** 2).sum().item() / ((Yva - Yva.mean()) ** 2).sum().item()
                pk = (rs.argmax(1) - Yva.argmax(1)).abs().float().mean().item()
            w.writerow([epoch + 1, "warmup" if in_warm else "main", f"{tl:.6e}", f"{vl:.6e}", f"{par_r2:.6f}", f"{spec_r2:.6f}",
                        f"{pk:.4f}", f"{opt.param_groups[0]['lr']:.3e}"])
            if not in_warm and vl < best:
                best, best_epoch = vl, epoch + 1
                torch.save(model.state_dict(), ckpt_path(name, seed))
            if (epoch + 1) % 25 == 0 or epoch == 0 or epoch + 1 == epochs:
                hf.flush()
                sub(f"epoch {epoch + 1:>4}/{epochs} {'warm' if in_warm else 'main'} | val {vl:.5f} | param R2 {par_r2:.3f} | "
                    f"spec R2 {spec_r2:.4f} | peak {pk:.2f} pts | {fmt_time(time.time() - t0)}")

    if best_epoch < 0:
        fail(f"{tag}: no checkpoint was saved (warm-up longer than training?)")
    rec = {"model": name, "kind": "inverse", "arch": arch, "mode": mode, "seed": seed, "best_val_loss": best,
           "best_epoch": best_epoch, "epochs": epochs, "warmup": warmup, "rec_w": rec_w, "par_w": par_w, "n_params": npar,
           "train_seconds": time.time() - t0, "device": str(device)}
    save_json(done, rec)
    say("DONE", f"{tag}: best val {best:.6f} at epoch {best_epoch} ({fmt_time(time.time() - t0)})")
    return rec

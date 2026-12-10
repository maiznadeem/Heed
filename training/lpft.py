"""LP-FT on CLIP ViT-B/16: linear probe first, then a light fine-tune of the top of the backbone.

Runs after ddtrain.py in the same Kaggle session and reuses what it left in its RAM store (df.csv, splits.npz and the
decoded frames x224.npy): nothing is decoded again and the folds are ddtrain's, read from splits.npz, not recomputed.

Per fold: (1) the frozen backbone's features of the fold's training rows fit a logistic regression with ddtrain's
own fit_probe (same standardisation, same --l2); (2) that probe becomes the head, the last --blocks transformer blocks,
the final norm and the head are unfrozen, and the network trains for --epochs with AdamW (cosine schedule, short
warm-up, fp16) on ddtrain's own GPU augmentation for real frames (gpu_augment: small affine, colour jitter, a random
erase; no flip). The last weights are scored: the held-out drivers choose nothing (no early stopping, no tuning).
Folds run in parallel, one process per GPU.

    python ddtrain.py --data=heed --probe clip+clipl --l2 0.01 --alert 0.8 --save-features --final-without "..."
    python lpft.py --l2 0.01 --final       # then this; --final trains on splits final_tr (ddtrain's --final-without)
    python lpft.py --smoke                 # a quick end-to-end check
    python lpft.py --l2 0.01 --final --with-clipl   # K4b: fine-tuned CLIP-B ++ ddtrain's frozen CLIP-L, one probe

--with-clipl (K4b): after each fold's fine-tune, the fine-tuned CLIP-B features of the fold's rows are put beside the
frozen CLIP-L block of ddtrain's feat_clip_clipl.npy (same session) and a fresh ddtrain.fit_probe is fitted on the
training rows, as ddtrain fits its clip+clipl probe. Writes oof_lpft_clipl.csv, runs_lpft_clipl.json and, with
--final, heed_lpft_clipl.onnx (both towers inside, like ddtrain's clip+clipl export); the plain LP-FT files are not
touched.
"""
import argparse
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time

_pre = argparse.ArgumentParser(add_help=False)          # ddtrain reads its data set at import: set it first
_pre.add_argument("--data", default=os.environ.get("DD_DATA", "heed"))
os.environ["DD_DATA"] = _pre.parse_known_args()[0].data

import numpy as np                                      # noqa: E402
import torch                                            # noqa: E402
import torch.nn as nn                                   # noqa: E402
import torch.nn.functional as F                         # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ddtrain as dd                                    # noqa: E402

BACKBONE = "vit_base_patch16_clip_224.openai"           # ddtrain's PROBE["clip"]
SIZE = 224


class Lpft(nn.Module):
    """CLIP image tower + linear head. Input: float RGB 0..255, 224 x 224 (ddtrain's app contract). Output: logits.
    Features are ddtrain's probe features (class token + mean of the patch tokens) scaled to unit length, exactly the
    CLIP-B block ddtrain's "clip+clipl" probe uses; the head standardises them with the training rows' mean and std
    (buffers) and applies one linear layer, so the probe fitted by ddtrain.fit_probe is its exact starting point."""
    def __init__(self, name, pretrained=True):
        super().__init__()
        self.feats = dd.Features(name, SIZE, pretrained=pretrained)       # holds the backbone's own mean and std
        d = 2 * self.feats.net.num_features
        self.register_buffer("mu", torch.zeros(1, d))
        self.register_buffer("sd", torch.ones(1, d))
        self.head = nn.Linear(d, dd.NC)

    def embed(self, xn):                                                  # xn: already normalised
        net = self.feats.net
        t = net.forward_features(xn)
        return F.normalize(torch.cat([t[:, 0], t[:, net.num_prefix_tokens:].mean(1)], 1), dim=1)

    def forward_norm(self, xn):
        return self.head((self.embed(xn) - self.mu) / self.sd)

    def forward(self, x):
        return self.forward_norm((x - self.feats.mean) / self.feats.std)

    def set_head(self, h):
        self.mu.copy_(h["mu"]); self.sd.copy_(h["sd"])
        self.head.weight.data.copy_(h["w"].t()); self.head.bias.data.copy_(h["b"])

    def unfreeze(self, blocks):
        """Returns (backbone params, head params) that train; everything else is frozen."""
        net = self.requires_grad_(False).feats.net
        body = [m for m in list(net.blocks)[-blocks:] + [net.norm]] if blocks else [net.norm]
        for m in body + [self.head]:
            m.requires_grad_(True)
        return [p for m in body for p in m.parameters()], list(self.head.parameters())


def autocast(dev):
    return torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda")


class Batches:
    """uint8 frames read from the memmapped store by a background thread (pinned, so the copy to the GPU overlaps)."""
    def __init__(self, disk, y, batches, depth=6):
        self.q, self.disk, self.y = queue.Queue(depth), disk, y
        self.t = threading.Thread(target=self.fill, args=(batches,), daemon=True)
        self.t.start()

    def fill(self, batches):
        for idx in batches:
            idx = np.sort(idx)                                            # sequential reads; order in a batch is free
            x = torch.from_numpy(np.ascontiguousarray(self.disk[idx]))
            self.q.put((x.pin_memory() if torch.cuda.is_available() else x, torch.from_numpy(self.y[idx])))
        self.q.put(None)

    def __iter__(self):
        while (b := self.q.get()) is not None:
            yield b


@torch.no_grad()
def predict(model, disk, idx, dev, bs=512, embed=False):
    """Logits (or unit features) of the rows `idx`, in that order. No test-time augmentation (ddtrain uses none)."""
    model.eval()
    out, ys = [], np.zeros(len(disk), np.int64)
    order = np.argsort(idx, kind="stable")
    for x, _ in Batches(disk, ys, [idx[order[s:s + bs]] for s in range(0, len(idx), bs)]):
        xn = (x.to(dev, non_blocking=True).float() - model.feats.mean) / model.feats.std
        with autocast(dev):
            out.append((model.embed(xn) if embed else model.forward_norm(xn)).float().cpu())
    res = torch.cat(out) if out else torch.zeros(0, dd.NC)
    back = torch.empty_like(res)
    back[torch.from_numpy(order)] = res                                    # sorted for reading, returned in idx order
    return back


def extract(model, disk, idx, devs):
    """Frozen unit features of `idx`, split over the devices (threads; one model copy per device)."""
    import copy
    from concurrent.futures import ThreadPoolExecutor
    nets = [model.to(devs[0]).eval()] + [copy.deepcopy(model).to(d).eval() for d in devs[1:]]
    cuts = np.linspace(0, len(idx), len(devs) + 1).astype(int)
    with ThreadPoolExecutor(len(devs)) as pool:
        parts = list(pool.map(lambda k: predict(nets[k], disk, idx[cuts[k]:cuts[k + 1]], devs[k], embed=True),
                              range(len(devs))))
    del nets[1:]
    return torch.cat(parts)


def saved_features(path, model, disk, n, dev):
    """ddtrain --save-features writes feat_<key>.npy: for "clip+clipl", each backbone's [class token, mean patch]
    scaled to unit length, side by side in key order, so columns [0, 1536) are the CLIP-B block of THIS model's
    embed(). Used only when its shape fits and 256 rows recomputed here agree; otherwise None (then extract)."""
    if not os.path.exists(path):
        return None, "no saved feature file"
    f = np.load(path, mmap_mode="r")
    d = 2 * model.feats.net.num_features
    if f.ndim != 2 or f.shape[0] != n or f.shape[1] < d:
        return None, f"saved features have shape {f.shape}, need ({n}, >= {d})"
    rows = np.random.default_rng(0).choice(n, min(256, n), replace=False)
    mine = predict(model.to(dev), disk, rows, dev, embed=True)
    theirs = torch.from_numpy(np.asarray(f[np.sort(rows)][np.argsort(np.argsort(rows))], np.float32)[:, :d])
    cos = float(F.cosine_similarity(mine, theirs, dim=1).min())
    gap = float((mine - theirs).abs().max())
    if cos < 0.999 or gap > 5e-3:
        return None, f"saved CLIP-B block disagrees with this backbone (min cosine {cos:.5f}, max abs diff {gap:.4f})"
    t = time.time()
    out = torch.from_numpy(np.asarray(f[:, :d], np.float32))
    return out, f"saved CLIP-B block used: 256 recomputed rows agree (min cosine {cos:.5f}, max abs diff {gap:.4f}); " \
                f"read in {time.time() - t:.1f}s"


def probe_head(f, y, l2, dev):
    """ddtrain.fit_probe on the training rows (standardised features, L2 on the standardised weights), rewritten
    for a head that standardises inside: same logits, better-scaled parameters for AdamW."""
    f, y = f.to(dev), y.to(dev)
    mu, sd = f.mean(0, keepdim=True), f.std(0, keepdim=True) + 1e-6       # exactly fit_probe's
    w, b = dd.fit_probe(f, y, l2)                                         # weights on the raw features
    return dict(mu=mu.cpu(), sd=sd.cpu(), w=(w * sd.t()).cpu(), b=(b + (mu @ w).squeeze(0)).cpu())


def schedule(opt, total, warm):
    return torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))


def trainer(model, cfg, total_steps):
    body, head = model.unfreeze(cfg["blocks"])
    groups = []
    for ps, lr in ((body, cfg["lr"]), (head, cfg["head_lr"])):
        groups += [dict(params=[p for p in ps if p.ndim >= 2], lr=lr, weight_decay=cfg["wd"]),
                   dict(params=[p for p in ps if p.ndim < 2], lr=lr, weight_decay=0.0)]   # no decay on norms, biases
    opt = torch.optim.AdamW([g for g in groups if g["params"]])
    return opt, schedule(opt, total_steps, max(1, round(cfg["warmup"] * total_steps)))


def epoch_rows(tr, dense, keep, rng):
    """The rows of one epoch, shuffled. keep < 1: a fresh share of the unscored (dense) rows each epoch."""
    if keep < 1:
        d = tr[dense[tr]]
        tr = np.concatenate([tr[~dense[tr]], rng.choice(d, int(round(keep * len(d))), replace=False)])
    return rng.permutation(tr)


def fit(job, cfg, disk, y, dense, tr, va, head, dev, tag, clock=None):
    """Train one job from its probe head; returns validation logits (and the weights of the final job)."""
    seed = cfg["seed"] + (int(job[2:]) if job.startswith("cv") else 99)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    model = Lpft(cfg["arch"], pretrained=not cfg["random_init"])
    model.set_head(head)
    model = model.to(dev)
    bs, keep = cfg["bs"], cfg["dense_keep"]
    n_ep = len(tr) if keep >= 1 else int((~dense[tr]).sum() + round(keep * dense[tr].sum()))
    steps = max(1, n_ep // bs)
    total = cfg["epochs"] * steps
    opt, sched = trainer(model, cfg, total)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    mean, std = model.feats.mean, model.feats.std
    crit = nn.CrossEntropyLoss(label_smoothing=cfg["smooth"])
    params = [p for g in opt.param_groups for p in g["params"]]
    log, step, seen, since, tick, run = [], 0, 0, 0, time.time(), torch.zeros((), device=dev)
    for ep in range(cfg["epochs"]):
        model.train()
        rows = epoch_rows(tr, dense, keep, rng)
        te, run_ep = time.time(), torch.zeros((), device=dev)
        for x, yb in Batches(disk, y, [rows[i * bs:(i + 1) * bs] for i in range(steps)]):
            x, yb = x.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
            with torch.no_grad():
                xn = dd.gpu_augment(x, SIZE, mean, std)                     # ddtrain's augmentation, CLIP's mean/std
            with autocast(dev):
                loss = crit(model.forward_norm(xn).float(), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            run += loss.detach(); run_ep += loss.detach()
            step += 1; seen += len(yb); since += 1
            if step % cfg["every"] == 0 or step == total:
                ips = seen / (time.time() - tick)                           # .item() below: one GPU wait per print
                print(f"{tag} {job} ep {ep + 1} step {step}/{total} loss {run.item() / since:.4f} {ips:.0f} img/s, "
                      f"job eta {(total - step) * bs / ips / 60:.1f} min", flush=True)
                if clock is not None and step == cfg["every"]:            # the worker's first job: project its queue
                    clock(ips)
                run.zero_(); since = 0
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        sec = time.time() - te
        log.append(dict(epoch=ep + 1, train_loss=round(run_ep.item() / steps, 4), seconds=round(sec, 1),
                        images_per_second=round(steps * bs / sec)))
        print(tag, job, log[-1], flush=True)
    logits = predict(model, disk, va, dev) if len(va) else torch.zeros(0, dd.NC)
    res = dict(logits=logits, log=log, n_train_per_epoch=int(steps * bs), steps=int(total), t_start=t0)
    if job == "final":
        res["state"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    if cfg.get("with_clipl"):
        del opt, sched, scaler, params
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        res.update(clipl_probe(model, cfg, disk, y, tr, va, dev, f"{tag} {job}"))
    res["t_end"] = time.time()
    print(f"{tag} {job} done in {(time.time() - t0) / 60:.1f} min", flush=True)
    return res


def clipl_probe(model, cfg, disk, y, tr, va, dev, tag):
    """K4b: fine-tuned CLIP-B features (embed(): cls + mean patch, unit length, the block ddtrain normalises in
    clip+clipl) of the training and held-out rows, beside the frozen CLIP-L block read from ddtrain's saved
    features, then ddtrain.fit_probe on the training rows (its standardisation, its L2). Returns held-out logits and
    the raw-feature weights (w [D, NC], b [NC]) that ddtrain.ProbeDeploy takes."""
    t = time.time()
    idx = np.concatenate([tr, va])
    fb = predict(model, disk, idx, dev, embed=True)                       # fp16 autocast, returned as float32
    lo = cfg["clipl_from"]
    assert fb.shape[1] == lo, f"fine-tuned CLIP-B features {tuple(fb.shape)}, the saved block has {lo} columns"
    model.cpu()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    t_b = time.time() - t
    f = np.load(cfg["feat_file"], mmap_mode="r")
    order = np.argsort(idx, kind="stable")
    x = torch.empty(len(idx), f.shape[1], device=dev)                     # built on the GPU: little host RAM
    x[:, :lo] = fb.to(dev)
    del fb
    for s in range(0, len(idx), 8192):                                    # sorted reads, in pieces
        o = order[s:s + 8192]
        x[torch.from_numpy(o).to(dev), lo:] = torch.from_numpy(np.asarray(f[idx[o], lo:], np.float32)).to(dev)
    yt = torch.from_numpy(y[idx]).to(dev)
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False                         # as ddtrain's probe (default precision)
    w, b = dd.fit_probe(x[:len(tr)], yt[:len(tr)], cfg["l2"])
    logits = (x[len(tr):] @ w + b).cpu() if len(va) else torch.zeros(0, dd.NC)
    torch.backends.cuda.matmul.allow_tf32 = tf32
    del x
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    print(f"{tag} K4b probe on [fine-tuned CLIP-B ++ frozen CLIP-L] {tuple(w.shape)}: CLIP-B features of {len(idx)} "
          f"rows {t_b:.0f}s, all {time.time() - t:.0f}s", flush=True)
    return dict(clipl_logits=logits, clipl_w=w.cpu(), clipl_b=b.cpu(), clipl_seconds=round(time.time() - t, 1))


def worker(a):
    """One process per GPU (or one on the CPU): its jobs one after another."""
    work = a.work
    cfg = json.load(open(f"{work}/cfg.json"))
    dev = torch.device(f"cuda:{a.gpu}" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    disk = np.load(cfg["x"], mmap_mode="r")
    y = np.load(f"{work}/y.npy")
    dense = np.load(f"{work}/dense.npy")
    rows = np.load(f"{work}/rows.npz")
    heads = torch.load(f"{work}/heads.pt", weights_only=True)
    jobs, t0 = a.jobs.split(","), time.time()
    tag = f"gpu{a.gpu}" if dev.type == "cuda" else "cpu"

    def clock(ips):
        n = sum(cfg["epochs"] * cfg["rows_per_epoch"][j] for j in jobs) + sum(len(rows[f"{j}_va"]) / 3 for j in jobs)
        if cfg.get("with_clipl"):                                         # the K4b feature pass, ~3x training speed
            n += sum(len(rows[f"{j}_tr"]) + len(rows[f"{j}_va"]) for j in jobs) / 3
        print(f"{tag} PROJECTED: this GPU's jobs {jobs} take about {n / ips / 60:.1f} min at {ips:.0f} img/s "
              f"(budget for the whole cross-validation {cfg['budget_min']} min)", flush=True)
    for n, job in enumerate(jobs):
        res = fit(job, cfg, disk, y, dense, rows[f"{job}_tr"], rows[f"{job}_va"], heads[job], dev, tag,
                  clock if n == 0 else None)
        torch.save(res, f"{work}/out_{job}.pt")
    print(f"{tag} all jobs done in {(time.time() - t0) / 60:.1f} min", flush=True)


def export_k4b(a, df, disk, res, final_tr, temperature, accuracy, store):
    """One ONNX like ddtrain's clip+clipl export: ProbeDeploy(Concat([CLIP-B, CLIP-L])), frames 0..255 -> logits.
    The CLIP-B tower carries the fine-tuned weights, the CLIP-L tower the pretrained ones (loaded only now)."""
    import timm
    dd.need_onnx()
    timm.layers.set_fused_attn(False)                                     # plain attention exports cleanly
    tb = dd.Features(a.arch, SIZE, pretrained=False)
    tb.load_state_dict({k[len("feats."):]: v for k, v in res["state"].items() if k.startswith("feats.")})
    tl = dd.Features(dd.PROBE["clipl"]["timm"], SIZE, pretrained=not a.random_init)
    dep = dd.ProbeDeploy(dd.Concat([tb, tl]), res["clipl_w"], res["clipl_b"]).eval()
    f = np.load(a.features or f"{a.out}/feat_clip_clipl.npy", mmap_mode="r")
    lo = 2 * tb.net.num_features
    idx = np.sort(np.random.default_rng(1).choice(len(df), 8, replace=False))
    with torch.no_grad():                                                 # the export's CLIP-L tower = the saved block
        x = torch.from_numpy(np.ascontiguousarray(disk[idx])).float()
        cos = float(F.cosine_similarity(F.normalize(tl(x), dim=1), torch.from_numpy(np.asarray(f[idx, lo:], np.float32)),
                                        dim=1).min())
    print(f"K4b export: CLIP-L tower vs saved CLIP-L block on 8 rows, min cosine {cos:.5f}", flush=True)
    assert cos > 0.995, "the export's CLIP-L tower does not match the CLIP-L features the probe was fitted on"
    onnx = dd.export_module(dep, SIZE, "heed_lpft_clipl", dd.check_rows(df))
    timm.layers.set_fused_attn(True)
    without = None
    if os.path.exists(f"{store}/cfg.json"):                               # ddtrain's run settings (--final-without)
        without = json.load(open(f"{store}/cfg.json")).get("final_without")
    json.dump(dict(model=f"{a.arch} (LP-FT: last {a.blocks} blocks + final norm fine-tuned) + {dd.PROBE['clipl']['timm']} "
                         "(frozen) + linear probe", file="heed_lpft_clipl.onnx", input_name="frames", output_name="logits",
                   input="float32 NCHW RGB 0..255, frame squashed to size x size (bilinear)", size=SIZE,
                   classes=dd.CLASSES, labels=dd.LABELS, temperature=temperature, trained_without=without,
                   probe_l2=a.l2, **({"alert_threshold": a.alert} if a.alert else {}),
                   held_out_driver_accuracy=accuracy), open(f"{a.out}/heed_lpft_clipl.json", "w"), indent=1)
    print(f"ONNX {a.out}/heed_lpft_clipl.onnx sha256 {onnx['sha256']} ({onnx})", flush=True)
    return dict(trained_on=f"splits final_tr ({len(final_tr)} rows), same recipe, no check possible", epochs=res["log"],
                clipl_tower_vs_saved_min_cosine=round(cos, 5), onnx=onnx)


def find_store(given):
    if given:
        return given
    cands = [c for c in (os.environ.get("DD_SHM"), "/dev/shm/dd", "/tmp/dd") if c and os.path.exists(c + "/df.csv")]
    assert cands, "no ddtrain store (df.csv) in /dev/shm/dd or /tmp/dd: run ddtrain.py first, in this session"
    return max(cands, key=lambda c: os.path.getmtime(c + "/df.csv"))      # the one ddtrain prepared last


def bench(model, cfg, disk, y, dev, n_steps):
    """Training and scoring speed on one GPU, measured on random frames with the real step (weights thrown away)."""
    import copy
    m = copy.deepcopy(model).to(dev)
    opt, _ = trainer(m, cfg, 10)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    rng, bs = np.random.default_rng(1), cfg["bs"]
    batches = [rng.choice(len(disk), bs, replace=False) for _ in range(n_steps + 2)]
    t = None
    m.train()
    for i, (x, yb) in enumerate(Batches(disk, y, batches)):
        if i == 2:                                                        # the first steps warm up
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t = time.time()
        x, yb = x.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
        with torch.no_grad():
            xn = dd.gpu_augment(x, SIZE, m.feats.mean, m.feats.std)
        with autocast(dev):
            loss = F.cross_entropy(m.forward_norm(xn).float(), yb)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt); scaler.update()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    train_ips = n_steps * bs / (time.time() - t)
    idx = rng.choice(len(disk), min(len(disk), 4 * 512), replace=False)
    t = time.time()
    predict(m, disk, idx, dev)
    eval_ips = len(idx) / (time.time() - t)
    del m, opt
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return train_ips, eval_ips


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.environ["DD_DATA"], help="read before ddtrain is imported (default heed)")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-5, help="learning rate of the unfrozen blocks and final norm")
    ap.add_argument("--head-lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=float, default=0.05, help="share of the steps spent warming up")
    ap.add_argument("--smooth", type=float, default=0.1, help="label smoothing (ddtrain's fine-tunes use 0.1)")
    ap.add_argument("--blocks", type=int, default=2, help="last transformer blocks to unfreeze")
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--l2", type=float, default=0.01, help="probe L2, ddtrain's --l2 convention (fit_probe)")
    ap.add_argument("--alert", type=float, default=0, help="alert threshold copied into heed_lpft.json (0 = none)")
    ap.add_argument("--final", action="store_true", help="also train on splits final_tr and export heed_lpft.onnx")
    ap.add_argument("--budget-min", type=float, default=75, help="cross-validation budget; over it, dense rows are subsampled")
    ap.add_argument("--features", default=None, help="ddtrain --save-features file (default OUT/feat_clip_clipl.npy)")
    ap.add_argument("--smoke", action="store_true", help="2 folds x 300 rows, 1 short epoch")
    ap.add_argument("--with-clipl", action="store_true", help="K4b: probe on fine-tuned CLIP-B ++ ddtrain's frozen "
                    "CLIP-L features (needs feat_clip_clipl.npy from ddtrain --save-features in this session)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--every", type=int, default=200, help="print progress every this many steps")
    ap.add_argument("--store", default=None, help="ddtrain's store dir (default: the newest of /dev/shm/dd, /tmp/dd)")
    ap.add_argument("--out", default=dd.OUT)
    ap.add_argument("--arch", default=BACKBONE, help=argparse.SUPPRESS)               # tests only
    ap.add_argument("--random-init", action="store_true", help=argparse.SUPPRESS)     # tests only (no download)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--gpu", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--jobs", help=argparse.SUPPRESS)
    ap.add_argument("--work", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.worker:
        return worker(a)
    import pandas as pd
    t0 = time.time()
    store = find_store(a.store)
    dd.SHM, dd.OUT = store, a.out
    work = f"{store}/lpft"
    os.makedirs(work, exist_ok=True)
    for f in os.listdir(work):
        os.remove(f"{work}/{f}")
    mark = dd.crop_mark(224)
    assert mark != "started", "the stored frames are half person-cropped (that ddtrain run died)"
    df = pd.read_csv(f"{store}/df.csv", dtype={"subject": str, "img": str})
    x_path = f"{store}/x{SIZE}.npy"
    disk = np.load(x_path, mmap_mode="r")
    assert disk.shape == (len(df), 3, SIZE, SIZE) and disk.dtype == np.uint8, f"{x_path}: {disk.shape} {disk.dtype}"
    y = df["y"].values.astype(np.int64)
    assert y.min() >= 0 and y.max() < dd.NC, "labels outside ddtrain.CLASSES: was ddtrain run with the same --data?"
    dense = (df["kind"] == "dense").values if "kind" in df else np.zeros(len(df), bool)   # unscored rows
    splits = np.load(f"{store}/splits.npz")
    n_folds = len([k for k in splits.files if k.startswith("cv") and k.endswith("_tr")])
    folds = list(range(2 if a.smoke else n_folds))
    jobs = [f"cv{k}" for k in folds] + (["final"] if a.final else [])
    rng = np.random.default_rng(a.seed)
    cut = lambda r: np.sort(rng.choice(r, min(len(r), 300), replace=False)) if a.smoke else r   # noqa: E731
    rows, held = {}, {}
    for j in jobs:
        tr = cut(splits[f"{j}_tr"])
        va = cut(splits[f"cv{j[2:]}_va"]) if j.startswith("cv") else np.arange(0)
        leak = set(df["subject"].iloc[tr]) & set(df["subject"].iloc[va])
        assert not leak, f"{j}: subjects on both sides: {sorted(leak)}"
        rows[f"{j}_tr"], rows[f"{j}_va"] = tr, va
        if j.startswith("cv"):
            held[j] = sorted(df["subject"].iloc[splits[f"{j}_va"]].unique())
    cuda = torch.cuda.is_available()
    devs = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())] if cuda else [torch.device("cpu")]
    dev = devs[0]
    print(f"store {store} ({len(df)} frames, {int(dense.sum())} unscored), folds {folds}, jobs {jobs}, devices "
          f"{[str(d) for d in devs]}, person-cropped: {mark == 'done'}", flush=True)

    # ---- 1. linear probe init: frozen features, one logistic regression per job on its TRAINING rows only
    t = time.time()
    model = Lpft(a.arch, pretrained=not a.random_init).eval()
    need = np.unique(np.concatenate([rows[f"{j}_{s}"] for j in jobs for s in ("tr", "va")]))
    feat_file = a.features or f"{a.out}/feat_clip_clipl.npy"
    feat, how = saved_features(feat_file, model, disk, len(df), dev)
    clipl_from = None
    if a.with_clipl:                                                      # columns [0, d) matched CLIP-B: the rest is CLIP-L
        assert feat is not None, f"--with-clipl needs ddtrain's saved clip+clipl features: {how}"
        clipl_from = 2 * model.feats.net.num_features
        shape = np.load(feat_file, mmap_mode="r").shape
        if a.arch == BACKBONE:
            assert clipl_from == 1536 and shape == (len(df), 1536 + 2048), f"{feat_file}: {shape}, want ({len(df)}, 3584)"
        assert shape[1] > clipl_from, f"{feat_file}: {shape} has no CLIP-L block after column {clipl_from}"
        how += f"; CLIP-L block = columns [{clipl_from}, {shape[1]}) of {shape}"
    if feat is None:
        print("features:", how, "-> extracting with the frozen backbone", flush=True)
        feat = torch.zeros(len(df), 2 * model.feats.net.num_features)
        feat[torch.from_numpy(need)] = extract(model, disk, need, devs)
        how += "; extracted with the frozen backbone"
    print(f"features: {how} ({time.time() - t:.1f}s)", flush=True)
    feat_s, t = time.time() - t, time.time()
    yt = torch.from_numpy(y)
    heads, lp, lp_oof = {}, {}, np.zeros((len(df), dd.NC), np.float32)
    for j in jobs:
        tr, va = rows[f"{j}_tr"], rows[f"{j}_va"]
        heads[j] = probe_head(feat[tr], yt[tr], a.l2, dev)
        if len(va):                                                       # reported, never used to choose anything
            lp_oof[va] = (((feat[va] - heads[j]["mu"]) / heads[j]["sd"]) @ heads[j]["w"] + heads[j]["b"]).numpy()
            m = dd.report(lp_oof[va], y[va])
            lp[j] = dict(accuracy=m["accuracy"], macro_f1=m["macro_f1"])
            print(f"probe init {j}: held-out accuracy {m['accuracy']} macro-F1 {m['macro_f1']}", flush=True)
    probe_s = time.time() - t
    del feat
    torch.save(heads, f"{work}/heads.pt")

    # ---- 2. speed check, then the plan: over budget, a share of the unscored (dense) training rows per epoch
    bs = min(a.bs, 32) if a.smoke else a.bs
    cfg = dict(arch=a.arch, random_init=a.random_init, epochs=1 if a.smoke else a.epochs, lr=a.lr, head_lr=a.head_lr,
               wd=a.wd, warmup=a.warmup, smooth=a.smooth, blocks=a.blocks, bs=bs, l2=a.l2, seed=a.seed,
               every=min(a.every, 5) if a.smoke else a.every, budget_min=a.budget_min, x=x_path, dense_keep=1.0,
               with_clipl=a.with_clipl, feat_file=feat_file, clipl_from=clipl_from)
    nw = len(devs)
    queues = [q for q in dd.plan(jobs, nw) if q]
    train_ips, eval_ips = bench(model, cfg, disk, y, dev, 3 if a.smoke else 30)
    del model
    if cuda:
        torch.cuda.empty_cache()
    print(f"speed on one device: train {train_ips:.0f} img/s, score {eval_ips:.0f} img/s", flush=True)

    def cv_minutes(keep):
        """Projected wall minutes of the cross-validation from the start of this script (slowest device queue)."""
        q_s = []
        for q in queues:
            s = 0.0
            for j in (j for j in q if j.startswith("cv")):
                tr = rows[f"{j}_tr"]
                n = (~dense[tr]).sum() + keep * dense[tr].sum()
                s += cfg["epochs"] * n / train_ips + len(rows[f"{j}_va"]) / eval_ips + 30   # 30 s: model build
                if a.with_clipl:                                          # K4b: feature pass + probe
                    s += (len(tr) + len(rows[f"{j}_va"])) / eval_ips + 60
            q_s.append(s)
        return (time.time() - t0 + max(q_s)) / 60
    target = 0.9 * a.budget_min                                           # two processes share the CPU: a margin
    projected = cv_minutes(1.0)
    keep = 1.0
    if projected > target:
        lo, hi = 0.0, 1.0
        for _ in range(30):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if cv_minutes(mid) <= target else (lo, mid)
        keep = max(0.05, round(lo, 3))
        print(f"PROJECTED cross-validation {projected:.1f} min > {target:.1f} min (90% of the {a.budget_min} min budget): "
              f"each epoch uses {keep:.1%} of the unscored (dense) training rows, every scored row", flush=True)
    print(f"PROJECTED cross-validation: {cv_minutes(keep):.1f} min from the start (queues {queues})", flush=True)
    cfg["dense_keep"] = keep
    cfg["rows_per_epoch"] = {j: int((~dense[rows[f"{j}_tr"]]).sum() + round(keep * dense[rows[f"{j}_tr"]].sum())) for j in jobs}
    np.save(f"{work}/y.npy", y)
    np.save(f"{work}/dense.npy", dense)
    np.savez(f"{work}/rows.npz", **rows)
    json.dump(cfg, open(f"{work}/cfg.json", "w"))

    # ---- 3. fine-tune: one process per device, folds in parallel
    t = time.time()
    me = os.path.abspath(__file__)
    procs = [subprocess.Popen([sys.executable, me, "--worker", "--gpu", str(g), "--jobs", ",".join(q), "--work", work],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for g, q in enumerate(queues)]
    dd.wait(procs)
    ft_s = time.time() - t

    # ---- 4. score: ddtrain's oof format and report
    sfx = "_clipl" if a.with_clipl else ""                                # K4b never overwrites the plain LP-FT files
    oof, sc, fold_rows, cv_end = np.zeros((len(df), dd.NC), np.float32), np.zeros(len(df), bool), [], 0.0
    ft_oof = np.zeros((len(df), dd.NC), np.float32)
    res = {j: torch.load(f"{work}/out_{j}.pt", weights_only=True) for j in jobs}
    for j in (j for j in jobs if j.startswith("cv")):
        va = rows[f"{j}_va"]
        ft_oof[va] = res[j]["logits"].numpy()
        oof[va], sc[va] = res[j]["clipl_logits"].numpy() if a.with_clipl else ft_oof[va], True
        m = dd.report(oof[va], y[va])
        cv_end = max(cv_end, res[j]["t_end"])
        fold_rows.append(dict(fold=int(j[2:]), held_out_drivers=held[j], n_val=int(len(va)), accuracy=m["accuracy"],
                              macro_f1=m["macro_f1"], log_loss=m["log_loss"], probe_init=lp.get(j),
                              train_rows_per_epoch=res[j]["n_train_per_epoch"], steps=res[j]["steps"],
                              seconds=round(res[j]["t_end"] - res[j]["t_start"], 1), epochs=res[j]["log"]))
        if a.with_clipl:
            mf = dd.report(ft_oof[va], y[va])
            fold_rows[-1].update(finetuned_head=dict(accuracy=mf["accuracy"], macro_f1=mf["macro_f1"]),
                                 k4b_probe_seconds=res[j]["clipl_seconds"])
        print(f"LPFT{sfx} {j}: held-out accuracy {m['accuracy']} macro-F1 {m['macro_f1']} (probe init {lp.get(j)}"
              + (f", fine-tuned head {fold_rows[-1]['finetuned_head']})" if a.with_clipl else ")"), flush=True)
    o = df[["subject", "classname", "img"]].copy()
    o["scored"] = sc
    for i, c in enumerate(dd.CLASSES):
        o["logit_" + c] = oof[:, i]
    o.to_csv(f"{a.out}/oof_lpft{sfx}.csv", index=False)
    pooled = dd.report(oof[sc], y[sc])
    R = dict(kind="LP-FT: CLIP ViT-B/16, linear probe init (ddtrain.fit_probe), then last blocks + final norm + head"
             + ("; K4b: then a fresh ddtrain.fit_probe on [fine-tuned CLIP-B ++ frozen CLIP-L] features of the fold's "
                "training rows (each block unit length, as ddtrain's clip+clipl)" if a.with_clipl else ""),
             backbone=a.arch, smoke=a.smoke, folds=fold_rows, held_out_drivers_pooled=pooled,
             probe_init_pooled={k: v for k, v in dd.report(lp_oof[sc], y[sc]).items() if k in ("accuracy", "macro_f1", "log_loss")},
             temperature=round(dd.temperature(oof[sc], y[sc]), 4),
             hyper=dict(epochs=cfg["epochs"], lr_blocks_and_norm=a.lr, lr_head=a.head_lr, weight_decay=a.wd,
                        decay_on="weights only (not norms or biases)", warmup_share=a.warmup,
                        schedule="linear warm-up, then cosine to 0, per step", blocks_unfrozen=a.blocks,
                        batch=bs, amp="fp16" if cuda else "off (CPU)", grad_clip=1.0, label_smoothing=a.smooth,
                        probe_l2=a.l2, augmentation="ddtrain.gpu_augment (affine +-8 deg, scale 0.85-1.15, shift +-8%, "
                        "brightness/contrast/saturation +-35%, 5% grey, random erase 25%); no flip, no mixup",
                        trains_on="every row of the fold's training drivers, hand-labelled and in-between (as ddtrain's "
                                  "probe); scored on the held-out drivers' hand-labelled rows",
                        seed=a.seed, last_weights_scored="yes: no early stopping, nothing chosen on held-out data"),
             dense_rows=dict(share_per_epoch=keep, subsampled=keep < 1,
                             note="over the time budget a fresh share of the unscored rows is drawn each epoch"
                             if keep < 1 else "all rows used"),
             features=how, person_cropped=mark == "done", store=store,
             time=dict(features_seconds=round(feat_s, 1), probes_seconds=round(probe_s, 1),
                       bench_train_img_per_s=round(train_ips), bench_score_img_per_s=round(eval_ips),
                       projected_cv_minutes=round(cv_minutes(keep), 1), fine_tune_wall_seconds=round(ft_s, 1),
                       cross_validation_wall_seconds=round(cv_end - t0, 1), queues=queues),
             gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], torch=torch.__version__)
    if a.with_clipl:
        R["finetuned_head_pooled"] = {k: v for k, v in dd.report(ft_oof[sc], y[sc]).items()
                                      if k in ("accuracy", "macro_f1", "log_loss")}
    R["per_driver_accuracy"] = {s: round(float((oof.argmax(1)[g.index] == g["y"].values).mean()), 4)
                                for s, g in df[sc].groupby("subject")}
    dd.real_video_extras(R, df, oof, y, sc)
    hd = R["held_out_drivers_pooled"]
    print(f"LPFT{sfx} pooled: held-out accuracy {hd['accuracy']} macro-F1 {hd['macro_f1']} log loss {hd['log_loss']} "
          f"(probe init {R['probe_init_pooled']}, fine-tuned head {R.get('finetuned_head_pooled')})", flush=True)
    for src, v in R.get("by_source", {}).items():
        print("LPFT SOURCE", src, v, flush=True)
    if "attentive_vs_distracted" in R:
        print("LPFT ATTENTIVE/DISTRACTED:", R["attentive_vs_distracted"], flush=True)

    # ---- 5. the shipped model: final_tr, same recipe, exported like ddtrain's probe (frames 0..255 -> logits)
    if a.final and a.with_clipl:
        R["final"] = export_k4b(a, df, disk, res["final"], rows["final_tr"], R["temperature"], hd["accuracy"], store)
    elif a.final:
        import timm
        dd.need_onnx()
        timm.layers.set_fused_attn(False)                                 # plain attention exports cleanly
        clean = Lpft(a.arch, pretrained=False)
        clean.load_state_dict(res["final"]["state"])
        R["final"] = dict(trained_on=f"splits final_tr ({len(rows['final_tr'])} rows), same recipe, no check possible",
                          epochs=res["final"]["log"], onnx=dd.export_module(clean.eval(), SIZE, "heed_lpft", dd.check_rows(df)))
        timm.layers.set_fused_attn(True)
        json.dump(dict(model=f"{a.arch} LP-FT (last {a.blocks} blocks + final norm + head trained)", file="heed_lpft.onnx",
                       input_name="frames", output_name="logits",
                       input="float32 NCHW RGB 0..255, frame squashed to size x size (bilinear)", size=SIZE,
                       classes=dd.CLASSES, labels=dd.LABELS, temperature=R["temperature"],
                       **({"alert_threshold": a.alert} if a.alert else {}),
                       held_out_driver_accuracy=hd["accuracy"]), open(f"{a.out}/heed_lpft.json", "w"), indent=1)
        print(f"ONNX {a.out}/heed_lpft.onnx sha256 {R['final']['onnx']['sha256']} ({R['final']['onnx']})", flush=True)
    R["total_wall_seconds"] = round(time.time() - t0, 1)
    json.dump(R, open(f"{a.out}/runs_lpft{sfx}.json", "w"), indent=1)
    for f in os.listdir(work):                                            # the RAM store keeps only ddtrain's files
        os.remove(f"{work}/{f}")
    os.rmdir(work)
    print("DONE in", round((time.time() - t0) / 60, 2), "min", flush=True)


if __name__ == "__main__":
    main()

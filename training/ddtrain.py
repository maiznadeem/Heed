"""Distracted driver: an honest retrain that wastes no time. One file: prepare, train, score, export.

Honest: folds are split by driver, so every score is on drivers the model never saw. The epoch count is
fixed and the last weights are used, so the held-out drivers never choose anything.

Fast: every JPEG is decoded once (all CPU threads, straight to half size) into one uint8 tensor that lives on the GPU. There is no
data loader: batches are indexed out of that tensor and augmented on the GPU. Folds run in parallel, one
process per GPU. Training starts at low resolution and ends at full resolution. Nothing waits on the CPU.

    python ddtrain.py --models b0            # the full run for one model
    python ddtrain.py --models b0 --smoke    # a tiny end-to-end check
"""
import argparse
import copy
import glob
import hashlib
import io
import json
import math
import os
import random
import shutil
import subprocess
import sys
import threading
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CLASSES = ["c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8", "c9"]
LABELS = ["Safe driving", "Texting, right hand", "On the phone, right hand", "Texting, left hand",
          "On the phone, left hand", "Operating the radio", "Drinking", "Reaching behind",
          "Hair and makeup", "Talking to passenger"]
_DATA_ARG = next((s.partition("=")[2] or n for s, n in zip(sys.argv, sys.argv[1:] + [""]) if s.split("=")[0] == "--data"), None)
DATA = next((d for d in ("vlogs", "heed") if os.environ.get("DD_DATA") == d or _DATA_ARG == d), "statefarm")   # needed at import
REAL = DATA != "statefarm"      # frames of real front-view video rather than the competition photos
if DATA == "vlogs":   # frames of real front-view video (Creative Commons vlogs): the behaviours that footage supports
    CLASSES = ["safe", "talking", "eat_drink", "groom", "phone"]
    LABELS = ["Safe driving", "Talking, hands off the wheel", "Eating or drinking", "Hair and makeup", "Phone in hand"]
    VLOG_MAP = dict(c0="safe", cam="talking", c6="eat_drink", c8="groom", c1="phone", c2="phone", c3="phone", c4="phone")
if DATA == "heed":    # every clean front-view source together: vlogs + Ala Mahlak (CC BY 4.0) + Driver Activity (CC BY-SA 4.0)
    CLASSES = ["attentive", "phone", "eat_drink", "groom", "away", "yawn", "no_driver"]
    LABELS = ["Attentive", "On the phone", "Eating or drinking", "Hair and makeup", "Looking away", "Yawning",
              "No driver in view"]
    VLOG_MAP = dict(c0="attentive", cam="attentive", c1="phone", c2="phone", c3="phone", c4="phone", c6="eat_drink",
                    c8="groom", c9="away", c7="away", c10="away", c11="yawn", none="no_driver")
    ALA_MAP = {"Safe Driving": "attentive", "Using Phone": "phone", "Looking Away": "away", "Yawning": "yawn"}
    FORM_MAP = {"forward": "attentive", "rotated": "away", "on_phonecall": "phone", "mobile_usage": "phone"}
    # Driver Activity Dataset actions (camera o02 faces the driver). a04 checking mirrors and a10 nodding are left out.
    SIM_MAP = dict(a01="attentive", a02="attentive", a03="attentive", a05="eat_drink", a06="groom", a07="away",
                   a08="phone", a09="phone", a11="away")
NC = len(CLASSES)
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
ARCH = {
    # GPU-efficient small backbones (plain convolutions, no depthwise): raced against B0 with --race
    "r18": dict(timm="resnet18.a1_in1k", size=224, bs=128, lr=2e-3, drop=0.2, drop_path=0.05),
    "r34": dict(timm="resnet34.a1_in1k", size=224, bs=128, lr=2e-3, drop=0.2, drop_path=0.05),
    "reg": dict(timm="regnety_016.tv2_in1k", size=224, bs=128, lr=2e-3, drop=0.2, drop_path=0.05),
    "cnxn": dict(timm="convnext_nano.in12k_ft_in1k", size=224, bs=128, lr=6e-4, drop=0.0, drop_path=0.1),
    "b0": dict(timm="efficientnet_b0", size=224, bs=128, lr=2e-3, drop=0.2, drop_path=0.1),    # small, for live video
    "b3": dict(timm="efficientnet_b3", size=256, bs=64, lr=1.2e-3, drop=0.3, drop_path=0.2),   # the 2024 backbone
    "cnx": dict(timm="convnext_small.in12k_ft_in1k", size=256, bs=48, lr=3e-4, drop=0.0, drop_path=0.2),
}
PROBE = {   # frozen general-purpose backbones: nothing in them is trained, only one linear layer on top
    "dinos": dict(timm="vit_small_patch14_dinov2.lvd142m", size=224),
    "dinob": dict(timm="vit_base_patch14_dinov2.lvd142m", size=224),
    "clip": dict(timm="vit_base_patch16_clip_224.openai", size=224),
    "siglip": dict(timm="vit_base_patch16_siglip_224.webli", size=224),
    "clipl": dict(timm="vit_large_patch14_clip_224.openai", size=224),
    "dinol": dict(timm="vit_large_patch14_dinov2.lvd142m", size=224),
}
SHM = os.environ.get("DD_SHM", "/dev/shm/dd")   # RAM disk shared by the processes (main() falls back to /tmp)
OUT = "/kaggle/working"
BASELINE_2024 = dict(seconds=30330, what="2024 notebook: 5 folds x 10 epochs of B3 at 256 px, split by image, "
                     "one P100, including test-set inference", source="its Kaggle run page: 8h 25m 30s")


def variant(key):
    """'r18:epochs=8+lr=1e-3' -> (the model's settings with overrides, run-setting overrides)."""
    name, _, opts = key.partition(":")
    arch, cfg = dict(ARCH[name]), {}
    if REAL:
        arch["size"] = 224                                # the real-video frames are stored at 224 px
    for k, v in (kv.split("=") for kv in opts.split("+") if kv):
        if k in arch:
            arch[k] = type(arch[k])(v)
        else:
            cfg[k] = float(v) if "." in v or "e" in v else int(v)
    return arch, cfg


# ---------------------------------------------------------------- prepare: decode once, split by driver

def store_px(arch):
    """Side of the stored square. 240 lets libjpeg decode a 640x480 photo straight to half size."""
    if REAL:
        return 224
    return 240 if arch["size"] <= 224 else 256


def decode_all(paths, store, out):
    """Every JPEG -> uint8 [3, store, store] (RGB), written straight into the shared array `out`.
    Threads, not processes: PIL releases the GIL while it reads and decodes, and nothing is copied between
    processes. draft() makes libjpeg decode at half size when that is still at least `store` pixels.
    (Measured: nvjpeg through torchvision managed 182 images/s here; this path is CPU-parallel instead.)"""
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image

    def one(i):
        t0 = time.perf_counter()
        if "#" in paths[i]:                               # a video frame: decode_videos() fills these
            return 0.0, 0.0
        with open(paths[i], "rb") as fh:
            raw = fh.read()
        t1 = time.perf_counter()
        im = Image.open(io.BytesIO(raw))
        im.draft("RGB", (store, store))
        out[i] = np.asarray(im.convert("RGB").resize((store, store), Image.BILINEAR)).transpose(2, 0, 1)
        return t1 - t0, time.perf_counter() - t1
    with ThreadPoolExecutor(32) as pool:
        spent = np.array(list(pool.map(one, range(len(paths))))).sum(0)
    return float(spent[0]), float(spent[1])


def decode_videos(paths, store, out):
    """Rows written as 'video.mp4#frame': each video is read once, front to back, keeping the frames asked for."""
    import cv2
    from concurrent.futures import ThreadPoolExecutor
    want = {}
    for i, p in enumerate(paths):
        if "#" in p:
            v, f = p.rsplit("#", 1)
            want.setdefault(v, {})[int(f)] = i

    def one(v):
        cap, need, n = cv2.VideoCapture(v), want[v], 0
        last = max(need)
        while n <= last and cap.grab():
            if n in need:
                ok, fr = cap.retrieve()
                if ok:
                    fr = cv2.resize(fr, (store, store), interpolation=cv2.INTER_AREA)
                    out[need[n]] = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
            n += 1
        cap.release()
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(one, list(want)))
    return len(want)


def person_crops(store):
    """Replace every stored frame by a square crop around the largest person in it (the driver), so the backbone
    sees the person more than the car. Frames where no person is found stay whole. The frames are changed in place,
    so a marker beside them says "started", then "done": --reuse never crops twice nor uses half-cropped frames."""
    if crop_mark(store) == "done":
        return print("person crops: the reused frames are cropped already", flush=True)
    crop_mark(store, "started")
    from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
    dev = torch.device("cuda:0")
    det = fasterrcnn_mobilenet_v3_large_fpn(weights="DEFAULT", box_score_thresh=0.5, min_size=384, max_size=384).to(dev).eval()
    x = np.load(f"{SHM}/x{store}.npy", mmap_mode="r+")
    found, pad = 0, 0.08 * store
    with torch.no_grad():
        for s in range(0, len(x), 32):
            b = torch.from_numpy(np.array(x[s:s + 32])).to(dev).float() / 255
            for i, o in enumerate(det(list(b))):
                bx = o["boxes"][o["labels"] == 1]
                if not len(bx):
                    continue
                x0, y0, x1, y1 = bx[((bx[:, 2] - bx[:, 0]) * (bx[:, 3] - bx[:, 1])).argmax()].tolist()
                x0, y0, x1, y1 = int(max(0, x0 - pad)), int(max(0, y0 - pad)), int(min(store, x1 + pad)), int(min(store, y1 + pad))
                if x1 - x0 < 24 or y1 - y0 < 24:
                    continue
                crop = F.interpolate(b[i:i + 1, :, y0:y1, x0:x1], size=(store, store), mode="bilinear")
                x[s + i] = (crop[0] * 255).round().clamp(0, 255).byte().cpu().numpy()
                found += 1
    x.flush()
    crop_mark(store, "done")
    print(f"person crops: {found} of {len(x)} frames", flush=True)


def vlog_trees(hits):
    """Every labels.csv tree of the vlog-frames dataset (version >= 3 holds one per pack). The first tree in sorted
    order keeps its file ids; later trees get their folder name in front, so ids stay unique. Adds a `path` column."""
    import pandas as pd
    trees = []
    for i, h in enumerate(sorted(hits)):
        t = pd.read_csv(h, dtype={"video": str})
        d = os.path.dirname(h)
        t["path"] = d + "/" + t["file"].astype(str)
        if i:
            t["file"] = os.path.basename(d) + "/" + t["file"].astype(str)
        trees.append(t)
    print("vlog label trees:", [(os.path.basename(os.path.dirname(h)), len(t)) for h, t in zip(sorted(hits), trees)], flush=True)
    v = pd.concat(trees, ignore_index=True)
    # Sealed test people (R0, 2026-12-10) never train. The list is private (it names channels), so it comes from an
    # attached private dataset or HEED_SEALED, never from this repo; with more than one tree it must be there.
    seal = [os.environ["HEED_SEALED"]] if os.environ.get("HEED_SEALED") else \
        glob.glob("/kaggle/input/**/sealed_groups.csv", recursive=True) + glob.glob("/kaggle/input/**/SEALED-GROUPS.csv", recursive=True)
    assert seal or len(trees) == 1, "several label trees but no sealed_groups.csv attached: sealed test people would train"
    if seal:
        sg = pd.read_csv(seal[0], dtype=str)
        sealed = set(sg.loc[sg["sealed"].str.strip().str.lower() == "true", "group"])
        drop = v["channel"].astype(str).isin(sealed)
        print(f"sealed test groups: {len(sealed)} listed, {int(drop.sum())} rows dropped from training", flush=True)
        v = v[~drop].reset_index(drop=True)
    return v


def heed_frames(cfg):
    """One table over the sources. Columns: path, img, subject (one person), classname, source, kind, conf."""
    import pandas as pd
    parts = []
    hits = glob.glob("/kaggle/input/**/labels.csv", recursive=True)
    assert hits, "Vlog frames not attached (heed-vlog-frames)."
    v = vlog_trees(hits)
    if "subject_is_driver" in v:                           # a passenger or bystander in view is not the driver
        v = v[v["subject_is_driver"].astype(str).str.strip().str.lower() != "no"].reset_index(drop=True)
    v["classname"] = v["label"].map(VLOG_MAP)               # NITYMED (night yawning, research use) is one channel
    ov = glob.glob(OUT + "/overrides.csv")                 # the blind second look at the labels that mattered most
    if ov:
        o = pd.read_csv(ov[0], dtype={"video": str}).rename(columns={"label": "new", "sure": "new_sure"})
        bad = sorted(set(o["new"].dropna()) - set(CLASSES))
        assert not bad, f"overrides.csv has labels that are not classes: {bad}"
        v = v.merge(o, on=["video", "t"], how="left")
        hit = v["new"].notna() & (v["kind"] == "sparse")
        v.loc[hit, "classname"] = v.loc[hit, "new"]
        v.loc[hit, "conf"] = v.loc[hit, "new_sure"].map({"yes": "high", "no": "low"})
        # an in-between frame keeps a label only when the nearest hand labels on both sides agree, in time order;
        # a hand label the map leaves out ("" here) still counts as a side, so it blocks the fill
        s = v.sort_values(["video", "t"], kind="stable")
        sp = s["classname"].fillna("").where(s["kind"] == "sparse")
        before, after = sp.groupby(s["video"]).ffill(), sp.groupby(s["video"]).bfill()
        dense = v["kind"] == "dense"
        v.loc[dense, "classname"] = before.where((before == after) & (before != "")).reindex(v.index)[dense]
        print("label corrections applied:", int(hit.sum()), flush=True)
    v = v[v["classname"].notna()].rename(columns={"channel": "subject", "file": "img"})
    v["source"] = "vlog"
    parts.append(v[["path", "img", "subject", "classname", "source", "kind", "conf"]])
    ala = glob.glob("/kaggle/input/**/Using Phone", recursive=True)
    assert ala, "Ala Mahlak driver monitoring dataset not attached."
    rows = [(f"{os.path.dirname(ala[0])}/{d}/{f}", f"{d}/{f}", "ala_car1" if f[-9:-4].isdigit() and f[-10] == "_" else "ala_car2", c, "ala", "sparse", "high")
            for d, c in ALA_MAP.items() for f in sorted(os.listdir(f"{os.path.dirname(ala[0])}/{d}"))]
    parts.append(pd.DataFrame(rows, columns=parts[0].columns))
    # FORM (Zenodo 6695771, CC BY 4.0): phone photos of many people in one more real car. Optional: used when present.
    form = glob.glob("/kaggle/input/**/FORM/rotated", recursive=True) + glob.glob("/kaggle/temp/**/FORM/rotated", recursive=True)
    if form:
        root = os.path.dirname(form[0])
        rows = [(f"{root}/{d}/{f}", f"FORM/{d}/{f}", "form_car3", c, "form", "sparse", "high")
                for d, c in FORM_MAP.items() for f in sorted(os.listdir(f"{root}/{d}"))]
        parts.append(pd.DataFrame(rows, columns=parts[0].columns))
    sim = glob.glob("/kaggle/input/**/DriverActivityDataset", recursive=True)
    assert sim, "Driver Activity Dataset not attached."
    rows = []
    for vid in sorted(glob.glob(sim[0] + "/s*/s*_o02_a*_rgb.mp4")):
        sub, _, act = os.path.basename(vid).split("_")[:3]
        if act in SIM_MAP:                                # one frame a second, the first and last five seconds left out
            rows += [(f"{vid}#{n}", f"{os.path.basename(vid)}#{n}", "sim_" + sub, SIM_MAP[act], "sim", "sparse", "high")
                     for n in range(150, 1651, 30)]
    parts.append(pd.DataFrame(rows, columns=parts[0].columns))
    df = pd.concat(parts, ignore_index=True)
    if cfg["smoke"]:
        df = pd.concat([g.iloc[np.linspace(0, len(g) - 1, min(len(g), 400 if s == "ala" else 12)).astype(int)]
                        for (s, _), g in df.groupby(["source", "subject"], sort=False)], ignore_index=True)
    return df


def crop_mark(store, state=None):
    """The person-crop marker beside the stored frames: None (whole frames), "started" or "done". `state` writes it."""
    p = f"{SHM}/cropped{store}"
    if state:
        with open(p, "w") as fh:
            fh.write(state)
    return open(p).read().strip() if os.path.exists(p) else None


def kept(df, cfg):
    """Rows the shipped model trains on: every subject but those named by --final-without (each must exist)."""
    out = [s for s in str(cfg.get("final_without") or "").split(";") if s]
    unknown = sorted(set(out) - set(df["subject"].astype(str)))
    assert not unknown, f"--final-without names no subject in the data: {unknown}"
    return ~df["subject"].astype(str).isin(out).values


def spread_cars(df, splits, held, hand, folds):
    """Moves real cars (subjects named ala_* or form_*) so no fold holds out two of them: a model scored on one car
    always trained on the others. A car that shares its fold moves to the next fold that has no car."""
    is_car = lambda s: str(s).startswith(("ala_", "form_"))                                   # noqa: E731
    for f in range(folds):
        cars = sorted(s for s in held[f"cv{f}"] if is_car(s))
        for car in cars[1:]:
            g = next(k % folds for k in range(f + 1, f + folds) if not any(is_car(s) for s in held[f"cv{k % folds}"]))
            rows = np.flatnonzero((df["subject"] == car).values)
            splits[f"cv{f}_va"], splits[f"cv{f}_tr"] = np.setdiff1d(splits[f"cv{f}_va"], rows), np.union1d(splits[f"cv{f}_tr"], rows)
            splits[f"cv{g}_tr"], splits[f"cv{g}_va"] = np.setdiff1d(splits[f"cv{g}_tr"], rows), np.union1d(splits[f"cv{g}_va"], rows[hand[rows]])
            held[f"cv{f}"].remove(car)
            held[f"cv{g}"] = sorted(held[f"cv{g}"] + [car])


def make_splits(df, cfg):
    """Writes splits.npz (row indices per job) from this run's folds, seed and --final-without; returns the held-out
    subjects per fold."""
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    hand = (df["kind"] == "sparse").values if "kind" in df else np.ones(len(df), bool)   # only these are scored
    splits, held = {}, {}
    sgkf = StratifiedGroupKFold(n_splits=cfg["folds"], shuffle=True, random_state=cfg["seed"])
    for f, (tr, va) in enumerate(sgkf.split(df, df["y"], groups=df["subject"])):
        held[f"cv{f}"] = sorted(df["subject"].iloc[va].unique())
        assert not set(held[f"cv{f}"]) & set(df["subject"].iloc[tr]), "driver leak"
        splits[f"cv{f}_tr"], splits[f"cv{f}_va"] = tr, va[hand[va]]
    if DATA == "heed":                                   # two real cars are never held out together
        spread_cars(df, splits, held, hand, cfg["folds"])
    # The 2024 split: StratifiedKFold on `subject`, so every driver is on both sides. One fold shows the inflation.
    tr, va = next(StratifiedKFold(n_splits=cfg["folds"], shuffle=True, random_state=cfg["seed"]).split(df, df["subject"]))
    splits["img0_tr"], splits["img0_va"] = tr, va[hand[va]]
    # the shipped model may leave one person or car out, so footage of them stays unseen (--final-without)
    splits["final_tr"] = np.flatnonzero(kept(df, cfg))
    splits["final_va"] = np.arange(0)
    np.savez(SHM + "/splits.npz", **splits)
    return held


def prepare(cfg, store):
    import pandas as pd
    if cfg.get("reuse") and os.path.exists(SHM + "/df.csv"):    # a later run in the same session decodes nothing again
        df = pd.read_csv(SHM + "/df.csv", dtype={"subject": str, "img": str})
        mark = crop_mark(store)
        assert mark != "started", "the stored frames are half person-cropped (that run died): run without --reuse"
        assert mark is None or cfg.get("crop_person"), "the stored frames are person-cropped: add --crop-person or drop --reuse"
        held = make_splits(df, cfg)                        # the folds of THIS run; only the decode is reused
        saved = json.load(open(SHM + "/prepared.json"))
        json.dump(cfg, open(SHM + "/cfg.json", "w"))
        open(f"{SHM}/ready{store}", "w").close()
        print(f"reused {len(df)} prepared images", flush=True)
        return df, held, dict(saved["stats"], reused=True)
    if DATA == "heed":
        df = heed_frames(cfg)
    elif DATA == "vlogs":
        # labels.csv: file, video, channel, subject_is_driver, t, label, conf, moving, kind. One driver = one channel.
        # kind "sparse" = a frame labelled by hand, "dense" = a frame between two hand labels that agree.
        hits = glob.glob("/kaggle/input/**/labels.csv", recursive=True)
        assert hits, "Vlog frames not attached (heed-vlog-frames)."
        df = vlog_trees(hits)
        df["classname"] = df["label"].map(VLOG_MAP)
        df = df[df["classname"].notna()].rename(columns={"channel": "subject", "file": "img"})
        if cfg["smoke"]:
            df = df.groupby("subject", group_keys=False).head(40)
        df = df.reset_index(drop=True)
    else:
        hits = glob.glob("/kaggle/input/**/driver_imgs_list.csv", recursive=True)
        assert hits, "Competition data not attached (state-farm-distracted-driver-detection)."
        root = os.path.dirname(hits[0])
        df = pd.read_csv(hits[0])
        if cfg["smoke"]:
            df = df.groupby("subject", group_keys=False).sample(n=24, random_state=cfg["seed"])
        df = df.reset_index(drop=True)
        df["path"] = root + "/imgs/train/" + df["classname"] + "/" + df["img"]
    df["y"] = df["classname"].map({c: i for i, c in enumerate(CLASSES)})
    held = make_splits(df, cfg)                            # before the decode: a bad --final-without stops here
    t = time.time()
    need, free = len(df) * 3 * store * store, shutil.disk_usage(SHM).free   # a full RAM disk kills the run with SIGBUS, silently
    assert need < free * 0.97, f"frames need {need / 2**30:.1f} GiB, {SHM} has {free / 2**30:.1f} GiB free: set DD_SHM=/tmp/dd"
    x = np.lib.format.open_memmap(f"{SHM}/x{store}.npy", mode="w+", dtype=np.uint8, shape=(len(df), 3, store, store))
    read_s, decode_s = decode_all(df["path"].tolist(), store, x)
    if DATA == "heed":
        decode_videos(df["path"].tolist(), store, x)
        print("sources:", df.groupby("source")["subject"].nunique().to_dict(), df.groupby(["source", "classname"]).size().to_dict(), flush=True)
    x.flush()
    del x
    wall = time.time() - t
    np.save(SHM + "/y.npy", df["y"].values.astype(np.int64))
    json.dump(cfg, open(SHM + "/cfg.json", "w"))
    open(f"{SHM}/ready{store}", "w").close()                 # the waiting training processes start now
    print(f"prepared {len(df)} images of {df['subject'].nunique()} drivers at {store} px in {wall:.1f}s "
          f"({len(df) / wall:.0f} img/s; thread-seconds: read {read_s:.0f}, decode {decode_s:.0f})", flush=True)
    stats = dict(seconds=round(wall, 1), store_px=store, images_per_second=round(len(df) / wall),
                 read_thread_seconds=round(read_s, 1), decode_thread_seconds=round(decode_s, 1))
    df.to_csv(SHM + "/df.csv", index=False)
    json.dump(dict(held=held, stats=stats), open(SHM + "/prepared.json", "w"))
    return df, held, stats


# ---------------------------------------------------------------- train: everything on the GPU

def gpu_augment(x, size, mean, std):
    """uint8 [B,3,S,S] on the GPU -> normalised float [B,3,size,size], channels-last. No horizontal flip:
    left-hand and right-hand classes are defined by which side the camera is on."""
    b, dev = x.shape[0], x.device
    x = x.float()
    if size != x.shape[-1]:
        x = F.interpolate(x, size=(size, size), mode="bilinear", antialias=True)
    rnd = lambda *shape: torch.rand(*shape, device=dev)                      # noqa: E731
    ang = (rnd(b) * 2 - 1) * math.radians(8)
    scale = 0.85 + 0.30 * rnd(b)
    cos, sin = torch.cos(ang) / scale, torch.sin(ang) / scale
    theta = torch.stack([torch.stack([cos, -sin, (rnd(b) * 2 - 1) * 0.16], 1),
                         torch.stack([sin, cos, (rnd(b) * 2 - 1) * 0.16], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(theta, (b, 3, size, size), align_corners=False), mode="bilinear",
                      padding_mode="zeros", align_corners=False)
    jit = lambda: (1 + (rnd(b, 1, 1, 1) * 2 - 1) * 0.35)                      # noqa: E731
    x = x * jit()                                                             # brightness
    mid = x.mean((1, 2, 3), keepdim=True)
    x = (x - mid) * jit() + mid                                               # contrast
    gray = (x * torch.tensor([0.299, 0.587, 0.114], device=dev).view(1, 3, 1, 1)).sum(1, keepdim=True)
    x = (x - gray) * jit() + gray                                             # saturation
    x = torch.where(rnd(b, 1, 1, 1) < 0.05, gray.expand_as(x), x).clamp_(0, 255)
    x = (x - mean) / std
    area = (0.02 + 0.10 * rnd(b)) * size * size                               # random erasing, one box per image
    ratio = torch.exp(math.log(0.3) + rnd(b) * (math.log(3.3) - math.log(0.3)))
    h, w = (area * ratio).sqrt().clamp(1, size), (area / ratio).sqrt().clamp(1, size)
    top, left = rnd(b) * (size - h), rnd(b) * (size - w)
    ys = torch.arange(size, device=dev).view(1, size, 1)
    xs = torch.arange(size, device=dev).view(1, 1, size)
    box = ((ys >= top.view(b, 1, 1)) & (ys < (top + h).view(b, 1, 1)) & (xs >= left.view(b, 1, 1))
           & (xs < (left + w).view(b, 1, 1)) & (rnd(b, 1, 1) < 0.25))
    return x.masked_fill(box.unsqueeze(1), 0.0).contiguous(memory_format=torch.channels_last)


class Ema:
    """Running average of the weights; it is what gets scored and shipped. One fused update per step."""
    def __init__(self, model, total_steps):
        self.module = copy.deepcopy(model).eval().requires_grad_(False)
        self.decay, self.n = 1 - 1 / max(8.0, 0.04 * total_steps), 0          # horizon: 4% of the run
        floats = lambda m: [t for t in list(m.parameters()) + list(m.buffers()) if t.is_floating_point()]  # noqa: E731
        self.avg, self.src = floats(self.module), floats(model)

    @torch.no_grad()
    def update(self):
        self.n += 1
        w = 1 - min(self.decay, (1 + self.n) / (10 + self.n))
        torch._foreach_lerp_(self.avg, self.src, w)


def resolutions(final, epochs, start):
    """Low resolution first, the final two epochs at full size."""
    if epochs < 3 or start >= 1:
        return [final] * epochs
    ramp = [start + (1 - start) * e / (epochs - 2) for e in range(epochs - 1)] + [1.0]
    return [max(64, int(round(final * r / 32)) * 32) for r in ramp]


@torch.no_grad()
def predict(model, x_all, idx, size, mean, std):
    model.eval()
    out = []
    for s in range(0, len(idx), 512):
        x = x_all[idx[s:s + 512]].float()
        if size != x.shape[-1]:
            x = F.interpolate(x, size=(size, size), mode="bilinear", antialias=True)
        x = ((x - mean) / std).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(model(x).float())
    return torch.cat(out).cpu()


def fit(arch, cfg, x_all, y_all, tr, va, tag, seed, dev):
    import timm
    from timm.data import Mixup
    from timm.loss import SoftTargetCrossEntropy
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    started = time.time()
    model = timm.create_model(arch["timm"], pretrained=True, num_classes=NC, drop_rate=arch["drop"],
                              drop_path_rate=arch["drop_path"]).to(dev).to(memory_format=torch.channels_last)
    bs = cfg["bs"] or arch["bs"]
    steps = len(tr) // bs
    opt = torch.optim.AdamW(model.parameters(), lr=arch["lr"], weight_decay=1e-2, fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=arch["lr"], total_steps=cfg["epochs"] * steps, pct_start=0.15)
    scaler = torch.amp.GradScaler("cuda")
    ema = Ema(model, cfg["epochs"] * steps)
    mix = Mixup(mixup_alpha=0.2, cutmix_alpha=1.0, prob=cfg["mix_prob"], switch_prob=0.5, label_smoothing=0.1,
                num_classes=NC)
    crit = SoftTargetCrossEntropy()
    mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1) * 255
    std = torch.tensor(STD, device=dev).view(1, 3, 1, 1) * 255
    log = []
    for ep, size in enumerate(resolutions(arch["size"], cfg["epochs"], cfg["start_res"])):
        model.train()
        t, total = time.time(), torch.zeros((), device=dev)
        perm = tr[torch.randperm(len(tr), device=dev)]
        for i in range(steps):
            idx = perm[i * bs:(i + 1) * bs]
            with torch.no_grad():
                x = gpu_augment(x_all[idx], size, mean, std)
            x, soft = mix(x, y_all[idx])
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = crit(model(x), soft)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt); scaler.update(); sched.step()                  # the schedule moves every batch
            ema.update()
            total += loss.detach()                                           # no .item() here: that would wait on the GPU
        torch.cuda.synchronize(dev)                                          # once per epoch, so the timing is true
        sec = time.time() - t
        row = dict(epoch=ep + 1, px=size, train_loss=round(total.item() / steps, 4), seconds=round(sec, 1),
                   images_per_second=round(steps * bs / sec))
        if cfg["watch"] and len(va):                                         # watching costs time; off by default
            row["val_acc"] = round(float((predict(ema.module, x_all, va, arch["size"], mean, std).argmax(1)
                                          == y_all[va].cpu()).float().mean()), 4)
        log.append(row); print(tag, row, flush=True)
    logits = predict(ema.module, x_all, va, arch["size"], mean, std) if len(va) else None
    return dict(logits=logits, log=log, t_start=started, t_end=time.time(),
                state={k: v.cpu() for k, v in ema.module.state_dict().items()} if tag.endswith("final") else None)


def worker(a):
    """One process per GPU: load the shared tensor onto this GPU, then run its jobs one after another."""
    arch, over = variant(a.model)
    torch.backends.cudnn.benchmark = bool(over.get("bench", 0))             # measured per run, not assumed
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    dev = torch.device(f"cuda:{a.gpu}")
    import timm  # noqa: F401 - imported, and CUDA started, while the main process is still decoding
    torch.zeros(1, device=dev)
    while not os.path.exists(f"{SHM}/ready{store_px(arch)}"):
        time.sleep(0.05)
    cfg = {**json.load(open(SHM + "/cfg.json")), **over}
    disk = np.load(f"{SHM}/x{store_px(arch)}.npy", mmap_mode="r")
    x_all = torch.empty(disk.shape, dtype=torch.uint8, device=dev)
    for s in range(0, len(disk), 4096):
        x_all[s:s + 4096] = torch.from_numpy(np.array(disk[s:s + 4096])).to(dev)
    y_all = torch.from_numpy(np.load(SHM + "/y.npy")).to(dev)
    splits = np.load(SHM + "/splits.npz")
    for n, job in enumerate(a.jobs.split(",")):
        tr, va = (torch.from_numpy(splits[f"{job}_{k}"]).to(dev) for k in ("tr", "va"))
        res = fit(arch, cfg, x_all, y_all, tr, va, f"{a.model} gpu{a.gpu} {job}", cfg["seed"] + 17 * n + a.gpu, dev)
        torch.save(res, f"{SHM}/out/{a.model}_{job}.pt")


def plan(jobs, gpus):
    """Cross-validation folds first, spread over the GPUs; the extra jobs fill the shorter queue."""
    queues = [[] for _ in range(gpus)]
    for i, j in enumerate(j for j in jobs if j.startswith("cv")):
        queues[i % gpus].append(j)
    for j in (j for j in jobs if not j.startswith("cv")):
        min(queues, key=len).append(j)
    return queues


def launch(key, gpu, jobs):
    """Start one training process. It imports and starts CUDA at once, then waits for the frames to be ready."""
    return subprocess.Popen([sys.executable, os.path.abspath(__file__), "--worker", "--gpu", str(gpu), "--model", key,
                             "--jobs", ",".join(jobs)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def wait(procs):
    def pump(p):
        for line in p.stdout:
            if "UserWarning" not in line and "warnings.warn" not in line and line.strip():
                print(line.rstrip(), flush=True)
    threads = [threading.Thread(target=pump, args=(p,)) for p in procs]
    [t.start() for t in threads]; [t.join() for t in threads]
    assert all(p.wait() == 0 for p in procs), "a training process failed (see its output above)"


# ---------------------------------------------------------------- score and export

def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def temperature(logits, y):
    lt = torch.zeros(1, requires_grad=True)
    z, t = torch.tensor(logits), torch.tensor(y)
    opt = torch.optim.LBFGS([lt], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(z / lt.exp(), t)
        loss.backward()
        return loss
    opt.step(closure)
    return float(lt.detach().exp())


def report(logits, y, temp=1.0):
    from sklearn.metrics import accuracy_score, confusion_matrix, log_loss, precision_recall_fscore_support
    p = softmax(logits / temp)
    pred = p.argmax(1)
    pr, rc, f1, sup = precision_recall_fscore_support(y, pred, labels=list(range(NC)), zero_division=0)
    return dict(
        n=int(len(y)), accuracy=round(float(accuracy_score(y, pred)), 4), macro_f1=round(float(f1.mean()), 4),
        log_loss=round(float(log_loss(y, p, labels=list(range(NC)))), 4),
        per_class=[dict(cls=CLASSES[i], label=LABELS[i], precision=round(float(pr[i]), 4), recall=round(float(rc[i]), 4),
                        f1=round(float(f1[i]), 4), support=int(sup[i])) for i in range(NC)],
        confusion=confusion_matrix(y, pred, labels=list(range(NC))).tolist())   # rows = truth, columns = predicted


def need_onnx():
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxruntime"])


# ---------------------------------------------------------------- probe: frozen backbone, one trained layer

class Features(nn.Module):
    """Frozen backbone. Input: float RGB 0..255, size x size. Output: class token + mean of the patch tokens."""
    def __init__(self, name, size, pretrained=True):
        super().__init__()
        import timm
        self.net = timm.create_model(name, pretrained=pretrained, num_classes=0, img_size=size)
        pc = self.net.pretrained_cfg
        self.register_buffer("mean", torch.tensor(pc["mean"]).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor(pc["std"]).view(1, 3, 1, 1) * 255)

    def forward(self, x):
        t = self.net.forward_features((x - self.mean) / self.std)
        return torch.cat([t[:, 0], t[:, self.net.num_prefix_tokens:].mean(1)], 1)


class Concat(nn.Module):
    """Several frozen backbones on the same frames (a "clip+clipl" key): each one normalises the 0..255 input with
    its own mean and std, its features are scaled to unit length, then they are put side by side in key order."""
    def __init__(self, parts):
        super().__init__()
        self.parts = nn.ModuleList(parts)

    def forward(self, x):
        return torch.cat([F.normalize(p(x), dim=1) for p in self.parts], 1)


class ProbeDeploy(nn.Module):
    def __init__(self, feats, w, b):
        super().__init__()
        self.feats, self.head = feats, nn.Linear(w.shape[0], w.shape[1])
        self.head.weight.data, self.head.bias.data = w.t().contiguous(), b

    def forward(self, x):
        return self.head(self.feats(x))


@torch.no_grad()
def extract(feats, store, size, dev):
    """One forward pass over every frame, half of them on each GPU. Frozen weights, so this is done once for all
    folds (no leak: nothing is fitted here)."""
    from concurrent.futures import ThreadPoolExecutor
    disk = np.load(f"{SHM}/x{store}.npy", mmap_mode="r")
    devs = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())]
    nets = [feats] + [copy.deepcopy(feats).to(d) for d in devs[1:]]
    cuts = np.linspace(0, len(disk), len(devs) + 1).astype(int)

    def part(k):
        out = []
        with torch.no_grad():                              # grad mode is per thread
            for s in range(cuts[k], cuts[k + 1], 256):
                x = torch.from_numpy(np.array(disk[s:min(s + 256, cuts[k + 1])])).to(devs[k]).float()
                x = F.interpolate(x, size=(size, size), mode="bilinear", antialias=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    out.append(nets[k](x).float().to(dev))
        return torch.cat(out)
    with ThreadPoolExecutor(len(devs)) as pool:
        return torch.cat(list(pool.map(part, range(len(devs)))))


def fit_probe(f, y, l2=1e-3):
    """Multinomial logistic regression on standardised features, full batch, L-BFGS on the GPU.
    Returns weights and bias that apply to the RAW features (the standardisation is folded in)."""
    mu, sd = f.mean(0, keepdim=True), f.std(0, keepdim=True) + 1e-6
    z = (f - mu) / sd
    w = torch.zeros(f.shape[1], NC, device=f.device, requires_grad=True)
    b = torch.zeros(NC, device=f.device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=300, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(z @ w + b, y) + l2 * (w * w).sum()
        loss.backward()
        return loss
    opt.step(closure)
    w = (w.detach() / sd.t())
    return w, b.detach() - (mu @ w).squeeze(0)


def probe(key, df, held, cfg, t0, runs):
    specs = [PROBE[n] for n in key.split("+")]           # "clip+clipl": several backbones, features side by side
    dev, y, size, tag = torch.device("cuda:0"), torch.from_numpy(df["y"].values).cuda(), specs[0]["size"], key.replace("+", "_")
    assert all(s["size"] == size for s in specs), "backbones joined by + must share one input size (one ONNX input)"
    started, fs, nets, extract_s = time.time(), [], [], 0.0
    for spec in specs:              # one backbone on the GPUs at a time: its features stay, its weights go to the CPU
        feats = Features(spec["timm"], size).to(dev).eval()
        t = time.time()
        fs.append(extract(feats, 224 if REAL else 240, size, dev))
        torch.cuda.synchronize()
        extract_s += time.time() - t
        if cfg["final"]:
            nets.append(feats.cpu())                     # the export needs them; extract()'s copies are gone already
        del feats
        torch.cuda.empty_cache()
    # one backbone: its raw features, exactly as before (earlier numbers stay reproducible); several: each one
    # scaled to unit length first, so no backbone outweighs another by the size of its numbers
    f = fs[0] if len(fs) == 1 else torch.cat([F.normalize(x, dim=1) for x in fs], 1)
    del fs
    if cfg.get("save_features"):                         # for experiments off the GPU: features, frame table, folds
        np.save(f"{OUT}/feat_{tag}.npy", f.half().cpu().numpy())
        df.drop(columns=["path"]).to_csv(f"{OUT}/frames.csv", index=False)
        shutil.copy(SHM + "/splits.npz", f"{OUT}/splits.npz")
    splits, oof, folds = np.load(SHM + "/splits.npz"), np.zeros((len(df), NC), np.float32), []
    t = time.time()
    for k in range(cfg["folds"]):
        tr, va = (torch.from_numpy(splits[f"cv{k}_{s}"]).to(dev) for s in ("tr", "va"))
        w, b = fit_probe(f[tr], y[tr], cfg.get("l2", 1e-3))
        logits = (f[va] @ w + b).cpu().numpy()
        oof[va.cpu().numpy()] = logits
        m = report(logits, df["y"].values[va.cpu().numpy()])
        folds.append(dict(fold=k, held_out_drivers=held[f"cv{k}"], accuracy=m["accuracy"], macro_f1=m["macro_f1"]))
    fit_s = time.time() - t
    cv_seconds = runs["prepare"]["seconds"] + (time.time() - started)
    yn = df["y"].values
    sc = np.zeros(len(df), bool)
    for k in range(cfg["folds"]):
        sc[splits[f"cv{k}_va"]] = True                     # every frame, or only the hand-labelled ones (real video)
    R = dict(backbone=specs[0] if len(specs) == 1 else specs, kind="frozen backbone + linear probe", folds=folds,
             temperature=round(temperature(oof[sc], yn[sc]), 4),
             held_out_drivers_pooled=report(oof[sc], yn[sc]), feature_dim=int(f.shape[1]),
             time=dict(decode_seconds=runs["prepare"]["seconds"], extract_seconds=round(extract_s, 1),
                       extract_images_per_second=round(len(df) / extract_s), five_probes_seconds=round(fit_s, 1),
                       cross_validation_wall_seconds=round(cv_seconds, 1), baseline_2024=BASELINE_2024,
                       times_faster_than_2024=round(BASELINE_2024["seconds"] / cv_seconds, 1),
                       note="decode + backbone load + one feature pass + five probes; the decode is shared when "
                            "several backbones run in one script"))
    pred = oof.argmax(1)
    R["per_driver_accuracy"] = {s: round(float((pred[g.index] == g["y"].values).mean()), 4) for s, g in df[sc].groupby("subject")}
    real_video_extras(R, df, oof, yn, sc)
    for src, v in R.get("by_source", {}).items():
        print(f"{key} SOURCE {src}:", v, flush=True)
    if "attentive_vs_distracted" in R:
        print(f"{key} ATTENTIVE/DISTRACTED:", R["attentive_vs_distracted"], flush=True)
    o = df[["subject", "classname", "img"]].copy()
    o["scored"] = sc
    for i, c in enumerate(CLASSES):
        o["logit_" + c] = oof[:, i]
    o.to_csv(f"{OUT}/oof_{tag}.csv", index=False)
    if cfg["final"]:
        need_onnx()
        import timm
        keep = torch.from_numpy(kept(df, cfg)).to(dev)
        w, b = fit_probe(f[keep], y[keep], cfg.get("l2", 1e-3))               # the shipped head
        R["final_trained_without"] = cfg.get("final_without")
        timm.layers.set_fused_attn(False)                                    # plain attention exports cleanly
        clean = [Features(s["timm"], size, pretrained=False) for s in specs]
        for c in clean:
            c.load_state_dict(nets.pop(0).state_dict())                      # each original is freed as it is copied
        body = clean[0] if len(clean) == 1 else Concat(clean)
        R["final"] = dict(trained_on="all drivers, same recipe, no check possible",
                          onnx=export_module(ProbeDeploy(body, w.cpu(), b.cpu()).eval(), size, f"driver_{tag}",
                                             check_rows(df)))
        timm.layers.set_fused_attn(True)
        json.dump(dict(model=" + ".join(s["timm"] for s in specs) + " (frozen) + linear probe", file=f"driver_{tag}.onnx",
                       input_name="frames", output_name="logits",
                       input="float32 NCHW RGB 0..255, frame squashed to size x size (bilinear)",
                       size=size, classes=CLASSES, labels=LABELS, temperature=R["temperature"],
                       trained_without=cfg.get("final_without"), probe_l2=cfg.get("l2", 1e-3),
                       **({"alert_threshold": cfg["alert"]} if cfg.get("alert") else {}),
                       held_out_driver_accuracy=R["held_out_drivers_pooled"]["accuracy"]),
                  open(f"{OUT}/driver_{tag}.json", "w"), indent=1)
    hd = R["held_out_drivers_pooled"]
    print(f"PROBE {key}: held-out accuracy {hd['accuracy']} macro-F1 {hd['macro_f1']} log loss {hd['log_loss']} | "
          f"extract {extract_s:.1f}s ({len(df) / extract_s:.0f} img/s), probes {fit_s:.1f}s, cross-validation "
          f"{cv_seconds:.1f}s = {R['time']['times_faster_than_2024']}x | {R.get('final', {}).get('onnx')}", flush=True)
    del f
    torch.cuda.empty_cache()
    return R


# ---------------------------------------------------------------- language head: CLIP, class descriptions, a blend

PROMPTS = [   # what each class looks like, in plain English; the text tower turns these into a classifier
    ["a driver with both hands on the steering wheel, looking at the road", "a person driving a car attentively",
     "a person driving safely with their hands on the wheel"],
    ["a driver texting on a phone held in their right hand", "a person typing on a smartphone with the right hand while driving"],
    ["a driver holding a phone to their right ear", "a person talking on a cell phone held in the right hand while driving"],
    ["a driver texting on a phone held in their left hand", "a person typing on a smartphone with the left hand while driving"],
    ["a driver holding a phone to their left ear", "a person talking on a cell phone held in the left hand while driving"],
    ["a driver reaching to the dashboard to adjust the radio", "a person operating the car's centre console while driving"],
    ["a driver drinking from a cup", "a person drinking from a bottle while driving"],
    ["a driver turning around and reaching into the back seat", "a person reaching behind the seat while driving"],
    ["a driver fixing their hair", "a person applying makeup while driving", "a driver touching their face and looking in the mirror"],
    ["a driver turned towards the passenger and talking", "a person driving while looking at and talking to the passenger"],
]
TEMPLATES = ["{}", "a photo of {}", "a photo taken inside a car of {}"]
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]      # 0 = class descriptions only, 1 = the head trained on the photos only


class ClipEmbed(nn.Module):
    """CLIP ViT-B/16 image tower. Input: float RGB 0..255, 224 x 224. Output: unit-length 512-d embedding."""
    def __init__(self, pretrained=True):
        super().__init__()
        import timm
        self.net = timm.create_model("vit_base_patch16_clip_224.openai", pretrained=pretrained)
        pc = self.net.pretrained_cfg
        self.register_buffer("mean", torch.tensor(pc["mean"]).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor(pc["std"]).view(1, 3, 1, 1) * 255)

    def forward(self, x):
        return F.normalize(self.net((x - self.mean) / self.std), dim=-1)


def fit_head(e, y, w0, pull=0.1):
    """Logistic regression on unit embeddings, started at the language head w0 and pulled back towards it."""
    w = w0.clone().requires_grad_(True)
    b = torch.zeros(NC, device=e.device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=300, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(e @ w.t() + b, y) + pull * ((w - w0) ** 2).mean()
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach(), b.detach()


def language_head(df, held, cfg, runs):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "open_clip_torch"])
    import open_clip
    dev, yn = torch.device("cuda:0"), df["y"].values
    y = torch.from_numpy(yn).to(dev)
    started = time.time()
    emb = ClipEmbed().to(dev).eval()
    e = extract(emb, 240, 224, dev)
    e = F.normalize(e, dim=-1)
    with torch.no_grad():                                                    # the text tower writes the first classifier
        full, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai")
        full, tok = full.to(dev).eval(), open_clip.get_tokenizer("ViT-B-16")
        rows = []
        for texts in PROMPTS:
            t = F.normalize(full.encode_text(tok([tp.format(p) for p in texts for tp in TEMPLATES]).to(dev)).float(), dim=-1)
            rows.append(F.normalize(t.mean(0), dim=-1))
        w_text = torch.stack(rows) * float(full.logit_scale.exp())           # [10, 512], CLIP's own scale
        disk = np.load(f"{SHM}/x240.npy", mmap_mode="r")                     # the two image towers must agree
        x = F.interpolate(torch.from_numpy(np.array(disk[:32])).to(dev).float(), size=(224, 224), mode="bilinear", antialias=True)
        ref = F.normalize(full.encode_image((x - emb.mean) / emb.std).float(), dim=-1)
        agree = float((ref * e[:32]).sum(-1).min())
        del full
    splits = np.load(SHM + "/splits.npz")
    oof = {a: np.zeros((len(df), NC), np.float32) for a in ALPHAS}
    for k in range(cfg["folds"]):
        tr, va = (torch.from_numpy(splits[f"cv{k}_{s}"]).to(dev) for s in ("tr", "va"))
        w, b = fit_head(e[tr], y[tr], w_text)
        for a in ALPHAS:
            oof[a][va.cpu().numpy()] = (e[va] @ ((1 - a) * w_text + a * w).t() + a * b).cpu().numpy()
    cv_seconds = runs["prepare"]["seconds"] + (time.time() - started)
    w, b = fit_head(e, y, w_text)                                            # all drivers: the shipped heads
    heads, table = {}, []
    for a in ALPHAS:
        temp = temperature(oof[a], yn)
        m = report(oof[a], yn)
        table.append(dict(alpha=a, held_out_accuracy=m["accuracy"], macro_f1=m["macro_f1"], log_loss=m["log_loss"],
                          temperature=round(temp, 4), per_class_recall=[c["recall"] for c in m["per_class"]]))
        heads[str(a)] = dict(W=((1 - a) * w_text + a * w).cpu().tolist(), b=(a * b).cpu().tolist(), temperature=round(temp, 4),
                             held_out_driver_accuracy=m["accuracy"])
        print(f"LANGUAGE alpha {a}: held-out accuracy {m['accuracy']} macro-F1 {m['macro_f1']} log loss {m['log_loss']}", flush=True)
    need_onnx()
    import timm
    timm.layers.set_fused_attn(False)
    clean = ClipEmbed(pretrained=False)
    clean.load_state_dict(emb.state_dict())
    onnx = export_module(clean.eval(), 224, "clip_embed", check_rows(df))
    onnx.pop("accuracy_on_64_training_frames_via_app_preprocessing")
    json.dump(dict(embed="clip_embed.onnx", note="logits = embedding @ W.T + b; alpha 0 = class descriptions only "
                   "(no competition photo touched that head), alpha 1 = trained on the photos", classes=CLASSES, labels=LABELS,
                   prompts=PROMPTS, templates=TEMPLATES, heads=heads), open(f"{OUT}/clip_heads.json", "w"))
    R = dict(kind="CLIP ViT-B/16 image tower (frozen) + language head blended with a trained head", table=table,
             image_towers_agree_min_cosine=round(agree, 4), onnx=onnx,
             time=dict(cross_validation_wall_seconds=round(cv_seconds, 1),
                       times_faster_than_2024=round(BASELINE_2024["seconds"] / cv_seconds, 1)))
    print(f"LANGUAGE towers agree (min cosine) {agree:.4f} | cross-validation {cv_seconds:.1f}s | {onnx}", flush=True)
    return R


class Deploy(nn.Module):
    """Input: float32 NCHW, RGB, 0..255, already squashed to size x size. Output: logits."""
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1) * 255)

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


def export(state, arch, name, check):
    """ONNX with the normalisation inside. Checked against PyTorch on real frames run through the APP's own
    preprocessing (PIL resize of the original JPEG), so a mismatch between training and the app would show here."""
    need_onnx()
    import timm
    net = timm.create_model(arch["timm"], pretrained=False, num_classes=NC, exportable=True)
    net.load_state_dict(state)
    return export_module(Deploy(net).eval(), arch["size"], name, check)


def export_module(dep, size, name, check):
    import onnxruntime as ort
    from PIL import Image
    path = f"{OUT}/{name}.onnx"
    # Over protobuf's 2 GB limit the exporter moves the weights into separate files beside the model, which the
    # hash below and the app would miss: stop instead. clip+clipl is about 1.6 GB, one file.
    gb = sum(t.numel() * t.element_size() for t in dep.state_dict().values()) / 1e9
    assert gb < 1.95, f"{gb:.2f} GB of weights: over ONNX's 2 GB single-file limit"
    kw = dict(input_names=["frames"], output_names=["logits"], opset_version=17,
              dynamic_axes={"frames": {0: "batch"}, "logits": {0: "batch"}})
    try:
        torch.onnx.export(dep, torch.rand(1, 3, size, size) * 255, path, dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(dep, torch.rand(1, 3, size, size) * 255, path, **kw)
    xs = np.stack([np.asarray(Image.open(p).convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.float32)
                   .transpose(2, 0, 1) for p in check["path"]])
    got = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(None, {"frames": xs})[0]
    with torch.no_grad():
        ref = dep(torch.tensor(xs)).numpy()
    return dict(file=os.path.basename(path), bytes=os.path.getsize(path),
                sha256=hashlib.sha256(open(path, "rb").read()).hexdigest(),
                onnx_vs_torch_max_abs_diff=float(np.abs(got - ref).max()),
                accuracy_on_64_training_frames_via_app_preprocessing=float((got.argmax(1) == check["y"].values).mean()))


def check_rows(df):
    """64 stored images for the export check (video frames are not files, so they are left out)."""
    d = df[~df["path"].str.contains("#")]
    return d.sample(min(64, len(d)), random_state=0)


def real_video_extras(R, df, oof, y, sc):
    """Scores that only make sense for the real-video data: per source, and attentive against distracted."""
    pred = oof.argmax(1)
    if DATA == "heed":
        R["by_source"] = {}
        for src in sorted(df["source"].unique()):
            m = sc & (df["source"] == src).values
            if not m.any():                              # a smoke subset can leave a source unscored
                continue
            rp = report(oof[m], y[m])
            R["by_source"][src] = dict(n=rp["n"], drivers=int(df[m]["subject"].nunique()), accuracy=rp["accuracy"],
                                       per_class=[(c["cls"], c["recall"], c["precision"], c["support"]) for c in rp["per_class"]])
    if REAL:
        dis = ~np.isin(np.array(CLASSES), ["safe", "talking", "attentive", "no_driver"])
        clear = (df["conf"] == "high").values

        def two_way(m):
            t, p = dis[y[m]], dis[pred[m]]
            return dict(n=int(m.sum()), accuracy=round(float((t == p).mean()), 4),
                        distracted_recall=round(float((t & p).sum() / max(1, t.sum())), 4),
                        distracted_precision=round(float((t & p).sum() / max(1, p.sum())), 4),
                        always_attentive=round(float((~t).mean()), 4))
        R["attentive_vs_distracted"] = dict(all_hand_labelled=two_way(sc), clear_labels_only=two_way(sc & clear))
        R["clear_labels_only"] = report(oof[sc & clear], y[sc & clear])
        R["majority_class_share"] = round(float(np.bincount(y[sc]).max() / sc.sum()), 4)


def finish(key, df, held, cfg, clock_start):
    arch, y, name = variant(key)[0], df["y"].values, key.partition(":")[0]
    load = lambda job: torch.load(f"{SHM}/out/{key}_{job}.pt", weights_only=True)   # noqa: E731 - tensors, plain data
    splits = np.load(SHM + "/splits.npz")
    oof, fold_of, folds, cv_end = np.zeros((len(df), NC), np.float32), np.full(len(df), -1), [], 0.0
    for f in range(cfg["folds"]):
        res, va = load(f"cv{f}"), splits[f"cv{f}_va"]
        logits = res["logits"].numpy()
        oof[va], fold_of[va] = logits, f
        m = report(logits, y[va])
        cv_end = max(cv_end, res["t_end"])
        folds.append(dict(fold=f, held_out_drivers=held[f"cv{f}"], n_val=int(len(va)), accuracy=m["accuracy"],
                          macro_f1=m["macro_f1"], log_loss=m["log_loss"],
                          seconds=round(res["t_end"] - res["t_start"], 1), epochs=res["log"]))
    sc = fold_of >= 0                                     # every frame, or only the hand-labelled ones (vlogs)
    R = dict(arch=arch, folds=folds, temperature=round(temperature(oof[sc], y[sc]), 4),
             held_out_drivers_pooled=report(oof[sc], y[sc]))
    R["held_out_drivers_pooled_calibrated_log_loss"] = report(oof[sc], y[sc], R["temperature"])["log_loss"]
    pred = oof.argmax(1)
    R["per_driver_accuracy"] = {s: round(float((pred[g.index] == g["y"].values).mean()), 4)
                                for s, g in df[sc].groupby("subject")}
    real_video_extras(R, df, oof, y, sc)
    cv_seconds = cv_end - clock_start
    R["time"] = dict(cross_validation_wall_seconds=round(cv_seconds, 1),
                     note="wall clock from the start of the script to the last fold's score: reading and decoding "
                          "every JPEG, fetching the pretrained weights, and all folds split by driver",
                     baseline_2024=BASELINE_2024, times_faster_than_2024=round(BASELINE_2024["seconds"] / cv_seconds, 1))
    o = df[["subject", "classname", "img"]].copy()
    o["fold"] = fold_of
    for i, c in enumerate(CLASSES):
        o["logit_" + c] = oof[:, i]
    o.to_csv(f"{OUT}/oof_{name}.csv", index=False)
    if cfg["contrast"]:
        res, va = load("img0"), splits["img0_va"]
        m = report(res["logits"].numpy(), y[va])
        R["by_image_split_one_fold_FLAWED"] = dict(accuracy=m["accuracy"], macro_f1=m["macro_f1"], log_loss=m["log_loss"],
                                                   n_val=int(len(va)), note="same recipe, drivers shared between train and check")
    if cfg["final"]:
        res = load("final")
        torch.save(res["state"], f"{OUT}/{name}_final.pth")
        R["final"] = dict(trained_on="all drivers, same recipe, no check possible", epochs=res["log"],
                          onnx=export(res["state"], arch, f"driver_{name}", check_rows(df)))
        json.dump(dict(model=arch["timm"], file=f"driver_{name}.onnx", input_name="frames", output_name="logits",
                       input="float32 NCHW RGB 0..255, frame squashed to size x size (bilinear)", size=arch["size"],
                       classes=CLASSES, labels=LABELS, temperature=R["temperature"],
                       trained_without=cfg.get("final_without"),
                       held_out_driver_accuracy=R["held_out_drivers_pooled"]["accuracy"]),
                  open(f"{OUT}/driver_{name}.json", "w"), indent=1)
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="b0", help="one model key from ARCH")
    ap.add_argument("--race", default="", help="several keys: train one held-out fold of each and compare")
    ap.add_argument("--probe", default="", help="keys from PROBE: frozen backbone + linear probe, all folds; "
                    "clip+clipl = several backbones' unit-length features side by side, one probe and one ONNX")
    ap.add_argument("--language", action="store_true", help="CLIP with a head written by class descriptions, blended")
    ap.add_argument("--data", default="statefarm", choices=["statefarm", "vlogs", "heed"],
                    help="statefarm (the competition photos), vlogs or heed; --data heed and --data=heed both work")
    ap.add_argument("--final-without", default=None, help="subjects to leave out of the shipped model, separated by ;")
    ap.add_argument("--save-features", action="store_true", help="probe mode: also write the frozen features")
    ap.add_argument("--crop-person", action="store_true", help="probe mode: crop every frame to the largest person")
    ap.add_argument("--l2", type=float, default=1e-3, help="probe mode: weight penalty of the linear head")
    ap.add_argument("--alert", type=float, default=0, help="probe mode: alert threshold written into the model json")
    ap.add_argument("--reuse", action="store_true", help="use the frames an earlier run prepared in this session")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--bs", type=int, default=0, help="0 = the model's own batch size")
    ap.add_argument("--start-res", type=float, default=0.57, help="first epoch's resolution as a share of the final one")
    ap.add_argument("--mix-prob", type=float, default=0.3)
    ap.add_argument("--watch", action="store_true", help="score the held-out drivers after every epoch (slower)")
    ap.add_argument("--no-contrast", action="store_true")
    ap.add_argument("--no-final", action="store_true")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--model")
    ap.add_argument("--jobs")
    a = ap.parse_args()
    if a.worker:
        return worker(a)
    assert a.data in ("statefarm", DATA), f"--data {a.data} was read as {DATA} at import"
    assert a.alert == 0 or 0.5 < a.alert < 1, f"--alert must be 0 (off) or between 0.5 and 1, not {a.alert}"
    t0 = time.time()
    assert torch.cuda.is_available(), "No GPU: turn the accelerator on."
    import shutil
    global SHM
    if "DD_SHM" not in os.environ:                       # a small /dev/shm cannot hold the frames: use /tmp then
        if not os.path.isdir("/dev/shm") or shutil.disk_usage("/dev/shm").free < (12 if REAL else 8) << 30:
            SHM = "/tmp/dd"
        os.environ["DD_SHM"] = SHM                       # the training processes inherit it
    os.environ["DD_DATA"] = DATA                         # the training processes inherit it
    kept = [c for c in ("/dev/shm/dd", "/tmp/dd") if os.path.exists(c + "/df.csv")]
    if a.reuse and kept:                                 # the frames prepared last, wherever they were put
        SHM = max(kept, key=lambda c: os.path.getmtime(c + "/df.csv"))
        os.environ["DD_SHM"] = SHM
    if a.reuse and os.path.exists(SHM + "/df.csv"):
        for f in glob.glob(SHM + "/ready*") + glob.glob(SHM + "/out/*"):
            os.remove(f)
    else:
        for c in {SHM, "/dev/shm/dd", "/tmp/dd"}:           # nothing stale is left behind, in RAM or on disk
            shutil.rmtree(c, ignore_errors=True)
        os.makedirs(SHM + "/out")
    cfg = dict(smoke=a.smoke, seed=a.seed, folds=2 if a.smoke else a.folds, epochs=2 if a.smoke else a.epochs,
               bs=32 if a.smoke else a.bs, start_res=a.start_res, mix_prob=a.mix_prob, watch=a.watch,
               contrast=not a.no_contrast, final=not a.no_final, reuse=a.reuse,
               final_without=a.final_without, save_features=a.save_features, l2=a.l2, alert=a.alert,
               crop_person=a.crop_person)
    gpus = torch.cuda.device_count()
    if a.language:
        runs = dict(cfg=cfg, started=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), torch=torch.__version__, models={})
        df, held, runs["prepare"] = prepare(cfg, 224 if REAL else 240)
        runs["models"]["language"] = language_head(df, held, cfg, runs)
        json.dump(runs, open(f"{OUT}/runs_language.json", "w"), indent=1)
        return print("DONE in", round((time.time() - t0) / 60, 2), "min")
    if a.probe:
        bad = [n for k in a.probe.split(",") for n in k.split("+") if n not in PROBE]
        assert not bad, f"not in PROBE: {bad}"           # before the decode, not after it
        runs = dict(cfg=cfg, started=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), torch=torch.__version__,
                    gpus=[torch.cuda.get_device_name(i) for i in range(gpus)], models={})
        df, held, runs["prepare"] = prepare(cfg, 224 if REAL else 240)
        if a.crop_person:
            person_crops(224 if REAL else 240)
        for k in a.probe.split(","):
            runs["models"][k] = probe(k, df, held, cfg, t0, runs)
            json.dump(runs, open(f"{OUT}/runs_probe.json", "w"), indent=1)
        return print("DONE in", round((time.time() - t0) / 60, 2), "min")
    keys = (a.race or a.models).split(",")
    stores = {store_px(variant(k)[0]) for k in keys}
    assert len(stores) == 1, "models in one run must share a stored size"
    store = stores.pop()
    import timm
    fetch = threading.Thread(target=lambda: [timm.create_model(n, pretrained=True, num_classes=NC)
                                             for n in {variant(k)[0]["timm"] for k in keys}])   # while we decode
    fetch.start()
    runs = dict(cfg=cfg, started=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), torch=torch.__version__,
                timm=timm.__version__, gpus=[torch.cuda.get_device_name(i) for i in range(gpus)], models={})

    if a.race:                                           # one held-out fold per backbone: accuracy against speed
        df, held, runs["prepare"] = prepare(cfg, store)
        fetch.join()
        for i in range(0, len(keys), gpus):
            wait([launch(k, g, ["cv0"]) for g, k in enumerate(keys[i:i + gpus])])
        va, rows = np.load(SHM + "/splits.npz")["cv0_va"], []
        for k in keys:
            res = torch.load(f"{SHM}/out/{k}_cv0.pt", weights_only=True)
            m = report(res["logits"].numpy(), df["y"].values[va])
            rows.append(dict(key=k, model=variant(k)[0]["timm"], held_out_accuracy=m["accuracy"], macro_f1=m["macro_f1"],
                             log_loss=m["log_loss"], fold_seconds=round(res["t_end"] - res["t_start"], 1),
                             images_per_second_at_full_size=res["log"][-1]["images_per_second"]))
            print("RACE", rows[-1], flush=True)
        runs["race_fold0"] = rows
        json.dump(runs, open(f"{OUT}/race.json", "w"), indent=1)
        return print("DONE in", round((time.time() - t0) / 60, 2), "min")

    assert len(keys) == 1, "one model per run (use --race to compare several)"
    key = keys[0]
    cfg.update(variant(key)[1])
    jobs = [f"cv{f}" for f in range(cfg["folds"])] + (["img0"] if cfg["contrast"] else []) + (["final"] if cfg["final"] else [])
    queues = plan(jobs, gpus)
    procs = [launch(key, g, q) for g, q in enumerate(queues) if q]      # they import and start CUDA while we decode
    df, held, runs["prepare"] = prepare(cfg, store)
    runs.update(images=int(len(df)), drivers=int(df["subject"].nunique()))
    wait(procs)
    R = runs["models"][key] = finish(key, df, held, cfg, t0)
    R["queues"], R["total_wall_seconds"] = queues, round(time.time() - t0, 1)
    hd = R["held_out_drivers_pooled"]
    print(f"{key} HELD-OUT DRIVERS: accuracy {hd['accuracy']}  macro-F1 {hd['macro_f1']}  log loss {hd['log_loss']}")
    print(f"{key} TIME: cross-validation {R['time']['cross_validation_wall_seconds']}s "
          f"= {R['time']['times_faster_than_2024']}x faster than the 2024 run; everything {R['total_wall_seconds']}s")
    for src, v in R.get("by_source", {}).items():
        print(f"{key} SOURCE {src}:", v, flush=True)
    if "attentive_vs_distracted" in R:
        print(f"{key} ATTENTIVE/DISTRACTED:", R["attentive_vs_distracted"], "majority share", R["majority_class_share"])
        print(f"{key} PER CLASS:", [(c["cls"], c["recall"], c["precision"], c["support"]) for c in hd["per_class"]])
    if "by_image_split_one_fold_FLAWED" in R:
        print(f"{key} BY-IMAGE (flawed): accuracy {R['by_image_split_one_fold_FLAWED']['accuracy']}")
    if "final" in R:
        print(f"{key} ONNX:", R["final"]["onnx"])
    runs["minutes"] = round((time.time() - t0) / 60, 2)
    json.dump(runs, open(f"{OUT}/runs_{key.partition(':')[0]}.json", "w"), indent=1)
    print("DONE in", runs["minutes"], "min")


if __name__ == "__main__":
    main()

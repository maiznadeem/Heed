# %% [markdown]
# # Distracted driver: an honest retrain (PRIVATE)
#
# The 2024 notebook split its folds by image, so all 26 drivers were in training and in the check.
# This one splits by driver: every score below is on drivers the model never saw.
# Fixed epoch count, last epoch used: the held-out drivers never choose anything.
# Keep this notebook and its outputs private (competition rules).

# %%
CFG = dict(
    models=["b0"],            # "b0" and/or "b3"; one notebook version per model keeps runs short
    smoke=False,              # True: tiny subset, 1 epoch, 2 folds, every stage still runs
    seed=42,
    folds=5,
    epochs=6,
    by_image_contrast=True,   # one fold with the OLD by-image split, same recipe, only to show the inflation
    final_on_all=True,        # train the shipped model on all 26 drivers with the same recipe
    workers=4,
    ema_decay=0.998,          # the weights that are checked and shipped are an average over training
    mix_prob=0.3,             # share of batches that get mixup or cutmix
)
ARCH = {
    "b0": dict(timm="efficientnet_b0", size=224, bs=64, lr=1e-3, drop=0.2, drop_path=0.1),    # small, for live video
    "b3": dict(timm="efficientnet_b3", size=256, bs=32, lr=6e-4, drop=0.3, drop_path=0.2),    # the 2024 backbone
    "cnx": dict(timm="convnext_small.in12k_ft_in1k", size=256, bs=32, lr=2e-4, drop=0.0, drop_path=0.2),  # a current one
}
CLASSES = ["c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8", "c9"]
LABELS = ["Safe driving", "Texting, right hand", "On the phone, right hand", "Texting, left hand",
          "On the phone, left hand", "Operating the radio", "Drinking", "Reaching behind",
          "Hair and makeup", "Talking to passenger"]
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

# %%
import glob, hashlib, json, os, random, subprocess, sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

try:
    import timm
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "timm"])
    import timm
for pkg in ("onnx", "onnxruntime"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])
import onnxruntime as ort
from timm.data import Mixup
from timm.loss import SoftTargetCrossEntropy
from timm.utils import ModelEmaV2

OUT = "/kaggle/working"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
T0 = time.time()
print("torch", torch.__version__, "timm", timm.__version__, "device", DEV,
      torch.cuda.get_device_name(0) if DEV == "cuda" else "")
assert DEV == "cuda" or CFG["smoke"], "No GPU: turn the accelerator on before a full run."

hits = glob.glob("/kaggle/input/**/driver_imgs_list.csv", recursive=True)
assert hits, "Competition data not attached (state-farm-distracted-driver-detection)."
ROOT = os.path.dirname(hits[0])
df = pd.read_csv(hits[0])
df["path"] = ROOT + "/imgs/train/" + df["classname"] + "/" + df["img"]
df["y"] = df["classname"].map({c: i for i, c in enumerate(CLASSES)})
assert os.path.exists(df["path"].iloc[0]), df["path"].iloc[0]
print(len(df), "images,", df["subject"].nunique(), "drivers")

if CFG["smoke"]:
    df = df.groupby("subject", group_keys=False).sample(n=24, random_state=CFG["seed"]).reset_index(drop=True)
    CFG.update(epochs=1, folds=2)
    print("SMOKE:", len(df), "images")


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# %%
class Frames(Dataset):
    def __init__(self, frame, tf):
        self.p, self.y, self.tf = frame["path"].tolist(), frame["y"].tolist(), tf

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        return self.tf(Image.open(self.p[i]).convert("RGB")), self.y[i]


def tfs(size, train):
    # The frame is squashed to a square, as in 2024; the app does the same.
    # No horizontal flip: left-hand and right-hand classes are defined by the camera's side.
    if not train:
        return T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(MEAN, STD)])
    return T.Compose([
        T.Resize((size, size)),
        T.RandomAffine(degrees=8, translate=(0.08, 0.08), scale=(0.85, 1.15)),
        T.RandomPerspective(distortion_scale=0.15, p=0.3),
        T.ColorJitter(0.35, 0.35, 0.35, 0.04),
        T.RandomGrayscale(p=0.05),
        T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.2),
        T.ToTensor(), T.Normalize(MEAN, STD),
        T.RandomErasing(p=0.25, scale=(0.02, 0.12)),
    ])


def loader(frame, size, bs, train):
    return DataLoader(Frames(frame, tfs(size, train)), batch_size=bs * (1 if train else 2), shuffle=train,
                      drop_last=train, num_workers=CFG["workers"], pin_memory=True,
                      persistent_workers=False)


def make(a, pretrained=True, exportable=False):
    return timm.create_model(a["timm"], pretrained=pretrained, num_classes=10, drop_rate=a["drop"],
                             drop_path_rate=a["drop_path"], exportable=exportable)


@torch.no_grad()
def predict(model, frame, a):
    model.eval(); out = []
    for x, _ in loader(frame, a["size"], a["bs"], False):
        with torch.autocast("cuda", enabled=DEV == "cuda"):
            out.append(model(x.to(DEV, non_blocking=True).contiguous(memory_format=torch.channels_last)).float().cpu())
    return torch.cat(out).numpy()


def fit(a, train_df, val_df, tag, seed):
    """Train for a fixed number of epochs. val_df is only watched, never used to choose anything."""
    seed_all(seed)
    model = make(a).to(DEV).to(memory_format=torch.channels_last)
    dl = loader(train_df, a["size"], a["bs"], True)
    opt = torch.optim.AdamW(model.parameters(), lr=a["lr"], weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a["lr"], total_steps=CFG["epochs"] * len(dl), pct_start=0.15)
    scaler = torch.amp.GradScaler("cuda", enabled=DEV == "cuda")
    mix = Mixup(mixup_alpha=0.2, cutmix_alpha=1.0, prob=CFG["mix_prob"], switch_prob=0.5,
                label_smoothing=0.1, num_classes=10)
    crit = SoftTargetCrossEntropy()
    ema = ModelEmaV2(model, decay=CFG["ema_decay"])
    log, logits = [], None
    for ep in range(CFG["epochs"]):
        model.train(); t = time.time(); tot = n = 0
        for x, y in dl:
            x = x.to(DEV, non_blocking=True).contiguous(memory_format=torch.channels_last); y = y.to(DEV)
            x, soft = mix(x, y)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=DEV == "cuda"):
                loss = crit(model(x), soft)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt); scaler.update(); sched.step()   # the schedule is stepped every batch
            ema.update(model)
            tot += loss.item() * len(y); n += len(y)
        row = dict(epoch=ep + 1, train_loss=round(tot / n, 4), seconds=round(time.time() - t))
        if val_df is not None:
            logits = predict(ema.module, val_df, a)
            row["val_acc"] = round(float((logits.argmax(1) == val_df["y"].values).mean()), 4)
        log.append(row); print(tag, row, flush=True)
    return ema.module, logits, log


def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def temperature(logits, y):
    lt = torch.zeros(1, requires_grad=True); z = torch.tensor(logits); t = torch.tensor(y)
    opt = torch.optim.LBFGS([lt], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad(); l = nn.functional.cross_entropy(z / lt.exp(), t); l.backward(); return l
    opt.step(closure)
    return float(lt.exp())


def report(logits, y, temp=1.0):
    p = softmax(logits / temp); pred = p.argmax(1)
    pr, rc, f1, sup = precision_recall_fscore_support(y, pred, labels=list(range(10)), zero_division=0)
    return dict(
        n=int(len(y)), accuracy=round(float(accuracy_score(y, pred)), 4),
        macro_f1=round(float(f1.mean()), 4), log_loss=round(float(log_loss(y, p, labels=list(range(10)))), 4),
        per_class=[dict(cls=CLASSES[i], label=LABELS[i], precision=round(float(pr[i]), 4), recall=round(float(rc[i]), 4),
                        f1=round(float(f1[i]), 4), support=int(sup[i])) for i in range(10)],
        confusion=confusion_matrix(y, pred, labels=list(range(10))).tolist(),  # rows = truth, columns = predicted
    )


class Deploy(nn.Module):
    """Input: float32 NCHW, RGB, 0..255, already resized to size x size. Output: logits."""
    def __init__(self, net):
        super().__init__(); self.net = net
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1) * 255)

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


def export(model, a, name, check_df):
    net = make(a, pretrained=False, exportable=True); net.load_state_dict(model.state_dict())
    dep = Deploy(net).eval().cpu(); path = f"{OUT}/{name}.onnx"
    dummy = torch.rand(1, 3, a["size"], a["size"]) * 255
    kw = dict(input_names=["frames"], output_names=["logits"], opset_version=17,
              dynamic_axes={"frames": {0: "batch"}, "logits": {0: "batch"}})
    try:
        torch.onnx.export(dep, dummy, path, dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(dep, dummy, path, **kw)
    # parity on real frames, through the app's own preprocessing (resize, RGB, 0..255)
    xs = np.stack([np.asarray(Image.open(p).convert("RGB").resize((a["size"], a["size"]), Image.BILINEAR),
                              dtype=np.float32).transpose(2, 0, 1) for p in check_df["path"]])
    got = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(None, {"frames": xs})[0]
    with torch.no_grad():
        ref = dep(torch.tensor(xs)).numpy()
    return dict(file=os.path.basename(path), bytes=os.path.getsize(path),
                sha256=hashlib.sha256(open(path, "rb").read()).hexdigest(),
                onnx_vs_torch_max_abs_diff=float(np.abs(got - ref).max()),
                check_accuracy_on_seen_frames=float((got.argmax(1) == check_df["y"].values).mean()))


# %%
runs = dict(cfg=CFG, started=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), torch=torch.__version__,
            timm=timm.__version__, gpu=torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu",
            images=int(len(df)), drivers=int(df["subject"].nunique()), models={})


def save_runs():
    runs["minutes"] = round((time.time() - T0) / 60, 1)
    json.dump(runs, open(f"{OUT}/runs.json", "w"), indent=1)


for key in CFG["models"]:
    a = ARCH[key]; R = runs["models"][key] = dict(arch=a, folds=[])
    sgkf = StratifiedGroupKFold(n_splits=CFG["folds"], shuffle=True, random_state=CFG["seed"])
    oof = np.zeros((len(df), 10), dtype=np.float32); fold_of = np.full(len(df), -1)
    for f, (tr, va) in enumerate(sgkf.split(df, df["y"], groups=df["subject"])):
        held = sorted(df["subject"].iloc[va].unique())
        assert not set(held) & set(df["subject"].iloc[tr]), "driver leak"
        _, logits, log = fit(a, df.iloc[tr], df.iloc[va], f"{key} fold{f}", CFG["seed"] + f)
        oof[va] = logits; fold_of[va] = f
        m = report(logits, df["y"].values[va])
        R["folds"].append(dict(fold=f, held_out_drivers=held, n_train=int(len(tr)), n_val=int(len(va)),
                               accuracy=m["accuracy"], macro_f1=m["macro_f1"], log_loss=m["log_loss"], epochs=log))
        save_runs()
    y = df["y"].values
    R["temperature"] = round(temperature(oof, y), 4)
    R["held_out_drivers_pooled"] = report(oof, y)
    R["held_out_drivers_pooled_calibrated_log_loss"] = report(oof, y, R["temperature"])["log_loss"]
    pred = oof.argmax(1)
    R["per_driver_accuracy"] = {s: round(float((pred[g.index] == g["y"].values).mean()), 4)
                                for s, g in df.reset_index(drop=True).groupby("subject")}
    o = df[["subject", "classname", "img"]].copy(); o["fold"] = fold_of
    for i, c in enumerate(CLASSES):
        o["logit_" + c] = oof[:, i]
    o.to_csv(f"{OUT}/oof_{key}.csv", index=False)
    print(key, "HELD-OUT DRIVERS:", {k: R["held_out_drivers_pooled"][k] for k in ("accuracy", "macro_f1", "log_loss")})
    save_runs()

    if CFG["by_image_contrast"]:
        # The 2024 split: StratifiedKFold on `subject`, so every driver is on both sides. One fold is enough.
        tr, va = next(StratifiedKFold(n_splits=CFG["folds"], shuffle=True, random_state=CFG["seed"]).split(df, df["subject"]))
        _, logits, log = fit(a, df.iloc[tr], df.iloc[va], f"{key} BY-IMAGE", CFG["seed"])
        m = report(logits, y[va])
        R["by_image_split_one_fold_FLAWED"] = dict(accuracy=m["accuracy"], macro_f1=m["macro_f1"], log_loss=m["log_loss"],
                                                   n_val=int(len(va)), epochs=log,
                                                   note="same recipe, drivers shared between train and check")
        print(key, "BY-IMAGE (flawed):", m["accuracy"]); save_runs()

    if CFG["final_on_all"]:
        model, _, log = fit(a, df, None, f"{key} FINAL", CFG["seed"] + 100)
        torch.save(model.state_dict(), f"{OUT}/{key}_final.pth")
        R["final"] = dict(trained_on="all drivers, same recipe, no check possible", epochs=log,
                          onnx=export(model, a, f"driver_{key}", df.sample(64, random_state=0)))
        json.dump(dict(model=a["timm"], file=f"driver_{key}.onnx", input_name="frames", output_name="logits",
                       input="float32 NCHW RGB 0..255, frame squashed to size x size (bilinear)", size=a["size"],
                       classes=CLASSES, labels=LABELS, temperature=R["temperature"],
                       held_out_driver_accuracy=R["held_out_drivers_pooled"]["accuracy"]),
                  open(f"{OUT}/driver_{key}.json", "w"), indent=1)
        print(key, "ONNX:", R["final"]["onnx"]); save_runs()

save_runs()
print("DONE in", runs["minutes"], "min")

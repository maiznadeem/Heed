"""python -m ddd.measure --labels <json> --sessions <dir with session folders> --out <dir>

Scores recorded sessions against labelled footage. The labels file has the shape of footage/sources.json:
{"clips": [{"file": "<video file name>", "segments": [{"start_s", "end_s", "class": "<class id>", "note"}]}]}
where a class id is one of the model's `classes` from the sessions' recorded model JSON ("c0".."c9" for the State Farm
models, e.g. "phone" for others); segments with any other class, e.g. "none", are not scored. A session belongs to a clip when its source file name
equals the clip's file; with several sessions of one clip the newest is used. A frame is inside a segment when its
position in the clip, src_frame / fps, is in [start_s, end_s). A session recorded with --loop is scored on its first
pass only (up to the first frame whose src_frame goes back); the frames left out are counted in the report. A still (its
session's source has still_frames) is scored on its last row only: the decision once the smoother's hold has run.

Per true class: frames, raw top-1 hits (argmax of the unsmoothed probabilities) and shown hits (the smoothed, held state
on screen), with "Not sure" counted separately. When the model has an `alert_threshold`, also alert precision and recall
(any distracted class shown on a frame whose true class is distracted). Writes measure.json and measure.md.
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

from .model import STATE_FARM, alert_threshold, class_info
from .smoothing import DISTRACTED

NOT_SURE = -1


def class_index(c: str, classes: list[str]) -> int | None:
    """A segment's class id -> its index in the model's class list ("c0".."c9" for the State Farm models, ids such as
    "phone" for others). A "c<k>" label is never mapped onto another model's k-th class: the meanings differ."""
    return classes.index(c) if c in classes else None


def find_sessions(root: Path) -> dict[str, Path]:
    """clip file name -> newest session folder whose source is that file."""
    found: dict[str, Path] = {}
    for d in sorted(p for p in Path(root).iterdir() if (p / "session.json").exists() and (p / "frames.jsonl").exists()):
        src = json.loads((d / "session.json").read_text(encoding="utf-8"))["source"]
        if src.get("kind") == "file":
            found[Path(src["path"]).name] = d    # sorted by name = by start time, so the newest wins
    return found


def measure(labels: dict, sessions_root: Path) -> dict:
    by_clip = find_sessions(sessions_root)
    todo, missing, models = [], [], {}
    for clip in labels["clips"]:
        if not clip.get("segments"):
            continue
        d = by_clip.get(clip["file"])
        if d is None:
            missing.append(clip)
            continue
        session = json.loads((d / "session.json").read_text(encoding="utf-8"))
        models[session["model_sha256"]] = session["model"]
        todo.append((clip, d, session))
    if len(models) > 1:
        raise SystemExit(f"sessions come from {len(models)} different models; measure one model at a time")
    meta = next(iter(models.values()), {})
    info = class_info(meta) if meta.get("labels") else {"classes": list(STATE_FARM), "labels": [None] * 10}
    classes, N = info["classes"], len(info["classes"])

    frames = [0] * N
    raw_cm = [[0] * N for _ in range(N)]           # true x raw top-1
    shown_cm = [[0] * (N + 1) for _ in range(N)]   # true x shown, last column = Not sure
    seconds, clips_with = [0.0] * N, [set() for _ in range(N)]
    used = []

    for clip, d, session in todo:
        segs = [(s, class_index(s["class"], classes)) for s in clip["segments"]]
        segs = [(s, c) for s, c in segs if c is not None]
        if not segs:
            continue
        fps = session["source"]["fps"]
        rows = [json.loads(l) for l in (d / "frames.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        # a session recorded with --loop starts src_frame at 0 again on every pass: only the first pass is scored
        cut = next((k for k in range(1, len(rows)) if rows[k]["src_frame"] < rows[k - 1]["src_frame"]), len(rows))
        rows, looped = rows[:cut], len(rows) - cut
        if session["source"].get("still_frames"):     # a still: fed again for the smoother's hold, its last row is its decision
            rows, looped = rows[-1:], 0
        n_used = 0
        for s, c in segs:
            seconds[c] += s["end_s"] - s["start_s"]
            clips_with[c].add(clip["file"])
            for r in rows:
                if s["start_s"] <= r["src_frame"] / fps < s["end_s"]:
                    raw = max(range(N), key=lambda k: r["probs_raw"][k])
                    frames[c] += 1
                    raw_cm[c][raw] += 1
                    shown_cm[c][N if r["shown"] == NOT_SURE else r["shown"]] += 1
                    n_used += 1
        used.append({"clip": clip["file"], "session": d.name, "frames_scored": n_used, "crop": session.get("crop"),
                     "frames_after_first_pass": looped})
    missing = [c["file"] for c in missing if any(class_index(s["class"], classes) is not None for s in c["segments"])]

    def ratio(a, b):
        return round(a / b, 4) if b else None

    per_class = []
    for c in range(N):
        raw_pred = sum(raw_cm[t][c] for t in range(N))
        shown_pred = sum(shown_cm[t][c] for t in range(N))
        per_class.append({
            "class": classes[c], "label": info["labels"][c], "footage": frames[c] > 0,
            "frames": frames[c], "seconds": round(seconds[c], 2), "clips": len(clips_with[c]),
            "raw_hits": raw_cm[c][c], "shown_hits": shown_cm[c][c], "shown_not_sure": shown_cm[c][N],
            "raw_predicted": raw_pred, "shown_predicted": shown_pred,
            # no footage of a class: every rate is None ("no footage"), never 0; how often it was predicted is kept
            "raw_recall": ratio(raw_cm[c][c], frames[c]), "shown_recall": ratio(shown_cm[c][c], frames[c]),
            "raw_precision": ratio(raw_cm[c][c], raw_pred) if frames[c] else None,
            "shown_precision": ratio(shown_cm[c][c], shown_pred) if frames[c] else None,
        })
    total = sum(frames)
    return {
        "created": datetime.now().isoformat(timespec="seconds"),
        "model": meta.get("model"), "model_sha256": next(iter(models), None), "standin": bool(meta.get("standin")),
        "clips": used, "clips_without_session": missing,
        "frames_scored": total, "frames_after_first_pass": sum(u["frames_after_first_pass"] for u in used),
        "raw_accuracy": ratio(sum(raw_cm[c][c] for c in range(N)), total),
        "shown_accuracy": ratio(sum(shown_cm[c][c] for c in range(N)), total),
        "shown_not_sure_rate": ratio(sum(shown_cm[c][N] for c in range(N)), total),
        "per_class": per_class, "raw_confusion": raw_cm, "shown_confusion": shown_cm,
        "alerts": alerts(shown_cm, info, alert_threshold(meta)) if meta.get("labels") else None,
    }


def alerts(shown_cm: list[list[int]], info: dict, threshold: float | None) -> dict | None:
    """Alert-mode numbers from the shown confusion (None when the model has no alert_threshold). An alert is a frame
    shown as a distracted class (tone phone/warn), whichever one; a truly distracted frame has a distracted true class.
    precision = alerts on truly distracted frames / alerts; recall = those / truly distracted frames.
    Per true class: the share of its frames shown as any distracted class (recall for distracted classes, the false
    alert rate for the others)."""
    if threshold is None:
        return None
    dis = [k for k, t in enumerate(info["tones"]) if t in DISTRACTED]
    shown_dis = [sum(row[k] for k in dis) for row in shown_cm]
    n_alerts, hits = sum(shown_dis), sum(shown_dis[t] for t in dis)
    truly = sum(sum(shown_cm[t]) for t in dis)
    ratio = lambda a, b: round(a / b, 4) if b else None
    return {"threshold": threshold, "alerts": n_alerts, "alerts_correct": hits, "distracted_frames": truly,
            "precision": ratio(hits, n_alerts), "recall": ratio(hits, truly),
            "per_true_class": [{"class": info["classes"][t], "distracted": t in dis, "frames": sum(row),
                                "shown_distracted": shown_dis[t], "rate": ratio(shown_dis[t], sum(row))}
                               for t, row in enumerate(shown_cm)]}


def to_markdown(m: dict) -> str:
    f = lambda v: "n/a" if v is None else f"{v:.2f}"
    L = [f"# Measurement: {m['model']}", ""]
    if m["standin"]:
        L += ["**Stand-in model with random weights: these numbers are meaningless. They only prove the plumbing.**", ""]
    L += [f"Model sha256 `{m['model_sha256']}`. Created {m['created']}.", "",
          f"Frames scored: {m['frames_scored']} from {len(m['clips'])} clips. "
          f"Accuracy raw top-1 {f(m['raw_accuracy'])}, shown {f(m['shown_accuracy'])}; shown 'Not sure' {f(m['shown_not_sure_rate'])}.",
          "", "Recall = hits / frames of that true class. Precision = hits / frames predicted as that class (inside labelled "
          "segments only). Shown = the smoothed, held state on screen; a shown 'Not sure' is a miss for recall and is "
          "counted in its own column.", "",
          "| class | label | footage s | clips | frames | raw recall | raw precision | shown recall | shown precision | shown Not sure |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for c in m["per_class"]:
        if not c["footage"]:
            note = f"n/a ({c['shown_predicted']} shown / {c['raw_predicted']} raw frames predicted it, all wrong)" \
                if c["shown_predicted"] or c["raw_predicted"] else "n/a"
            L.append(f"| {c['class']} | {c['label']} | no footage | no footage | no footage | no footage | "
                     f"{note} | no footage | n/a | no footage |")
        else:
            L.append(f"| {c['class']} | {c['label']} | {c['seconds']:.1f} | {c['clips']} | {c['frames']} | {f(c['raw_recall'])} | "
                     f"{f(c['raw_precision'])} | {f(c['shown_recall'])} | {f(c['shown_precision'])} | {c['shown_not_sure']} |")
    ids = [c["class"] for c in m["per_class"]]
    N = len(ids)
    for title, cm, extra in (("Shown state", m["shown_confusion"], True), ("Raw top-1", m["raw_confusion"], False)):
        L += ["", f"## Confusion, {title.lower()} (rows: true class, columns: {title.lower()}; frames)", "",
              "| true \\ predicted | " + " | ".join(ids) + (" | Not sure |" if extra else " |"),
              "|---" * (N + 1 + extra) + "|"]
        for t in range(N):
            cells = " | ".join(str(v) for v in cm[t]) if m["per_class"][t]["footage"] else " | ".join(["-"] * (N + extra))
            L.append(f"| {ids[t]}{'' if m['per_class'][t]['footage'] else ' (no footage)'} | {cells} |")
    if a := m.get("alerts"):
        L += ["", f"## Alerts (alert_threshold {a['threshold']})", "",
              f"Alerts (frames shown as any distracted class): {a['alerts']}, of which on truly distracted frames "
              f"{a['alerts_correct']}: precision {f(a['precision'])}. Truly distracted frames: {a['distracted_frames']}, "
              f"recall {f(a['recall'])}.", "",
              "| true class | distracted | frames | shown distracted | share |", "|---|---|---|---|---|"]
        L += [f"| {r['class']} | {'yes' if r['distracted'] else 'no'} | {r['frames']} | {r['shown_distracted']} | "
              f"{f(r['rate'])} |" for r in a["per_true_class"] if r["frames"]]
    L += ["", "## Clips", ""] + [f"- {u['clip']}: session `{u['session']}`, {u['frames_scored']} frames scored, crop "
                                  f"{(u['crop'] or {}).get('mode', 'none (pre-crop session)')}"
                                  + (f", {u['frames_after_first_pass']} frames after the first pass not scored (--loop)"
                                     if u.get("frames_after_first_pass") else "") for u in m["clips"]]
    if m.get("frames_after_first_pass"):
        L += ["", f"Only the first pass of a looped session is scored: {m['frames_after_first_pass']} recorded frames "
                  "after a rewind were left out, so no frame counts twice."]
    if m["clips_without_session"]:
        L += ["", "Labelled clips with no session (not scored): " + ", ".join(m["clips_without_session"])]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m ddd.measure", description=__doc__.splitlines()[0])
    ap.add_argument("--labels", required=True, type=Path)
    ap.add_argument("--sessions", required=True, type=Path, help="folder holding session folders")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    m = measure(json.loads(a.labels.read_text(encoding="utf-8")), a.sessions)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "measure.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    (a.out / "measure.md").write_text(to_markdown(m), encoding="utf-8")
    print(to_markdown(m))


if __name__ == "__main__":
    main()

"""Проверки уровней: формат результата, санитарные проверки и метрики.

Проверка не говорит, как решать, — только «результат в нужном формате и выглядит разумно».
✓ — всё в порядке, ⚠ — посмотри внимательнее (баллы не снимаются автоматически), ✗ — формат не тот
или файла нет. Метрики считаются функциями coach_hw.metrics — у всех одинаково.

    from coach_hw.checks import check_level1, check_all
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import contract
from .data import DATA, STROKE_TYPES, clip_info, load_split, load_strokes
from .keypoints import FLIP, KP
from .metrics import detection_ap50, event_prf, load_yolo_labels, pose_jitter, stroke_cls_report


class _Log:
    def __init__(self, title):
        self.title, self.status = title, "✓"
        print(f"── {title} " + "─" * max(0, 60 - len(title)))

    def ok(self, msg):
        print("  ✓", msg)

    def warn(self, msg):
        print("  ⚠", msg)
        if self.status == "✓":
            self.status = "⚠"

    def fail(self, msg):
        print("  ✗", msg)
        self.status = "✗"

    def done(self, table=None):
        if table is not None and len(table):
            try:
                from IPython.display import display
                display(table.round(3))
            except ImportError:
                print(table.round(3).to_string())
        print(f"  итог: {self.status}\n")
        return {"status": self.status, "table": table}


def _out():
    return contract.OUT


def _iou(a, b):
    x1, y1 = np.maximum(a[:, 0], b[:, 0]), np.maximum(a[:, 1], b[:, 1])
    x2, y2 = np.minimum(a[:, 2], b[:, 2]), np.minimum(a[:, 3], b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ar = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])  # noqa: E731
    return inter / np.maximum(ar(a) + ar(b) - inter, 1e-9)


def _video_info(p: Path):
    cap = cv2.VideoCapture(str(p))
    n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS) or 30
    cap.release()
    return n, fps


def _variants(folder: Path, pattern: str):
    """{вариант: путь} по шаблону с {v}: '' — без суффикса."""
    rx = re.compile("^" + re.escape(pattern).replace(r"\{v\}", "(?:_(.+))?") + "$")
    out = {}
    for p in sorted(folder.glob("*")):
        m = rx.match(p.name)
        if m:
            out[m.group(1) or ""] = p
    return out


# ---------------- уровень 1 ----------------

def check_level1():
    log = _Log("Уровень 1. Игрок")
    test = load_split()["test"]
    # osaka_1 (train) — по желанию: на нём удобно отлаживать выбор игрока
    clips = test + ["osaka_1"]
    rows = []
    for clip in clips:
        p = _out() / "L1" / f"{clip}_player.csv"
        if not p.exists():
            if clip in test:
                log.fail(f"{clip}: нет {p.name}")
            continue
        df = pd.read_csv(p)
        if not {"frame", "x1", "y1", "x2", "y2"} <= set(df.columns):
            log.fail(f"{clip}: нужны колонки frame, x1, y1, x2, y2")
            continue
        n = clip_info(clip)["n_frames"]
        if df.frame.duplicated().any():
            log.fail(f"{clip}: несколько строк на один кадр — игрок должен быть один")
        if (df.frame < 0).any() or (df.frame >= n).any():
            log.fail(f"{clip}: номера кадров вне 0..{n - 1}")
        if ((df.x2 <= df.x1) | (df.y2 <= df.y1)).any():
            log.fail(f"{clip}: есть рамки с x2 ≤ x1 или y2 ≤ y1")
        cov = df.frame.nunique() / n
        ref = pd.read_csv(DATA / "fallback" / f"{clip}_player.csv")
        m = df.drop_duplicates("frame").merge(ref, on="frame", suffixes=("", "_r"))
        agree = float((_iou(m[["x1", "y1", "x2", "y2"]].to_numpy(),
                            m[["x1_r", "y1_r", "x2_r", "y2_r"]].to_numpy()) > 0.5).mean()) if len(m) else 0.0
        if agree < 0.7:
            log.warn(f"{clip}: рамка совпадает с опорным треком игрока только в {agree:.0%} кадров — "
                     "возможно, выбран не тот человек (посмотри глазами)")
        rows.append({"clip": clip, "доля кадров с игроком": cov, "совпадение с опорным треком": agree})
    mask = _out() / "L1" / "mask.mp4"
    if mask.exists() and _video_info(mask)[0] > 0:
        log.ok(f"видео с маской: {_video_info(mask)[0]} кадров")
    else:
        log.fail("нет output/L1/mask.mp4 (видео с маской игрока и ракетки)")
    t = pd.DataFrame(rows)
    if len(t):
        log.ok(f"средняя доля кадров с игроком на test: {t[t['clip'].isin(test)]['доля кадров с игроком'].mean():.3f}")
    return log.done(t)


# ---------------- уровень 2 ----------------

def _torso(k):
    sh = k[:, [KP["l_shoulder"], KP["r_shoulder"]], :2].mean(1)
    hp = k[:, [KP["l_hip"], KP["r_hip"]], :2].mean(1)
    return np.linalg.norm(sh - hp, axis=1)


def _pose_distance(k, ref, conf_thr=0.3):
    """Средняя дистанция до опорной позы в длинах торса: прямо и с переставленными лево/право."""
    idx = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
    ok = (k[:, idx, 2] > conf_thr) & (ref[:, idx, 2] > conf_thr)
    L = np.maximum(_torso(ref), 1)[:, None]
    d = np.linalg.norm(k[:, idx, :2] - ref[:, idx, :2], axis=-1) / L
    kf = k[:, FLIP]
    df = np.linalg.norm(kf[:, idx, :2] - ref[:, idx, :2], axis=-1) / L
    if not ok.any():
        return np.nan, np.nan
    return float(np.median(d[ok])), float(np.median(df[ok]))


def check_level2():
    log = _Log("Уровень 2. 2D-поза")
    rows = []
    for clip in load_split()["test"]:
        vs = _variants(_out() / "L2", f"{clip}_poses{{v}}.npy")
        if "" not in vs:
            log.fail(f"{clip}: нет итоговой позы {clip}_poses.npy")
        n = clip_info(clip)["n_frames"]
        ref = np.load(DATA / "fallback" / f"{clip}_poses.npy")
        for v, p in vs.items():
            k = np.load(p)
            name = v or "итоговая"
            if k.shape != (n, 17, 3):
                log.fail(f"{clip} [{name}]: форма {k.shape}, нужна ({n}, 17, 3)")
                continue
            c = k[..., 2]
            if c.min() < 0 or c.max() > 1:
                log.fail(f"{clip} [{name}]: уверенность вне 0..1")
            d, d_flip = _pose_distance(k, ref)
            if np.isfinite(d) and d_flip < d * 0.7:
                log.warn(f"{clip} [{name}]: с переставленными лево/право поза ближе к опорной — проверь порядок точек")
            elif np.isfinite(d) and d > 0.5:
                log.warn(f"{clip} [{name}]: точки в среднем в {d:.1f} торса от опорной позы — "
                         "порядок точек не COCO-17 или поза другого человека?")
            rows.append({"clip": clip, "вариант": name, "jitter": pose_jitter(k),
                         "кадров с позой": float((c.max(1) > 0.3).mean()), "отличие от опорной, торсов": d})
    t = pd.DataFrame(rows)
    if len(t):
        n_var = t[t["вариант"] != "итоговая"]["вариант"].nunique()
        if n_var < 2:
            log.warn(f"сохранено вариантов для сравнения: {n_var}. Нужно сравнить две модели, до и после сглаживания "
                     "(save_poses(clip, kps, variant='...'))")
        t = t.pivot_table(index="вариант", values=["jitter", "кадров с позой", "отличие от опорной, торсов"], aggfunc="mean")
    return log.done(t)


# ---------------- уровень 3 ----------------

def check_level3():
    log = _Log("Уровень 3. Ракетка и мяч")
    gts = load_yolo_labels(DATA / "objects_test")
    vs = _variants(_out() / "L3", "pred{v}.json")
    rows = []
    for v, p in vs.items():
        preds = json.loads(p.read_text())
        unknown = set(preds) - set(gts)
        if unknown:
            log.fail(f"[{v}]: картинки не из objects_test: {sorted(unknown)[:3]}")
        if not any(preds.values()):
            log.warn(f"[{v}]: ни одной рамки")
        bad = [b for bs in preds.values() for b in bs if len(b) != 6 or int(b[4]) not in (0, 1)]
        if bad:
            log.fail(f"[{v}]: рамка должна быть [x1, y1, x2, y2, cls, score], cls 0 или 1; пример: {bad[0]}")
            continue
        r = detection_ap50(preds, gts)
        rows.append({"вариант": v, "AP50 ракетка": r["per_class"][0], "AP50 мяч": r["per_class"][1], "mAP50": r["mAP50"]})
    if len(rows) < 2:
        log.fail("нужны минимум два варианта: до и после дообучения (save_detections(preds, 'base'), ... 'finetuned')")
    tf = _out() / "L3" / "train_frames.txt"
    if not tf.exists():
        log.fail("нет train_frames.txt со списком размеченных кадров")
    else:
        names = [s.strip() for s in tf.read_text().split("\n") if s.strip()]
        clips = {n.rsplit("_", 1)[0] for n in names}
        leak = clips & set(load_split()["test"])
        if leak:
            log.fail(f"в обучении кадры test-клипов: {sorted(leak)} — так нельзя")
        (log.ok if len(names) >= 150 else log.fail)(f"размечено кадров: {len(names)} (нужно ≥ 150)")
    log.ok(f"в objects_test {sum(len(v) for v in gts.values())} объектов; мячей всего "
           f"{sum(b[4] == 1 for v in gts.values() for b in v)} — AP мяча шумная")
    return log.done(pd.DataFrame(rows))


# ---------------- уровень 4 ----------------

def check_level4():
    log = _Log("Уровень 4. Удары и фазы")
    gt = load_strokes()
    test = load_split()["test"]
    variants = set()
    for clip in test:
        variants |= set(_variants(_out() / "L4", f"{clip}_strokes{{v}}.json"))
    if "" not in variants:
        log.fail("нет итоговых {clip}_strokes.json")
    rows = []
    for v in sorted(variants):
        tot = {"tp": 0, "fp": 0, "fn": 0}
        n_phase = n_bad = n_all = 0
        for clip in test:
            p = _out() / "L4" / f"{clip}_strokes{'_' + v if v else ''}.json"
            if not p.exists():
                log.fail(f"[{v or 'итоговый'}] нет файла для {clip}")
                continue
            st = json.loads(p.read_text())
            r = event_prf([s["contact"] for s in st], [s["contact"] for s in gt[clip]], tol=3)
            rows.append({"вариант": v or "итоговый", "clip": clip, "P": r["precision"], "R": r["recall"], "F1": r["f1"]})
            for k in tot:
                tot[k] += r[k]
            for s in st:
                n_all += 1
                if {"start", "backswing_end", "end"} <= set(s):
                    n_phase += 1
                    n_bad += not (s["start"] < s["backswing_end"] <= s["contact"] < s["end"])
        P = tot["tp"] / max(tot["tp"] + tot["fp"], 1)
        R = tot["tp"] / max(tot["tp"] + tot["fn"], 1)
        rows.append({"вариант": v or "итоговый", "clip": "ВСЕГО", "P": P, "R": R, "F1": 2 * P * R / max(P + R, 1e-9)})
        if not v:
            if n_phase < n_all:
                log.warn(f"фазы заполнены у {n_phase} из {n_all} ударов итогового варианта")
            if n_bad:
                log.fail(f"у {n_bad} ударов порядок фаз нарушен (нужно start < backswing_end ≤ contact < end)")
    if len(variants) < 2:
        log.warn("сохранён один вариант — покажи первую версию и улучшение (save_strokes(clip, s, variant='v1'))")
    return log.done(pd.DataFrame(rows))


# ---------------- уровень 5 ----------------

def check_level5():
    log = _Log("Уровень 5. Тип удара")
    gt = load_strokes()
    vs = _variants(_out() / "L5", "test_pred{v}.json")
    if "" not in vs:
        log.fail("нет итогового test_pred.json")
    rows = []
    for v, p in vs.items():
        pred = json.loads(p.read_text())
        P, G, missing = [], [], 0
        for clip in load_split()["test"]:
            for s in gt[clip]:
                if s["type"] not in STROKE_TYPES:
                    continue
                t = pred.get(clip, {}).get(str(s["contact"]))
                missing += t is None
                P.append(t or "нет ответа"); G.append(s["type"])
        if missing:
            log.warn(f"[{v or 'итоговый'}]: нет предсказания для {missing} из {len(G)} ударов (считаются ошибкой)")
        r = stroke_cls_report(P, G)
        rows.append({"вариант": v or "итоговый", "accuracy": r["accuracy"], "macro-F1": r["macro_f1"],
                     **{f"F1 {c}": r["per_class"].get(c, np.nan) for c in STROKE_TYPES}})
        if not v:
            print("  матрица ошибок итогового варианта (строки — разметка):")
            print(pd.crosstab(pd.Series(G, name="разметка"), pd.Series(P, name="ответ")).to_string())
    if len(vs) < 2:
        log.warn("сохранён один вариант — покажи эффект борьбы с разницей ракурсов (до/после)")
    return log.done(pd.DataFrame(rows))


# ---------------- уровень 6 ----------------

def check_level6():
    log = _Log("Уровень 6. Отчёт: видео о работе пайплайна")
    p = _out() / "L6" / "passport.json"
    try:
        json.loads(p.read_text())
        log.ok("паспорт удара читается как JSON")
    except (OSError, ValueError):
        log.fail("нет или не читается output/L6/passport.json")
    r = _out() / "L6" / "report.txt"
    if r.exists() and len(r.read_text().strip()) > 100:
        log.ok(f"разбор техники: {len(r.read_text())} символов")
    else:
        log.fail("нет output/L6/report.txt (или он пустой)")
    f = _out() / "final.mp4"
    if f.exists():
        n, fps = _video_info(f)
        dur = n / fps
        (log.ok if 0 < dur <= 120 else log.fail)(f"итоговое видео: {dur:.0f} с (нужно ≤ 120)")
    else:
        log.fail("нет output/final.mp4")
    return log.done()


def check_all():
    """Сводка по всем уровням — удобно запустить перед сдачей."""
    res = {}
    for key, fn in (("L1", check_level1), ("L2", check_level2), ("L3", check_level3), ("L4", check_level4),
                    ("L5", check_level5), ("L6", check_level6)):
        try:
            res[key] = fn()["status"]
        except Exception as e:  # noqa: BLE001
            print(f"  ✗ проверка упала: {type(e).__name__}: {e}\n")
            res[key] = "✗"
    print("СВОДКА:", "  ".join(f"{k} {s}" for k, s in res.items()))
    return res

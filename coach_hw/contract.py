"""Формат обмена между уровнями.

Каждый уровень сохраняет результат в output/L<n>/ в фиксированном формате. Следующий уровень
читает его через load_input(). Если уровень не получился, load_input(..., fallback=True) отдаёт
запасной вход из data/ — и работа идёт дальше. Проверки (coach_hw.checks) читают эти же файлы.

| Уровень | Файл                                   | Формат |
|---|---|---|
| 1 | output/L1/{clip}_player.csv            | колонки frame, x1, y1, x2, y2 — рамка игрока, не больше строки на кадр |
| 1 | output/L1/mask.mp4                     | видео с маской игрока и ракетки |
| 2 | output/L2/{clip}_poses[_вариант].npy   | (T, 17, 3), порядок точек — coach_hw.keypoints; без суффикса — итоговая поза |
| 3 | output/L3/pred_<вариант>.json          | {картинка objects_test: [[x1, y1, x2, y2, cls, score], ...]}, cls: 0 ракетка, 1 мяч |
| 3 | output/L3/train_frames.txt             | твои размеченные кадры, по строке "{clip}_{кадр}" |
| 4 | output/L4/{clip}_strokes[_вариант].json| [{"start", "backswing_end", "contact", "end"}, ...] — номера кадров |
| 5 | output/L5/test_pred[_вариант].json     | {clip: {"<кадр контакта из разметки>": тип}} |
| 6 | output/L6/passport.json, report.txt; output/final.mp4 | паспорт удара, разбор техники, итоговое видео ≤ 2 мин |
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import DATA, ROOT, clip_info, load_strokes

OUT = ROOT / "output"


def set_output_dir(path) -> Path:
    """Сменить папку результатов (например, на Google Drive, чтобы не потерять при перезапуске)."""
    global OUT
    OUT = Path(path)
    return OUT


def out_path(level, name: str) -> Path:
    """output/L<level>/<name>."""
    p = OUT / f"L{level}" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _sfx(variant: str) -> str:
    return f"_{variant}" if variant else ""


# ---------- сохранение ----------

def save_player(clip: str, player: pd.DataFrame) -> Path:
    cols = ["frame", "x1", "y1", "x2", "y2"]
    miss = [c for c in cols if c not in player.columns]
    if miss:
        raise ValueError(f"нет колонок {miss}")
    p = out_path(1, f"{clip}_player.csv")
    player[cols].sort_values("frame").to_csv(p, index=False)
    return p


def save_poses(clip: str, kps: np.ndarray, variant: str = "") -> Path:
    """variant="" — итоговая поза (её читают следующие уровни); другие имена — для сравнения,
    например "modelA_raw", "modelA_smooth"."""
    kps = np.asarray(kps, np.float32)
    if kps.ndim != 3 or kps.shape[1:] != (17, 3):
        raise ValueError(f"нужна форма (T, 17, 3), а не {kps.shape}")
    p = out_path(2, f"{clip}_poses{_sfx(variant)}.npy")
    np.save(p, kps)
    return p


def save_detections(preds: dict, variant: str) -> Path:
    """preds: {имя картинки objects_test: [(x1, y1, x2, y2, cls, score), ...]}; variant, например "base", "finetuned"."""
    clean = {k: [[float(v) for v in b[:4]] + [int(b[4]), float(b[5])] for b in boxes] for k, boxes in preds.items()}
    p = out_path(3, f"pred_{variant}.json")
    p.write_text(json.dumps(clean))
    return p


def save_train_frames(names) -> Path:
    """Имена размеченных тобой кадров, "{clip}_{кадр}" — для проверки, что test-клипы не попали в обучение."""
    p = out_path(3, "train_frames.txt")
    p.write_text("\n".join(map(str, names)) + "\n")
    return p


def save_strokes(clip: str, strokes: list[dict], variant: str = "") -> Path:
    """strokes: [{"start", "backswing_end", "contact", "end"}, ...]. Фазы можно не заполнять в первой версии,
    обязателен только contact."""
    rows = [{k: int(v) for k, v in s.items() if k in ("start", "backswing_end", "contact", "end")} for s in strokes]
    if any("contact" not in r for r in rows):
        raise ValueError("у каждого удара должен быть contact")
    p = out_path(4, f"{clip}_strokes{_sfx(variant)}.json")
    p.write_text(json.dumps(sorted(rows, key=lambda r: r["contact"]), indent=1))
    return p


def save_stroke_types(pred: dict, variant: str = "") -> Path:
    """pred: {clip: {кадр контакта из разметки: тип}} — классификация размеченных test-ударов."""
    clean = {c: {str(int(k)): str(v) for k, v in d.items()} for c, d in pred.items()}
    p = out_path(5, f"test_pred{_sfx(variant)}.json")
    p.write_text(json.dumps(clean, indent=1))
    return p


# ---------- чтение: свой результат или запасной вход ----------

def load_input(kind: str, clip: str, fallback: bool = False, variant: str = ""):
    """Вход для следующего уровня.

    kind: "player" (DataFrame), "poses" ((T, 17, 3)), "strokes" (список ударов), "types" ({кадр: тип}).
    fallback=True — запасной вход из data/ вместо твоего результата. Использовал — напиши об этом в выводе.
    Запасные "strokes" и "types" — это разметка, они есть только для test-клипов и federer_serve.
    """
    if fallback:
        if kind == "player":
            return pd.read_csv(DATA / "fallback" / f"{clip}_player.csv")[["frame", "x1", "y1", "x2", "y2"]]
        if kind == "poses":
            return np.load(DATA / "fallback" / f"{clip}_poses.npy")
        gt = load_strokes()
        if clip not in gt:
            raise KeyError(f"запасных ударов для {clip} нет — они есть для {sorted(gt)}")
        if kind == "strokes":
            return [{"start": s["approx_start"], "contact": s["contact"], "end": s["approx_end"]} for s in gt[clip]]
        if kind == "types":
            return {s["contact"]: s["type"] for s in gt[clip]}
        raise ValueError(kind)

    files = {"player": OUT / "L1" / f"{clip}_player.csv",
             "poses": OUT / "L2" / f"{clip}_poses{_sfx(variant)}.npy",
             "strokes": OUT / "L4" / f"{clip}_strokes{_sfx(variant)}.json",
             "types": OUT / "L5" / f"test_pred{_sfx(variant)}.json"}
    p = files[kind]
    if not p.exists():
        raise FileNotFoundError(f"{p} не найден: сохрани результат уровня или вызови load_input(..., fallback=True)")
    if kind == "player":
        return pd.read_csv(p)
    if kind == "poses":
        return np.load(p)
    if kind == "strokes":
        return json.loads(p.read_text())
    return {int(k): v for k, v in json.loads(p.read_text()).get(clip, {}).items()}


def n_frames(clip: str) -> int:
    return clip_info(clip)["n_frames"]

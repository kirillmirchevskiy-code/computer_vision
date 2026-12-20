"""Данные задания: клипы, разбиение, разметка, THETIS."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CLIPS = DATA / "clips"
STROKE_TYPES = ["forehand", "backhand", "serve"]


def load_split() -> dict:
    """{"train": [...], "test": [...], "extra": [...]} — id клипов."""
    return json.loads((DATA / "split.json").read_text())


def clip_path(clip: str) -> Path:
    return CLIPS / f"{clip}.mp4"


def clip_info(clip: str) -> dict:
    cap = cv2.VideoCapture(str(clip_path(clip)))
    info = {"fps": cap.get(cv2.CAP_PROP_FPS), "n_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
    cap.release()
    return info


def iter_frames(clip: str, start: int = 0, end: int | None = None):
    """Генератор (номер кадра, BGR-кадр)."""
    cap = cv2.VideoCapture(str(clip_path(clip)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    i = start
    while end is None or i < end:
        ok, fr = cap.read()
        if not ok:
            break
        yield i, fr
        i += 1
    cap.release()


def load_strokes() -> dict:
    """Разметка ударов: {clip: [{"contact", "type", "thetis", "approx_start", "approx_end"}, ...]}.

    contact и type размечены вручную; approx_start/approx_end — грубая оценка начала и конца удара
    по скорости кисти, а не эталон фаз (фазы уровня 4 определяешь сам). type="other" — прочий удар:
    смэш, нестандартный удар или удар, тип которого по кадрам не определить. Участвует в уровне 4, не участвует в уровне 5.
    thetis — подкласс из исходной таксономии THETIS. thetis_provisional=True означает предварительную
    метку: стойка форхенда (оценена по позе), вид подачи (всем подачам временно поставлен flat_service)
    и несколько спорных резаных бэкхендов. Подкласс в проверке уровня 5 не участвует — используй его для разбора ошибок.
    """
    d = json.loads((DATA / "strokes_test.json").read_text())
    return {k: v for k, v in d.items() if not k.startswith("_")}


def load_strokes_train() -> dict:
    """Разметка ударов части train-клипов в том же формате, что load_strokes() (см. _note в файле).

    Для своих экспериментов: подбор параметров поиска ударов (уровень 4), дообучение классификатора
    на виде сбоку (уровень 5). Проверки на ней ничего не считают.
    """
    d = json.loads((DATA / "strokes_train.json").read_text())
    return {k: v for k, v in d.items() if not k.startswith("_")}


def load_thetis() -> dict:
    """Позы роликов THETIS (вид спереди), посчитанные одной из готовых моделей поз.

    kps — все кадры подряд (N, 17, 3); lengths — длина каждого ролика; labels — тип удара
    (forehand / backhand / serve / other: удары с лёта и резаные отнесены к форхенду или бэкхенду по стороне удара,
    резаная подача — к serve, смэш — other; исходный подкласс, один из 12, — в folders); subjects — игрок; folders — исходная папка THETIS.
    Можно посчитать позы THETIS своей моделью: видео скачивает scripts/download_thetis.py.
    """
    t = np.load(DATA / "thetis_kps.npz")
    return {k: t[k] for k in t.files}

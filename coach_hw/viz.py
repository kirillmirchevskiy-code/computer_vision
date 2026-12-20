"""Мелочи для картинок и видео. Сама визуализация пайплайна — твоя."""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import cv2
import numpy as np

from .keypoints import SKELETON


def draw_pose(img: np.ndarray, kp: np.ndarray, color=(255, 0, 255), conf_thr: float = 0.3,
              thickness: int = 2) -> np.ndarray:
    """Рисует скелет (17, 3) на img (на месте) и возвращает img."""
    kp = np.asarray(kp, float)
    for a, b in SKELETON:
        if kp[a, -1] > conf_thr and kp[b, -1] > conf_thr:
            cv2.line(img, tuple(map(int, kp[a, :2])), tuple(map(int, kp[b, :2])), color, thickness, cv2.LINE_AA)
    for p in kp:
        if p[-1] > conf_thr:
            cv2.circle(img, (int(p[0]), int(p[1])), 3, (255, 255, 255), -1, cv2.LINE_AA)
    return img


def put_text(img, text, org, color=(255, 255, 255), scale=0.6):
    """Текст с чёрной обводкой. Шрифты OpenCV не умеют кириллицу — пиши латиницей."""
    x, y = org
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)):
        cv2.putText(img, text, (x + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def side_by_side(a: np.ndarray, b: np.ndarray, height: int = 480) -> np.ndarray:
    """Два кадра рядом, одной высоты."""
    def rs(x):
        return cv2.resize(x, (int(x.shape[1] * height / x.shape[0]), height))
    return np.hstack([rs(a), rs(b)])


def write_video(frames: Iterable[np.ndarray], path, fps: float = 30) -> Path:
    """Пишет BGR-кадры в mp4."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    for f in frames:
        if writer is None:
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (f.shape[1], f.shape[0]))
        writer.write(f)
    if writer is not None:
        writer.release()
    return path

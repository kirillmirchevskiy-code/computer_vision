"""Общие метрики задания. Все студенты считают метрики этими функциями."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _prf(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def event_prf(pred: Sequence[int], gt: Sequence[int], tol: int = 3) -> dict:
    """Precision / recall / F1 для событий во времени (например, кадр контакта с мячом).

    Предсказание засчитывается, если оно не дальше tol кадров от события разметки.
    Сопоставление один-к-одному, жадно по расстоянию: два предсказания у одного
    события дают 1 TP и 1 FP.
    """
    pred = sorted(int(p) for p in pred)
    gt = sorted(int(g) for g in gt)
    pairs = sorted(
        (abs(p - g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gt) if abs(p - g) <= tol
    )
    used_p, used_g = set(), set()
    for _, i, j in pairs:
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
    tp = len(used_p)
    return _prf(tp, len(pred) - tp, len(gt) - tp)


def pose_jitter(kps: np.ndarray, conf_thr: float = 0.3) -> float:
    """Дрожание позы: средняя норма второй разности координат (px/кадр²).

    kps: (T, 17, 3) [x, y, conf]. Равномерное движение даёт 0, шум — больше 0.
    Учитываются только тройки кадров, где точка уверенная во всех трёх.
    """
    kps = np.asarray(kps, float)
    xy, c = kps[..., :2], kps[..., 2]
    acc = xy[2:] - 2 * xy[1:-1] + xy[:-2]
    ok = (c[2:] > conf_thr) & (c[1:-1] > conf_thr) & (c[:-2] > conf_thr)
    if not ok.any():
        return float("nan")
    return float(np.linalg.norm(acc, axis=-1)[ok].mean())


def stroke_cls_report(pred: Sequence[str], gt: Sequence[str]) -> dict:
    """Accuracy, macro-F1 и F1 по классам для классификации ударов."""
    pred, gt = list(pred), list(gt)
    if len(pred) != len(gt):
        raise ValueError("pred и gt должны быть одной длины")
    classes = sorted(set(gt) | set(pred))
    per_class = {}
    for c in classes:
        tp = sum(p == c and g == c for p, g in zip(pred, gt))
        fp = sum(p == c and g != c for p, g in zip(pred, gt))
        fn = sum(p != c and g == c for p, g in zip(pred, gt))
        per_class[c] = _prf(tp, fp, fn)["f1"]
    gt_classes = sorted(set(gt))
    acc = float(np.mean([p == g for p, g in zip(pred, gt)])) if gt else 0.0
    macro = float(np.mean([per_class[c] for c in gt_classes])) if gt_classes else 0.0
    return {"accuracy": acc, "macro_f1": macro, "per_class": per_class}


def _iou(a, b) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def detection_ap50(preds: dict, gts: dict, classes=(0, 1), iou_thr: float = 0.5) -> dict:
    """AP при IoU 0.5 по классам и mAP50 (интерполяция по всем точкам, как в COCO/VOC).

    preds: {image: [(x1, y1, x2, y2, cls, score), ...]}; gts: {image: [(x1, y1, x2, y2, cls), ...]}.
    Картинки без ключа в preds считаются картинками без предсказаний.
    """
    out = {}
    for c in classes:
        dets = [(s, img, (x1, y1, x2, y2)) for img, ps in preds.items() for x1, y1, x2, y2, k, s in ps if k == c]
        dets.sort(key=lambda d: -d[0])
        gt_c = {img: [g[:4] for g in gs if g[4] == c] for img, gs in gts.items()}
        n_gt = sum(len(v) for v in gt_c.values())
        used = {img: [False] * len(v) for img, v in gt_c.items()}
        tp = np.zeros(len(dets))
        for i, (_, img, box) in enumerate(dets):
            best, j_best = 0.0, -1
            for j, g in enumerate(gt_c.get(img, [])):
                iou = _iou(box, g)
                if iou > best:
                    best, j_best = iou, j
            if best >= iou_thr and not used[img][j_best]:
                used[img][j_best] = True
                tp[i] = 1
        if n_gt == 0:
            out[c] = float("nan")
            continue
        ctp = np.cumsum(tp)
        rec = ctp / n_gt
        prec = ctp / np.arange(1, len(dets) + 1)
        mrec = np.concatenate([[0], rec, [1]])
        mpre = np.concatenate([[1], prec, [0]])
        mpre = np.maximum.accumulate(mpre[::-1])[::-1]
        idx = np.where(mrec[1:] != mrec[:-1])[0]
        out[c] = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    vals = [v for v in out.values() if not np.isnan(v)]
    return {"per_class": out, "mAP50": float(np.mean(vals)) if vals else float("nan")}


def load_yolo_labels(root, img_w: int = 1280, img_h: int = 720) -> dict:
    """Читает YOLO-разметку objects_test в формат detection_ap50: {image: [(x1, y1, x2, y2, cls), ...]}."""
    from pathlib import Path
    root = Path(root)
    gts = {}
    for img in sorted((root / "images").glob("*.jpg")):
        lab = root / "labels" / (img.stem + ".txt")
        rows = []
        if lab.exists():
            for line in lab.read_text().split("\n"):
                if line.strip():
                    c, cx, cy, w, h = map(float, line.split())
                    rows.append(((cx - w / 2) * img_w, (cy - h / 2) * img_h, (cx + w / 2) * img_w,
                                 (cy + h / 2) * img_h, int(c)))
        gts[img.name] = rows
    return gts

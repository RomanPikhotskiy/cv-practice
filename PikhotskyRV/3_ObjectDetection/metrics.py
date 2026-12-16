from pathlib import Path


def load_ground_truth(path):
    frames = {}
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        parts = line.split("#", 1)[0].split()
        if not parts:
            continue
        try:
            frame, label, *values = parts
            frame = int(frame)
            x1, y1, x2, y2 = map(int, values)
            if frame < 0 or min(x1, y1) < 0 or x2 <= x1 or y2 <= y1:
                raise ValueError
        except ValueError:
            raise ValueError(f"{path}:{line_no}: ожидается кадр КЛАСС x1 y1 x2 y2.") from None
        boxes = frames.setdefault(frame, [])
        if label.upper() == "CAR":
            boxes.append((x1, y1, x2, y2))
    if not frames:
        raise ValueError("Файл разметки пуст.")
    return frames


def iou(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def calculate_frame_stats(detections, boxes, threshold):
    available = list(boxes)
    true_positives = 0
    for item in sorted(detections, key=lambda d: d.confidence, reverse=True):
        if not available:
            break
        index = max(range(len(available)), key=lambda i: iou(item.box, available[i]))
        if iou(item.box, available[index]) >= threshold:
            available.pop(index)
            true_positives += 1
    return true_positives, len(detections) - true_positives, len(available)


def evaluate_dataset(predictions, ground_truth, threshold):
    tp = fp = fn = count = annotated = 0
    for frame, detections in predictions:
        current_tp, current_fp, current_fn = calculate_frame_stats(
            detections, ground_truth.get(frame, []), threshold
        )
        tp += current_tp
        fp += current_fp
        fn += current_fn
        count += 1
        annotated += frame in ground_truth
    if not annotated:
        raise ValueError("Номера обработанных кадров не совпадают с разметкой.")
    return count, tp, fp, fn


def calculate_metrics(tp, fp, fn):
    tpr = tp / (tp + fn) if tp + fn else 0.0
    fdr = fp / (tp + fp) if tp + fp else 0.0
    return tpr, fdr

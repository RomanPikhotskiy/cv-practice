from pathlib import Path


def load_ground_truth(path):
    frames = {}
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        parts = line.split("#", 1)[0].split()
        if not parts:
            continue
        frame, label, *values = parts
        x1, y1, x2, y2 = map(int, values)
        # Запоминаем номер кадра, даже если в разметке этого кадра нет класса CAR.
        boxes = frames.setdefault(int(frame), [])
        if label.upper() == "CAR":
            boxes.append((x1, y1, x2, y2))
    return frames


def iou(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    # Площадь пересечения вычитаем один раз, иначе она учитывается дважды.
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def calculate_frame_stats(detections, boxes, threshold):
    available = list(boxes)
    true_positives = 0
    for item in sorted(detections, key=lambda d: d.confidence, reverse=True):
        if not available:
            break
        # Среди свободных эталонов ищем тот, у которого больше всего пересечение по IoU.
        index = max(range(len(available)), key=lambda i: iou(item.box, available[i]))
        if iou(item.box, available[index]) >= threshold:
            # Занимаем эталон, чтобы две рамки одной машины не дали два TP.
            available.pop(index)
            true_positives += 1
    # Оставшиеся предсказания дают FP, оставшиеся эталоны дают FN.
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
        # Несовпадающие номера обычно указывают на разметку от другой последовательности.
        raise ValueError("Номера обработанных кадров не совпадают с разметкой.")
    return count, tp, fp, fn


def calculate_metrics(tp, fp, fn):
    # Считаем долю найденных машин и долю лишних рамок. При делении на ноль берём 0.
    tpr = tp / (tp + fn) if tp + fn else 0.0
    fdr = fp / (tp + fp) if tp + fp else 0.0
    return tpr, fdr

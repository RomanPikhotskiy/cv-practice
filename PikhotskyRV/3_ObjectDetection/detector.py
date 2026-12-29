from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


MODELS = ("yolov5s", "yolov8s", "yolo11s")


@dataclass
class Detection:
    box: tuple
    label: str
    confidence: float


def read_image(path):
    # Читаем байты отдельно, чтобы OpenCV мог декодировать файл с кириллицей в пути.
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError(f"Не удалось прочитать изображение: {path}")
    return image


def read_classnames(path):
    labels = Path(path).read_text(encoding="utf-8-sig").splitlines()
    return [label.strip().lower() for label in labels]


class Image:
    def __init__(self, pixels):
        self.pixels = pixels
        self.height, self.width = pixels.shape[:2]

    def blob(self, size=640):
        # Letterbox: вписываем кадр в квадрат и заполняем поля, сохраняя пропорции.
        scale = size / max(self.width, self.height)
        width = max(1, round(self.width * scale))
        height = max(1, round(self.height * scale))
        # После округления размеров масштаб каждой оси может чуть отличаться.
        self.scale_x, self.scale_y = width / self.width, height / self.height
        self.left, self.top = (size - width) // 2, (size - height) // 2
        canvas = np.full((size, size, 3), 114, dtype=np.uint8)
        canvas[self.top:self.top + height, self.left:self.left + width] = cv2.resize(
            self.pixels, (width, height), interpolation=cv2.INTER_LINEAR
        )
        # Модель получает RGB в диапазоне от 0 до 1 и форме (1, 3, 640, 640).
        return cv2.dnn.blobFromImage(canvas, scalefactor=1 / 255, swapRB=True)

    def original_box(self, cx, cy, width, height):
        # Из центра и размера получаем углы, убираем поля и возвращаем масштаб кадра.
        x1 = np.clip((cx - width / 2 - self.left) / self.scale_x, 0, self.width)
        y1 = np.clip((cy - height / 2 - self.top) / self.scale_y, 0, self.height)
        x2 = np.clip((cx + width / 2 - self.left) / self.scale_x, 0, self.width)
        y2 = np.clip((cy + height / 2 - self.top) / self.scale_y, 0, self.height)
        return tuple(float(x) for x in (x1, y1, x2, y2))


class ModelWrapper(ABC):
    def detect(self, pixels):
        # Один объект Image хранит и кадр, и масштаб для обратного пересчёта рамок.
        image = Image(pixels)
        self.set_input(image)
        return self.process_output(image, self.inference())

    @abstractmethod
    def set_input(self, image):
        pass

    @abstractmethod
    def inference(self):
        pass

    @abstractmethod
    def process_output(self, image, output):
        pass


class Yolo(ModelWrapper):
    def __init__(self, model, weights, labels, confidence, nms):
        self.labels = labels
        self.car = labels.index("car")
        self.objectness = model == "yolov5s"
        self.confidence = confidence
        self.nms = nms
        data = np.fromfile(weights, dtype=np.uint8)
        self.net = cv2.dnn.readNetFromONNX(data)
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    def set_input(self, image):
        self.net.setInput(image.blob())

    def inference(self):
        return self.net.forward()

    def process_output(self, image, output):
        # Четыре числа задают рамку, дальше идут оценки классов и, у v5, оценка наличия объекта.
        fields = 4 + int(self.objectness) + len(self.labels)
        # У v5 кандидаты уже в строках. У v8 и 11 они в столбцах, поэтому нужен .T.
        rows = output[0] if self.objectness else output[0].T
        if rows.shape[1] != fields:
            raise ValueError(f"Выход {output.shape} не соответствует выбранной модели или файлу классов.")
        # Пропускаем четыре координаты и, у v5, отдельную вероятность объекта.
        scores = rows[:, 5:] if self.objectness else rows[:, 4:]
        car_scores = scores[:, self.car]
        if self.objectness:
            # У YOLOv5 отдельно предсказывается вероятность наличия объекта.
            car_scores = car_scores * rows[:, 4]
        # Оставляем рамки, где car выиграл среди классов и прошёл порог уверенности.
        valid = (scores.argmax(axis=1) == self.car) & (car_scores > self.confidence)
        candidates, rectangles = [], []
        for row, score in zip(rows[valid], car_scores[valid]):
            box = image.original_box(*row[:4])
            x1, y1, x2, y2 = box
            # Рамка за границей кадра после обрезки может иметь нулевую площадь.
            if x2 > x1 and y2 > y1:
                candidates.append(Detection(box, "car", float(score)))
                # Для NMS OpenCV ждёт левый верхний угол, ширину и высоту рамки.
                rectangles.append([x1, y1, x2 - x1, y2 - y1])
        if not candidates:
            return []
        # NMS убирает сильно перекрывающиеся дубли, отдавая приоритет уверенным рамкам.
        kept = cv2.dnn.NMSBoxes(rectangles, [d.confidence for d in candidates], self.confidence, self.nms)
        # NMS возвращает индексы, по которым достаём исходные рамки и оценки.
        detections = [candidates[int(index)] for index in np.asarray(kept).ravel()]
        return sorted(detections, key=lambda item: item.confidence, reverse=True)


def draw_rectangles(image, detections):
    result = image.copy()
    height, width = image.shape[:2]
    for item in detections:
        x1, y1, x2, y2 = map(round, item.box)
        x2, y2 = min(x2, width - 1), min(y2, height - 1)
        label = f"{item.label} {item.confidence:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        # Если над рамкой или справа мало места, сдвигаем подпись внутрь кадра.
        top = max(0, y1 - th - baseline - 4)
        x = max(0, min(x1, width - tw - 4))
        color = (55, 195, 75)
        cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)
        cv2.rectangle(result, (x, top), (x + tw + 4, top + th + baseline + 4), color, -1)
        cv2.putText(result, label, (x + 2, top + th + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 1, cv2.LINE_AA)
    return result

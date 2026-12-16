from dataclasses import dataclass
from itertools import islice
from pathlib import Path
import math

import cv2

from detector import read_image


IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEOS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


@dataclass
class Frame:
    number: int
    name: str
    pixels: object


class FrameReader:
    fps = 25.0

    @staticmethod
    def create(path):
        if path.is_dir():
            return DirectoryFrameReader(path)
        if path.is_file() and path.suffix.lower() in VIDEOS:
            return VideoFrameReader(path)
        raise ValueError(f"Ожидается папка с кадрами или видеофайл: {path}")

    def batches(self, batch_size):
        frames = iter(self)
        while batch := list(islice(frames, batch_size)):
            yield batch

    def release(self):
        pass


class DirectoryFrameReader(FrameReader):
    def __init__(self, path):
        self.paths = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGES)
        if not self.paths:
            raise ValueError(f"Папка не содержит изображений: {path}")
        if all(p.stem.isascii() and p.stem.isdecimal() for p in self.paths):
            self.paths.sort(key=lambda p: int(p.stem))
            self.numbers = [int(p.stem) for p in self.paths]
            if len(set(self.numbers)) != len(self.paths):
                raise ValueError("Числовые имена кадров должны иметь разные номера.")
        else:
            self.numbers = range(len(self.paths))

    def __iter__(self):
        for number, path in zip(self.numbers, self.paths):
            yield Frame(number, path.name, read_image(path))


class VideoFrameReader(FrameReader):
    def __init__(self, path):
        self.capture = cv2.VideoCapture(str(path))
        if not self.capture.isOpened():
            self.release()
            raise ValueError(f"Не удалось открыть видео: {path}")
        fps = self.capture.get(cv2.CAP_PROP_FPS)
        self.fps = fps if math.isfinite(fps) and fps > 0 else 25.0
        self.expected = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))

    def __iter__(self):
        number = 0
        while True:
            ok, image = self.capture.read()
            if not ok:
                if number == 0 or (self.expected > 0 and number < self.expected):
                    raise ValueError(f"Видео не удалось декодировать на кадре {number}.")
                break
            yield Frame(number, f"{number:06}.png", image)
            number += 1

    def release(self):
        self.capture.release()


class FrameWriter:
    @staticmethod
    def create(path, fps):
        if path.suffix.lower() in {".mp4", ".avi"} and not path.is_dir():
            return VideoFrameWriter(path, fps)
        if path.suffix.lower() in VIDEOS | IMAGES and not path.is_dir():
            raise ValueError("Для последовательности укажите папку или файл .mp4/.avi.")
        return DirectoryFrameWriter(path)

    def write_batch(self, frames):
        for frame in frames:
            self.write(frame)

    def write_all(self, batches):
        for frames in batches:
            self.write_batch(frames)

    def release(self):
        pass


class DirectoryFrameWriter(FrameWriter):
    def __init__(self, path):
        self.path = path
        self.path.mkdir(parents=True, exist_ok=True)

    def write(self, frame):
        suffix = Path(frame.name).suffix.lower()
        ok, data = cv2.imencode(suffix, frame.pixels)
        if not ok:
            raise ValueError(f"Не удалось закодировать {frame.name}")
        data.tofile(self.path / frame.name)


class VideoFrameWriter(FrameWriter):
    def __init__(self, path, fps):
        self.path = path
        self.fps = fps
        self.writer = None
        path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, frame):
        size = frame.pixels.shape[1::-1]
        if self.writer is None:
            codec = "MJPG" if self.path.suffix.lower() == ".avi" else "mp4v"
            self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*codec), self.fps, size)
            self.size = size
            if not self.writer.isOpened():
                raise ValueError(f"Не удалось открыть выходное видео: {self.path}")
        if size != self.size:
            raise ValueError("Кадры для выходного видео должны иметь одинаковые размеры.")
        self.writer.write(frame.pixels)

    def release(self):
        if self.writer is not None:
            self.writer.release()

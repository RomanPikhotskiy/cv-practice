import argparse
import hashlib
from pathlib import Path
import shutil
from urllib.request import urlopen


BASE = "https://raw.githubusercontent.com/valentina-kustikova/cv-practice/3936018/ShkrebkoMS/3_ObjectDetection/models"
HASHES = {
    "yolov5s": "8bc25a47abdbe2fd23e30eb948746bf856b031ea3cc815166687f52db9f8c659",
    "yolov8s": "5bbcb83861973073c92606147d999ce5fde6d9cbd3a66d0ab2df893fa699ba19",
    "yolo11s": "84c67ee9f6826be6d8e9c8ac066b43bd98d0f468699cbe85dd7b0aff46cc3dc6",
}


def checksum(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        # Считаем отпечаток файла по частям, чтобы не загружать все веса в память.
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(model, directory):
    destination = directory / f"{model}.onnx"
    if destination.exists() and checksum(destination) == HASHES[model]:
        print(f"Уже загружено: {destination}")
        return
    temporary = destination.with_suffix(".part")
    try:
        # Подменяем файл модели только после полной загрузки и проверки SHA-256.
        with urlopen(f"{BASE}/{model}.onnx", timeout=60) as response, temporary.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        if checksum(temporary) != HASHES[model]:
            raise ValueError(f"Контрольная сумма {model} не совпала.")
        temporary.replace(destination)
        print(f"Загружено: {destination}")
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="*", metavar="MODEL")
    args = parser.parse_args()
    for model in args.models:
        if model not in HASHES:
            parser.error(f"Неизвестная модель: {model}")
    directory = Path(__file__).resolve().parent / "models"
    directory.mkdir(exist_ok=True)
    try:
        for model in args.models or HASHES:
            download(model, directory)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Ошибка загрузки: {error}\n")


if __name__ == "__main__":
    main()

import argparse
from dataclasses import asdict
import json
import logging
from pathlib import Path

import cv2

from detector import MODELS, Yolo, draw_rectangles, read_classnames, read_image
from frames import IMAGES, DirectoryFrameWriter, Frame, FrameReader, FrameWriter
from metrics import calculate_metrics, evaluate_dataset, load_ground_truth


ROOT = Path(__file__).resolve().parent


def cli_argument_parser(argv=None):
    parser = argparse.ArgumentParser(description="Детектирование автомобилей через OpenCV DNN")
    parser.add_argument("mode", choices=("test", "validate"))
    parser.add_argument("--input", type=Path, required=True, help="Изображение, видео или папка кадров")
    parser.add_argument("--model", choices=MODELS, default="yolo11s")
    parser.add_argument("--weights", type=Path, help="Путь к весам ONNX для выбранной модели")
    parser.add_argument("--classes", type=Path, default=ROOT / "coco.names")
    parser.add_argument("--output", type=Path, help="Папка результатов или выходной видеофайл")
    parser.add_argument("--annotations", type=Path, help="Файл разметки для validate")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--nms", type=float, default=0.45)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--batch", type=int, default=4, help="Число кадров в пачке, от 1 до 32")
    options = parser.parse_args(argv)
    for key in ("conf", "nms", "iou"):
        if not 0 < getattr(options, key) <= 1:
            parser.error(f"--{key} должен быть больше 0 и не больше 1")
    if not 1 <= options.batch <= 32:
        parser.error("--batch должен быть от 1 до 32")
    if (options.mode == "validate") != (options.annotations is not None):
        parser.error("--annotations требуется только в режиме validate")
    if options.output and options.output.resolve() == options.input.resolve():
        parser.error("Вход и выход должны иметь разные пути")
    return options


def image_inference_pipeline(path, model, writer=None):
    pixels = read_image(path)
    detections = model.detect(pixels)
    if writer:
        writer.write(Frame(0, path.name, draw_rectangles(pixels, detections)))
    yield 0, detections


def video_inference_pipeline(reader, model, batch_size, writer=None):
    for batch in reader.batches(batch_size):
        rendered = []
        for frame in batch:
            detections = model.detect(frame.pixels)
            if writer:
                rendered.append(Frame(frame.number, frame.name, draw_rectangles(frame.pixels, detections)))
            yield frame.number, detections
        if writer:
            writer.write_batch(rendered)


def main(argv=None):
    options = cli_argument_parser(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    reader = writer = None
    try:
        path = options.input
        single = path.is_file() and path.suffix.lower() in IMAGES
        if single and options.mode == "validate":
            raise ValueError("Для validate нужна папка кадров или видео.")
        if not single:
            reader = FrameReader.create(path)
        annotations = load_ground_truth(options.annotations) if options.annotations else None
        weights = options.weights or ROOT / "models" / f"{options.model}.onnx"
        model = Yolo(options.model, weights, read_classnames(options.classes), options.conf, options.nms)
        if options.output:
            if single:
                if options.output.suffix.lower() in {".mp4", ".avi"} | IMAGES:
                    raise ValueError("Для одного изображения укажите папку результата.")
                target = (options.output / path.name).resolve()
                if target == path.resolve():
                    raise ValueError("Результат не должен перезаписать входное изображение.")
                writer = DirectoryFrameWriter(options.output)
            else:
                writer = FrameWriter.create(options.output, reader.fps)
        logging.info("Модель %s, источник %s", options.model, path)
        if single:
            predictions = image_inference_pipeline(path, model, writer)
        else:
            predictions = video_inference_pipeline(reader, model, options.batch, writer)

        if options.mode == "validate":
            count, tp, fp, fn = evaluate_dataset(predictions, annotations, options.iou)
            tpr, fdr = calculate_metrics(tp, fp, fn)
            print(json.dumps(dict(frames=count, TP=tp, FP=fp, FN=fn, TPR=tpr, FDR=fdr)))
        else:
            count = 0
            for frame, detections in predictions:
                print(json.dumps({"frame": frame, "detections": [asdict(item) for item in detections]}))
                count += 1
        logging.info("Обработано кадров: %d", count)
        return 0
    except (OSError, ValueError, cv2.error) as error:
        logging.error("%s", error)
        return 1
    finally:
        if reader:
            reader.release()
        if writer:
            writer.release()


if __name__ == "__main__":
    raise SystemExit(main())

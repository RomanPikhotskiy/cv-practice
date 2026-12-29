from abc import ABC, abstractmethod
from pathlib import Path

import cv2
import numpy as np


def check_image(image):
    error = "Ожидается непустое изображение uint8 с тремя каналами BGR"
    if not isinstance(image, np.ndarray):
        raise ValueError(error)
    if image.dtype != np.uint8 or image.ndim != 3:
        raise ValueError(error)
    height, width, channels = image.shape
    if height == 0 or width == 0 or channels != 3:
        raise ValueError(error)
    return image.astype(np.float32)


def check_range(name, value, minimum, maximum):
    if not np.isfinite(value) or not minimum <= value <= maximum:
        raise ValueError(f"{name}: допустимый диапазон [{minimum}, {maximum}]")


def to_uint8(image):
    # После вычислений ограничиваем яркость и округляем её до целых чисел.
    image = np.clip(image, 0, 255)
    image = np.rint(image)
    return image.astype(np.uint8)


def brightness(image):
    blue = image[:, :, 0]
    green = image[:, :, 1]
    red = image[:, :, 2]
    return 0.114 * blue + 0.587 * green + 0.299 * red


def resize(image, width, height):
    check_image(image)
    if (not isinstance(width, (int, np.integer))
            or not isinstance(height, (int, np.integer))
            or width < 1 or height < 1):
        raise ValueError("Ширина и высота должны быть положительными целыми числами")
    old_height, old_width = image.shape[:2]
    # Ближайший сосед: каждому новому столбцу сопоставляем столбец исходного изображения.
    columns = np.arange(width) * old_width // width
    result = np.zeros((height, width, 3), dtype=np.uint8)
    for row in range(height):
        source_row = row * old_height // height
        result[row] = image[source_row, columns]
    return result


def grayscale(image):
    source = check_image(image)
    gray = brightness(source)
    result = np.zeros_like(source)
    for channel in range(3):
        result[:, :, channel] = gray
    return to_uint8(result)


def antique(image, strength=1.0):
    check_range("strength", strength, 0, 1)
    source = check_image(image)
    blue = source[:, :, 0]
    green = source[:, :, 1]
    red = source[:, :, 2]
    sepia = np.zeros_like(source)
    sepia[:, :, 0] = 0.131 * blue + 0.534 * green + 0.272 * red
    sepia[:, :, 1] = 0.168 * blue + 0.686 * green + 0.349 * red
    sepia[:, :, 2] = 0.189 * blue + 0.769 * green + 0.393 * red
    sepia = np.clip(sepia, 0, 255)
    result = (1 - strength) * source + strength * sepia

    # Виньетка: чем дальше пиксель от центра, тем меньше его яркость.
    height, width = source.shape[:2]
    x = (2 * np.arange(width) - (width - 1)) / max(width - 1, 1)
    for row in range(height):
        y = (2 * row - (height - 1)) / max(height - 1, 1)
        distance = np.sqrt(x ** 2 + y ** 2)
        border = np.clip((distance)/ (1.4), 0, 1)
        shade = 1 - border
        for channel in range(3):
            result[row, :, channel] *= shade
    return to_uint8(result)


def fade(image, strength=0.5):
    # Выцветание смешивает цвета с серым и делает тени светлее.
    check_range("strength", strength, 0, 1)
    source = check_image(image)
    gray = brightness(source)
    lift = 64 * strength
    result = np.zeros(source.shape, dtype=np.float64)
    for channel in range(3):
        faded = (1 - strength) * source[:, :, channel] + strength * gray
        result[:, :, channel] = lift + faded * (255 - lift) / 255
    return to_uint8(result)


def film(image, gamma=1.0):
    # Негатив меняет светлое на тёмное. Гамма регулирует промежуточные тона.
    check_range("gamma", gamma, 0.1, 5)
    source = check_image(image) / 255
    return to_uint8(255 * (1 - source) ** gamma)


def matte(image, softness=0.3):
    check_range("softness", softness, 0.01, 1)
    source = check_image(image)
    height, width = source.shape[:2]
    x = (2 * np.arange(width) - (width - 1)) / max(width - 1, 1)
    y = (2 * np.arange(height) - (height - 1)) / max(height - 1, 1)
    x_squared = x ** 2
    y_squared = y ** 2
    distance = np.zeros((height, width), dtype=np.float64)
    for row in range(height):
        distance[row] = np.sqrt(x_squared + y_squared[row])
    # Маска хранит долю белого цвета для каждого пикселя.
    white = np.clip((distance - (1 - softness)), 0, 1)
    result = np.zeros(source.shape, dtype=np.float64)
    for channel in range(3):
        result[:, :, channel] = source[:, :, channel] * (1 - white) + 255 * white
    return to_uint8(result)


def scratches(image, noise=10.0, seed=None, texture_strength=0.6):
    if seed is not None and (not isinstance(seed, (int, np.integer)) or seed < 0):
        raise ValueError("seed должен быть целым неотрицательным числом")

    check_range("noise", noise, 0, 255)
    check_range("texture-strength", texture_strength, 0, 1)
    source = check_image(image)
    height, width = source.shape[:2]
    if texture_strength > 0:
        texture_path = Path(__file__).with_name("textures") / "scratches.png"
        data = np.fromfile(texture_path, dtype=np.uint8)
        if data.size == 0:
            raise ValueError(f"Пустой файл текстуры: {texture_path}")
        texture = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
        if texture is None:
            raise ValueError(f"Не удалось прочитать текстуру: {texture_path}")

        # Ближайший сосед подгоняет текстуру под размер фотографии.
        texture_height, texture_width = texture.shape
        rows = np.arange(height) * texture_height // height
        columns = np.arange(width) * texture_width // width
        texture = texture[rows[:, None], columns]
        alpha = (texture.astype(np.float32) / 255) * texture_strength
        for channel in range(3):
            layer = source[:, :, channel]
            layer += (255 - layer) * alpha

    if noise > 0:
        random = np.random.default_rng(seed)
        grain = random.normal(0, noise, (height, width))
        for channel in range(3):
            source[:, :, channel] += grain
    return to_uint8(source)


def blur(image, radius):
    result = image.astype(np.float32)

    if radius == 0:
        return result

    offsets = np.arange(-radius, radius + 1)
    # В гауссовом размытии ближние соседи влияют сильнее дальних.
    sigma = radius / 2
    weights = np.exp(-offsets ** 2 / (2 * sigma ** 2))
    weights /= weights.sum()

    height, width = image.shape

    for axis in range(2):
        if axis == 0:
            padded = np.pad(result, ((0, 0), (radius, radius)), mode="edge")
        else:
            padded = np.pad(result, ((radius, radius), (0, 0)), mode="edge")
        total = np.zeros_like(result)

        for i, weight in enumerate(weights):
            if axis == 0:
                total += weight * padded[:, i:i + width]
            else:
                total += weight * padded[i:i + height, :]
        result = total

    return result


def neon(image, threshold=25.0, radius=4, thick=1):
    check_range("threshold", threshold, 0, 255)

    if not isinstance(radius, (int, np.integer)) or not 0 <= radius <= 50:
        raise ValueError("radius должен быть целым числом от 0 до 50")

    if not isinstance(thick, (int, np.integer)) or not 0 <= thick <= 10:
        raise ValueError("thick должен быть целым числом от 0 до 10")

    source = check_image(image)

    # Поиск границ
    gray = brightness(source)
    right = np.pad(gray, ((0, 0), (0, 1)), mode="edge")[:, 1:]
    below = np.pad(gray, ((0, 1), (0, 0)), mode="edge")[1:, :]

    gradient_x = right - gray
    gradient_y = below - gray
    magnitude = np.hypot(gradient_x, gradient_y)

    edges = magnitude > threshold

    # Расширяем линию: отмечаем пиксель, если в окне вокруг него есть граница.
    height, width = edges.shape
    padded = np.pad(edges, thick, mode="edge")
    thick_edges = np.zeros_like(edges)
    window = 2 * thick + 1

    for row in range(window):
        for column in range(window):
            neighbors = padded[row:row + height, column:column + width]
            thick_edges = np.maximum(thick_edges, neighbors)

    # Цветное свечение
    if radius > 0:
        halo = np.clip(2 * blur(thick_edges, radius), 0, 1)
        color = [255, 35, 230]

        for channel in range(3):
            source[:, :, channel] = (
                (1 - halo) * source[:, :, channel]
                + halo * color[channel]
            )
    # Белая сердцевина
    source[thick_edges] = 255

    return to_uint8(source)


class ImageFilter(ABC):
    @staticmethod
    def get_filter(name, **parameters):
        if name not in FILTER_CLASSES:
            raise ValueError(f"Неизвестный фильтр: {name}")
        filter_class = FILTER_CLASSES[name]
        return filter_class(**parameters)

    @abstractmethod
    def apply_filter(self, image):
        pass


class Resize(ImageFilter):
    def __init__(self, width, height):
        self.width = width
        self.height = height

    def apply_filter(self, image):
        return resize(image, self.width, self.height)


class RGB2GrayScale(ImageFilter):
    def apply_filter(self, image):
        return grayscale(image)


class Antique(ImageFilter):
    def __init__(self, strength=1.0):
        self.strength = strength

    def apply_filter(self, image):
        return antique(image, self.strength)


class FadeColor(ImageFilter):
    def __init__(self, strength=0.5):
        self.strength = strength

    def apply_filter(self, image):
        return fade(image, self.strength)


class Film(ImageFilter):
    def __init__(self, gamma=1.0):
        self.gamma = gamma

    def apply_filter(self, image):
        return film(image, self.gamma)


class Matte(ImageFilter):
    def __init__(self, softness=0.3):
        self.softness = softness

    def apply_filter(self, image):
        return matte(image, self.softness)


class Scratches(ImageFilter):
    def __init__(self, noise=10.0, seed=None, texture_strength=0.6):
        self.noise = noise
        self.seed = seed
        self.texture_strength = texture_strength

    def apply_filter(self, image):
        return scratches(image, self.noise, self.seed, self.texture_strength)


class Neon(ImageFilter):
    def __init__(self, threshold=25.0, radius=4, thick=1):
        self.threshold = threshold
        self.radius = radius
        self.thick = thick

    def apply_filter(self, image):
        return neon(image, self.threshold, self.radius, self.thick)


FILTER_CLASSES = {
    "resize": Resize,
    "grayscale": RGB2GrayScale,
    "antique": Antique,
    "fade": FadeColor,
    "film": Film,
    "matte": Matte,
    "scratches": Scratches,
    "neon": Neon,
}

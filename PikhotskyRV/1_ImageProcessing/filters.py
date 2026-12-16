from abc import ABC, abstractmethod

import numpy as np


NEON_GLOW = 2.0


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


def scratches(image, count=12, noise=10.0, seed=None):
    if not isinstance(count, (int, np.integer)) or count < 0:
        raise ValueError("count должен быть целым неотрицательным числом")

    if seed is not None and (not isinstance(seed, (int, np.integer)) or seed < 0):
        raise ValueError("seed должен быть целым неотрицательным числом")

    check_range("noise", noise, 0, 255)
    source = check_image(image)
    height, width = source.shape[:2]

    random = np.random.default_rng(seed)
    grain = random.normal(0, noise, (height, width))

    # x и y — таблицы номеров столбцов и строк для всех пикселей.
    y, x = np.indices((height, width))
    folds = np.zeros((height, width), dtype=np.float64)
    thickness = max(1, min(height, width) * 0.005)

    for _ in range(count):
        slope = random.uniform(-1, 1)

        # Выбираем направление прямой и считаем смещение от неё по одной оси.
        if random.integers(0, 2) == 0:
            position = random.uniform(0, height)
            distance = y - (position + slope * x)
        else:
            position = random.uniform(0, width)
            distance = x - (position + slope * y)

        # Светлая и тёмная полосы по разные стороны прямой имитируют складку.
        light = np.clip(1 - np.abs(distance - thickness) / thickness, 0, 1)
        shadow = np.clip(1 - np.abs(distance + thickness) / thickness, 0, 1)

        folds += 0.15 * (light - shadow)

    texture = 1 + np.clip(folds, -0.3, 0.3)
    result = np.zeros(source.shape, dtype=np.float64)

    for channel in range(3):
        result[:, :, channel] = source[:, :, channel] * texture + grain

    return to_uint8(result)


def blur(image, radius):
    result = image.astype(np.float32)
    height, width = image.shape
    for _ in range(radius):
        # Повторяем крайние пиксели, чтобы усреднить окно 3×3 даже на границе.
        padded = np.pad(result, 1, mode="edge")
        total = np.zeros_like(result)
        for row in range(3):
            for column in range(3):
                total += padded[row:row + height, column:column + width]
        result = total / 9
    return result


def neon(image, threshold=25.0, radius=4, thick=2):
    check_range("threshold", threshold, 0, 255)
    if not isinstance(radius, (int, np.integer)) or not 0 <= radius <= 50:
        raise ValueError("radius должен быть целым числом от 0 до 50")
    if not isinstance(thick, (int, np.integer)) or not 0 <= thick <= 10:
        raise ValueError("thick должен быть целым числом от 0 до 10")
    source = check_image(image)

    # Разности яркости с правым и нижним соседями показывают резкие переходы.
    gray = brightness(source)
    right = np.pad(gray, ((0, 0), (0, 1)), mode="edge")[:, 1:]
    below = np.pad(gray, ((0, 1), (0, 0)), mode="edge")[1:, :]
    gradient_x = right - gray
    gradient_y = below - gray
    magnitude = np.hypot(gradient_x, gradient_y)
    edges = np.clip(magnitude / 255, 0, 1)

    edges[magnitude <= threshold] = 0

    height, width = edges.shape
    # Морфологическое расширение: берём максимум в квадрате вокруг пикселя.
    padded = np.pad(edges, thick, mode="edge")
    thick_edges = np.zeros_like(edges)
    window = 2 * thick + 1

    for row in range(window):
        for column in range(window):
            neighbors = padded[row:row + height, column:column + width]
            thick_edges = np.maximum(thick_edges, neighbors)
    # Чёткая линия и её размытая копия дают контур и мягкий ореол.
    halo = blur(thick_edges, radius)
    light = NEON_GLOW * (thick_edges + halo) / 2
    color = [255, 180, 40]
    result = np.zeros(source.shape, dtype=np.float64)
    for channel in range(3):
        result[:, :, channel] = source[:, :, channel] + light * color[channel]
    return to_uint8(result)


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
    def __init__(self, count=12, noise=10.0, seed=None):
        self.count = count
        self.noise = noise
        self.seed = seed

    def apply_filter(self, image):
        return scratches(image, self.count, self.noise, self.seed)


class Neon(ImageFilter):
    def __init__(self, threshold=25.0, radius=4, thick=2):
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

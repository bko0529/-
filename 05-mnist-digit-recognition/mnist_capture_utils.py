from collections import deque

import numpy as np
from PIL import Image, ImageChops, ImageOps
from torchvision import transforms


PIXEL_THRESHOLD = 20
THRESHOLD_CANDIDATES = (20, 40, 60, 80)
DRAW_SIZE = 24
MNIST_SIZE = 28

_to_tensor = transforms.ToTensor()
_normalize = transforms.Normalize((0.1307,), (0.3081,))
normalize = _normalize


def remove_edge_connected_artifacts(pixels):
    mask = pixels > 0
    if not mask.any():
        return pixels

    height, width = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    queue = deque()

    def enqueue(y, x):
        if mask[y, x] and not visited[y, x]:
            visited[y, x] = True
            queue.append((y, x))

    for x in range(width):
        enqueue(0, x)
        enqueue(height - 1, x)
    for y in range(height):
        enqueue(y, 0)
        enqueue(y, width - 1)

    cleaned = pixels.copy()
    while queue:
        y, x = queue.popleft()
        cleaned[y, x] = 0
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny = y + dy
            nx = x + dx
            if 0 <= ny < height and 0 <= nx < width:
                enqueue(ny, nx)

    if np.any(cleaned > 0):
        return cleaned
    return pixels


def select_primary_component(pixels):
    mask = pixels > 0
    if not mask.any():
        return pixels

    height, width = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    components = []

    for start_y in range(height):
        for start_x in range(width):
            if not mask[start_y, start_x] or visited[start_y, start_x]:
                continue

            queue = deque([(start_y, start_x)])
            visited[start_y, start_x] = True
            component_pixels = []

            while queue:
                y, x = queue.popleft()
                component_pixels.append((y, x))
                for dy, dx in (
                    (1, 0), (-1, 0), (0, 1), (0, -1),
                    (1, 1), (1, -1), (-1, 1), (-1, -1),
                ):
                    ny = y + dy
                    nx = x + dx
                    if 0 <= ny < height and 0 <= nx < width:
                        if mask[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = True
                            queue.append((ny, nx))

            components.append(component_pixels)

    if not components:
        return pixels

    center_y = (height - 1) / 2.0
    center_x = (width - 1) / 2.0

    def score(component):
        area = len(component)
        ys = np.array([y for y, _ in component], dtype=np.float32)
        xs = np.array([x for _, x in component], dtype=np.float32)
        distance = (ys.mean() - center_y) ** 2 + (xs.mean() - center_x) ** 2
        return area - 0.08 * distance

    main_component = max(components, key=score)
    cleaned = np.zeros_like(pixels)
    for y, x in main_component:
        cleaned[y, x] = pixels[y, x]
    return cleaned


def center_digit_by_mass(canvas):
    pixels = np.asarray(canvas, dtype=np.float32)
    total = pixels.sum()
    if total <= 0:
        return canvas

    ys, xs = np.indices(pixels.shape)
    center_y = float((ys * pixels).sum() / total)
    center_x = float((xs * pixels).sum() / total)
    target_y = (pixels.shape[0] - 1) / 2.0
    target_x = (pixels.shape[1] - 1) / 2.0
    shift_y = int(round(target_y - center_y))
    shift_x = int(round(target_x - center_x))
    shifted = ImageChops.offset(canvas, shift_x, shift_y)
    shifted_pixels = np.asarray(shifted, dtype=np.uint8).copy()

    if shift_y > 0:
        shifted_pixels[:shift_y, :] = 0
    elif shift_y < 0:
        shifted_pixels[shift_y:, :] = 0

    if shift_x > 0:
        shifted_pixels[:, :shift_x] = 0
    elif shift_x < 0:
        shifted_pixels[:, shift_x:] = 0

    return Image.fromarray(shifted_pixels)


def prepare_mnist_like_image(image, pixel_threshold=PIXEL_THRESHOLD):
    # Flatten alpha onto white so transparent uploads behave like a drawing canvas.
    if image.mode in ("RGBA", "LA") or (
        image.mode == "P" and "transparency" in image.info
    ):
        rgba = image.convert("RGBA")
        white_background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        image = Image.alpha_composite(white_background, rgba).convert("L")
    else:
        image = image.convert("L")

    image = ImageOps.autocontrast(image)
    pixels = np.asarray(image, dtype=np.uint8).copy()

    # Most screenshot uploads are dark digits on bright background, unlike MNIST.
    if float(pixels.mean()) > 127:
        pixels = 255 - pixels

    pixels[pixels < pixel_threshold] = 0
    pixels = remove_edge_connected_artifacts(pixels)
    pixels = select_primary_component(pixels)
    mask = pixels > 0

    if mask.any():
        ys, xs = np.where(mask)
        pixels = pixels[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]

    digit = Image.fromarray(pixels)
    digit = ImageOps.autocontrast(digit)

    canvas = Image.new("L", (MNIST_SIZE, MNIST_SIZE), 0)
    width, height = digit.size
    scale = min(DRAW_SIZE / max(width, 1), DRAW_SIZE / max(height, 1))
    resized_width = max(1, int(round(width * scale)))
    resized_height = max(1, int(round(height * scale)))
    resized_digit = digit.resize(
        (resized_width, resized_height),
        Image.Resampling.LANCZOS,
    )
    offset_x = (MNIST_SIZE - resized_width) // 2
    offset_y = (MNIST_SIZE - resized_height) // 2
    canvas.paste(resized_digit, (offset_x, offset_y))

    centered_canvas = center_digit_by_mass(canvas)
    return ImageOps.autocontrast(centered_canvas)


def preprocess_uploaded_image(image, pixel_threshold=PIXEL_THRESHOLD):
    prepared_image = prepare_mnist_like_image(image, pixel_threshold=pixel_threshold)
    tensor = _to_tensor(prepared_image)
    return _normalize(tensor)

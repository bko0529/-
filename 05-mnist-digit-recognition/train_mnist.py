import argparse
import copy
import random
from pathlib import Path
from typing import Sequence, TypeAlias, cast

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset, random_split
from torchvision import datasets, transforms

from mnist_capture_utils import THRESHOLD_CANDIDATES, preprocess_uploaded_image

SEED = 42
TRAIN_RATIO = 0.9
NUM_EPOCHS = 5
BATCH_SIZE = 128
LEARNING_RATE = 5e-4
SYNTHETIC_TRAIN_SAMPLES = 16000
SYNTHETIC_VAL_SAMPLES = 3000
STYLE_BENCHMARK_SAMPLES = 1200
PRESENTATION_TRAIN_REPEATS = 120
PRESENTATION_VAL_REPEATS = 24
CAPTURE_SCORE_WEIGHT = 0.45
PRESENTATION_SCORE_WEIGHT = 0.35
CAPTURE_BENCHMARK_DIGITS = tuple(range(10))
COMMON_FONT_PATHS = [
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\bahnschrift.ttf",
    r"C:\Windows\Fonts\calibri.ttf",
    r"C:\Windows\Fonts\calibrib.ttf",
    r"C:\Windows\Fonts\cambria.ttc",
    r"C:\Windows\Fonts\comic.ttf",
    r"C:\Windows\Fonts\comicbd.ttf",
    r"C:\Windows\Fonts\consola.ttf",
    r"C:\Windows\Fonts\consolab.ttf",
    r"C:\Windows\Fonts\corbel.ttf",
    r"C:\Windows\Fonts\corbelb.ttf",
    r"C:\Windows\Fonts\framd.ttf",
    r"C:\Windows\Fonts\gadugi.ttf",
    r"C:\Windows\Fonts\gadugib.ttf",
    r"C:\Windows\Fonts\georgia.ttf",
    r"C:\Windows\Fonts\impact.ttf",
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\segoeuib.ttf",
    r"C:\Windows\Fonts\tahoma.ttf",
    r"C:\Windows\Fonts\times.ttf",
    r"C:\Windows\Fonts\timesbd.ttf",
    r"C:\Windows\Fonts\trebuc.ttf",
    r"C:\Windows\Fonts\verdana.ttf",
]
STYLE_THEMES = (
    {"fill": (28, 28, 28), "stroke": (0, 0, 0), "shadow": (86, 86, 86), "highlight": (228, 228, 228)},
    {"fill": (232, 192, 72), "stroke": (102, 66, 12), "shadow": (72, 44, 12), "highlight": (255, 236, 170)},
    {"fill": (190, 170, 118), "stroke": (92, 74, 44), "shadow": (58, 42, 28), "highlight": (238, 225, 182)},
    {"fill": (208, 212, 224), "stroke": (70, 76, 94), "shadow": (44, 48, 64), "highlight": (248, 248, 255)},
    {"fill": (58, 112, 192), "stroke": (16, 34, 80), "shadow": (8, 18, 52), "highlight": (194, 222, 255)},
    {"fill": (164, 58, 58), "stroke": (74, 18, 18), "shadow": (44, 10, 10), "highlight": (252, 210, 210)},
    {"fill": (52, 126, 84), "stroke": (12, 62, 36), "shadow": (8, 36, 22), "highlight": (204, 246, 216)},
)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_PATH = BASE_DIR / "mnist_cnn.pth"
PRESENTATION_EXEMPLAR_DIR = BASE_DIR / "presentation_digit_examples"
GRID_DIGIT_CROP_DIR = BASE_DIR / "grid_digit_crops"

TensorLabelPair: TypeAlias = tuple[torch.Tensor, int]
MetricSummary: TypeAlias = dict[str, float]
RGBColor: TypeAlias = tuple[int, int, int]


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # 28x28 -> 14x14 -> 7x7
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(128, 10)  # 10 digits

    def forward(self, x):
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = self.relu3(self.fc1(x))
        x = self.fc2(x)
        return x


def get_available_fonts():
    return [font_path for font_path in COMMON_FONT_PATHS if Path(font_path).exists()]


def load_presentation_exemplars(
    exemplar_dirs: Sequence[Path] = (PRESENTATION_EXEMPLAR_DIR, GRID_DIGIT_CROP_DIR),
) -> list[tuple[Path, int]]:
    exemplars = []
    seen_paths: set[Path] = set()
    for exemplar_dir in exemplar_dirs:
        if not exemplar_dir.exists():
            continue
        for path in sorted(exemplar_dir.glob("digit_*.png")):
            if path.stem.startswith("prepared_"):
                continue
            parts = path.stem.split("_")
            if len(parts) < 2:
                continue
            try:
                label = int(parts[1])
            except ValueError:
                continue
            resolved_path = path.resolve()
            if resolved_path in seen_paths:
                continue
            seen_paths.add(resolved_path)
            exemplars.append((path, label))
    return exemplars


def clamp_channel(value: float) -> int:
    return max(0, min(255, int(round(value))))


def jitter_color(color: RGBColor, rng: random.Random, amount: int) -> RGBColor:
    return cast(
        RGBColor,
        tuple(clamp_channel(channel + rng.randint(-amount, amount)) for channel in color),
    )


def ensure_rgb_color(value: int | float | Sequence[int] | None) -> RGBColor:
    if value is None:
        return (0, 0, 0)
    if isinstance(value, (int, float)):
        channel = clamp_channel(value)
        return (channel, channel, channel)
    channels = tuple(clamp_channel(channel) for channel in value[:3])
    if len(channels) < 3:
        last_channel = channels[-1] if channels else 0
        channels = channels + (last_channel,) * (3 - len(channels))
    return cast(RGBColor, channels)


def create_background(canvas_size: int, rng: random.Random, np_rng: np.random.Generator) -> Image.Image:
    base_color = np.array(
        [rng.randint(228, 255), rng.randint(228, 255), rng.randint(228, 255)],
        dtype=np.float32,
    )
    pixels = np.ones((canvas_size, canvas_size, 3), dtype=np.float32) * base_color

    if rng.random() < 0.75:
        ramp = np.linspace(-1.0, 1.0, canvas_size, dtype=np.float32)
        axis = rng.choice(("horizontal", "vertical", "diagonal"))
        if axis == "horizontal":
            gradient = np.tile(ramp, (canvas_size, 1))
        elif axis == "vertical":
            gradient = np.tile(ramp[:, None], (1, canvas_size))
        else:
            gradient = np.add.outer(ramp, ramp) / 2.0
        tint = np.array([rng.uniform(-22, 22) for _ in range(3)], dtype=np.float32)
        pixels += gradient[..., None] * tint

    if rng.random() < 0.55:
        pixels += np_rng.normal(loc=0.0, scale=rng.uniform(0.0, 4.0), size=(canvas_size, canvas_size, 3))

    pixels = np.clip(pixels, 0, 255).astype(np.uint8)
    return Image.fromarray(pixels)


def build_digit_layer(
    canvas_size: int,
    digit_text: str,
    font: ImageFont.FreeTypeFont,
    position: tuple[int, int],
    stroke_width: int,
    rng: random.Random,
) -> Image.Image:
    offset_x, offset_y = position
    theme = rng.choice(STYLE_THEMES)
    fill_color = jitter_color(theme["fill"], rng, 18)
    stroke_color = jitter_color(theme["stroke"], rng, 14)
    shadow_color = jitter_color(theme["shadow"], rng, 14)
    highlight_color = jitter_color(theme["highlight"], rng, 12)

    layer = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    if rng.random() < 0.65:
        shadow_dx = rng.choice((-1, 1)) * rng.randint(1, 2)
        shadow_dy = rng.randint(1, 3)
        for depth in range(rng.randint(1, 4), 0, -1):
            alpha = clamp_channel(52 + depth * 34)
            shadow_rgba = shadow_color + (alpha,)
            draw.text(
                (offset_x + shadow_dx * depth, offset_y + shadow_dy * depth),
                digit_text, font=font, fill=shadow_rgba,
                stroke_width=max(1, stroke_width - 2), stroke_fill=shadow_rgba,
            )

    outline_only = rng.random() < 0.18
    fill_alpha = 0 if outline_only else 255
    draw.text(
        (offset_x, offset_y), digit_text, font=font,
        fill=fill_color + (fill_alpha,),
        stroke_width=stroke_width, stroke_fill=stroke_color + (255,),
    )

    if not outline_only and rng.random() < 0.38:
        draw.text(
            (offset_x - rng.randint(0, 2), offset_y - rng.randint(0, 2)),
            digit_text, font=font,
            fill=highlight_color + (rng.randint(70, 120),),
            stroke_width=max(0, stroke_width - 3),
        )

    return layer


def apply_style_effects(image: Image.Image, background_fill: RGBColor, rng: random.Random) -> Image.Image:
    angle = rng.uniform(-16, 16)
    image = image.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=background_fill)

    if rng.random() < 0.35:
        image = image.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.2, 1.1)))

    if rng.random() < 0.4:
        image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.78, 1.35))

    if rng.random() < 0.28:
        image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.88, 1.15))

    return image


def augment_presentation_image(image: Image.Image, rng: random.Random) -> Image.Image:
    image = image.convert("RGB")
    background_fill = ensure_rgb_color(image.getpixel((0, 0)))
    angle = rng.uniform(-12, 12)
    image = image.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=background_fill)

    if rng.random() < 0.35:
        image = image.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.2, 0.9)))

    if rng.random() < 0.3:
        image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.78, 1.28))

    return image


class PresentationExemplarDigits(Dataset):
    def __init__(self, exemplars: list[tuple[Path, int]], repeats: int, seed: int, augment: bool) -> None:
        self.exemplars = list(exemplars)
        self.repeats = max(1, repeats)
        self.seed = seed
        self.augment = augment
        self.base_images: list[tuple[Image.Image, int]] = []
        for path, label in self.exemplars:
            with Image.open(path) as image:
                self.base_images.append((image.convert("RGB"), label))
        if not self.base_images:
            raise RuntimeError("No presentation exemplar images were loaded.")

    def __len__(self) -> int:
        return len(self.base_images) * self.repeats

    def __getitem__(self, idx: int) -> TensorLabelPair:
        exemplar_index = idx % len(self.base_images)
        repeat_index = idx // len(self.base_images)
        base_image, label = self.base_images[exemplar_index]
        image = base_image.copy()
        pixel_threshold = THRESHOLD_CANDIDATES[0]
        if self.augment:
            rng = random.Random(self.seed + idx + repeat_index * 1000)
            image = augment_presentation_image(image, rng)
            pixel_threshold = rng.choice(THRESHOLD_CANDIDATES)
        tensor = preprocess_uploaded_image(image, pixel_threshold=pixel_threshold)
        return tensor, label


class SyntheticCaptureDigits(Dataset):
    def __init__(self, samples: int, fonts: list[str], seed: int) -> None:
        if not fonts:
            raise RuntimeError("No supported font files were found for synthetic training.")
        self.samples = samples
        self.fonts = fonts
        self.seed = seed
        self.cache: list[TensorLabelPair | None] = [None] * samples

    def __len__(self) -> int:
        return self.samples

    def __getitem__(self, idx: int) -> TensorLabelPair:
        cached_item = self.cache[idx]
        if cached_item is not None:
            return cached_item

        rng = random.Random(self.seed + idx)
        np_rng = np.random.default_rng(self.seed + idx)
        digit = rng.randint(0, 9)
        font_path = self.fonts[rng.randrange(len(self.fonts))]
        canvas_size = 140
        font_size = rng.randint(100, 156)
        stroke_width = rng.randint(3, 8)
        image = create_background(canvas_size, rng, np_rng)
        draw = ImageDraw.Draw(image)
        font = ImageFont.truetype(font_path, size=font_size)
        digit_text = str(digit)
        bbox = draw.textbbox((0, 0), digit_text, font=font, stroke_width=stroke_width)
        width = bbox[2] - bbox[0]
        height = bbox[3] - bbox[1]
        offset_x = int(round((canvas_size - width) // 2 - bbox[0] + rng.randint(-10, 10)))
        offset_y = int(round((canvas_size - height) // 2 - bbox[1] + rng.randint(-10, 10)))

        digit_layer = build_digit_layer(canvas_size, digit_text, font, (offset_x, offset_y), stroke_width, rng)
        image = Image.alpha_composite(image.convert("RGBA"), digit_layer).convert("RGB")

        background_fill = ensure_rgb_color(image.getpixel((0, 0)))
        image = apply_style_effects(image, background_fill, rng)

        tensor = preprocess_uploaded_image(image)
        item = (tensor, digit)
        self.cache[idx] = item
        return item


def build_eval_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])


def load_saved_model(model_path: Path = MODEL_PATH) -> SimpleCNN:
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    model = SimpleCNN().to(DEVICE)
    state_dict = torch.load(model_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def evaluate_loader_with_confidence(model: SimpleCNN, data_loader: DataLoader) -> MetricSummary:
    model.eval()
    correct = 0
    total = 0
    confidence_sum = 0.0
    correct_confidence_sum = 0.0
    correct_confidence_count = 0

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            probabilities = torch.softmax(model(images), dim=1)
            predictions = probabilities.argmax(dim=1)
            confidences = probabilities.gather(1, predictions.unsqueeze(1)).squeeze(1)
            matches = predictions == labels

            total += labels.size(0)
            correct += matches.sum().item()
            confidence_sum += confidences.sum().item() * 100
            if matches.any():
                correct_confidence_sum += confidences[matches].sum().item() * 100
                correct_confidence_count += matches.sum().item()

    return {
        "accuracy": correct / max(total, 1),
        "avg_confidence": confidence_sum / max(total, 1),
        "avg_correct_confidence": correct_confidence_sum / max(correct_confidence_count, 1),
    }


def evaluate_accuracy(model: SimpleCNN, data_loader: DataLoader) -> float:
    return evaluate_loader_with_confidence(model, data_loader)["accuracy"]


def train(
    num_epochs: int = NUM_EPOCHS,
    synthetic_train_samples: int = SYNTHETIC_TRAIN_SAMPLES,
    synthetic_val_samples: int = SYNTHETIC_VAL_SAMPLES,
    presentation_train_repeats: int = PRESENTATION_TRAIN_REPEATS,
    presentation_val_repeats: int = PRESENTATION_VAL_REPEATS,
    mnist_train_limit: int | None = None,
    mnist_val_limit: int | None = None,
):
    set_seed(SEED)
    fonts = get_available_fonts()
    presentation_exemplars = load_presentation_exemplars()
    print(f"Using device: {DEVICE}")
    print(f"Capture fonts found: {len(fonts)}")
    print(f"Presentation exemplars found: {len(presentation_exemplars)}")

    train_transform = transforms.Compose([
        transforms.RandomAffine(degrees=15, translate=(0.12, 0.12), scale=(0.9, 1.1), shear=8, fill=0),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    eval_transform = build_eval_transform()

    print("Downloading/Loading MNIST dataset...")
    full_train_dataset = datasets.MNIST(root=DATA_DIR, train=True, transform=train_transform, download=True)
    train_length = int(len(full_train_dataset) * TRAIN_RATIO)
    val_length = len(full_train_dataset) - train_length
    generator = torch.Generator().manual_seed(SEED)
    train_dataset, val_dataset = random_split(full_train_dataset, [train_length, val_length], generator=generator)

    val_dataset = Subset(
        datasets.MNIST(root=DATA_DIR, train=True, transform=eval_transform, download=True),
        val_dataset.indices,
    )
    val_loader = DataLoader(dataset=val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    combined_train_parts: list[Dataset] = [train_dataset]

    if fonts:
        synthetic_train_dataset = SyntheticCaptureDigits(samples=synthetic_train_samples, fonts=fonts, seed=SEED * 100)
        combined_train_parts.append(synthetic_train_dataset)

    if presentation_exemplars:
        presentation_train_dataset = PresentationExemplarDigits(
            exemplars=presentation_exemplars, repeats=presentation_train_repeats, seed=SEED * 20000, augment=True,
        )
        combined_train_parts.append(presentation_train_dataset)

    combined_train_dataset = ConcatDataset(combined_train_parts) if len(combined_train_parts) > 1 else combined_train_parts[0]
    train_loader = DataLoader(dataset=combined_train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = SimpleCNN().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)

    print("Starting training...")
    best_score = float("-inf")
    best_state_dict = copy.deepcopy(model.state_dict())

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        train_accuracy = correct / max(total, 1)
        val_accuracy = evaluate_accuracy(model, val_loader)
        scheduler.step()
        print(f"Epoch [{epoch + 1}/{num_epochs}] Loss: {running_loss/len(train_loader):.4f} Train: {train_accuracy:.4%} Val: {val_accuracy:.4%}")

        if val_accuracy > best_score:
            best_score = val_accuracy
            best_state_dict = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state_dict)

    test_dataset = datasets.MNIST(root=DATA_DIR, train=False, transform=eval_transform, download=True)
    test_loader = DataLoader(dataset=test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_accuracy = evaluate_accuracy(model, test_loader)
    print(f"Test accuracy: {test_accuracy:.4%}")

    torch.save(model.state_dict(), MODEL_PATH)
    print("Best model saved to mnist_cnn.pth")


def parse_args():
    parser = argparse.ArgumentParser(description="Train or evaluate the MNIST CNN model.")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--synthetic-train-samples", type=int, default=SYNTHETIC_TRAIN_SAMPLES)
    parser.add_argument("--synthetic-val-samples", type=int, default=SYNTHETIC_VAL_SAMPLES)
    parser.add_argument("--presentation-train-repeats", type=int, default=PRESENTATION_TRAIN_REPEATS)
    parser.add_argument("--presentation-val-repeats", type=int, default=PRESENTATION_VAL_REPEATS)
    parser.add_argument("--mnist-train-limit", type=int, default=None)
    parser.add_argument("--mnist-val-limit", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.evaluate_only:
        model = load_saved_model()
        eval_transform = build_eval_transform()
        test_dataset = datasets.MNIST(root=DATA_DIR, train=False, transform=eval_transform, download=True)
        test_loader = DataLoader(dataset=test_dataset, batch_size=BATCH_SIZE, shuffle=False)
        print(f"Test accuracy: {evaluate_accuracy(model, test_loader):.4%}")
    else:
        train(
            num_epochs=args.epochs,
            synthetic_train_samples=args.synthetic_train_samples,
            synthetic_val_samples=args.synthetic_val_samples,
            presentation_train_repeats=args.presentation_train_repeats,
            presentation_val_repeats=args.presentation_val_repeats,
            mnist_train_limit=args.mnist_train_limit,
            mnist_val_limit=args.mnist_val_limit,
        )

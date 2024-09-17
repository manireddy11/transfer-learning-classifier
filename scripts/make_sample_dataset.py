import os
import random

from PIL import Image, ImageDraw

ROOT = os.path.join("data", "sample_dataset")
CLASSES = ["circle", "square", "triangle"]


def draw_shape(draw, shape, color, offset, size):
    x0, y0 = offset
    box = [x0, y0, x0 + size, y0 + size]
    if shape == "circle":
        draw.ellipse(box, fill=color)
    elif shape == "square":
        draw.rectangle(box, fill=color)
    else:
        draw.polygon([(x0 + size // 2, y0), (x0 + size, y0 + size), (x0, y0 + size)], fill=color)


def main(samples_per_class=24, seed=42):
    rng = random.Random(seed)
    for shape in CLASSES:
        folder = os.path.join(ROOT, shape)
        os.makedirs(folder, exist_ok=True)
        for i in range(samples_per_class):
            bg = tuple(rng.randint(200, 255) for _ in range(3))
            img = Image.new("RGB", (64, 64), color=bg)
            draw = ImageDraw.Draw(img)
            color = tuple(rng.randint(0, 120) for _ in range(3))
            size = rng.randint(22, 34)
            offset = (rng.randint(8, 64 - size - 8), rng.randint(8, 64 - size - 8))
            draw_shape(draw, shape, color, offset, size)
            img.save(os.path.join(folder, f"{shape}_{i:03d}.png"))
    print(f"wrote synthetic dataset to {ROOT}")


if __name__ == "__main__":
    main()

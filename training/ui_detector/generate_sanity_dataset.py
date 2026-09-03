from __future__ import annotations

import argparse
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .common import write_json


CLASSES = [
    "button",
    "text_input",
    "checkbox",
    "radio",
    "select",
    "link",
    "image",
    "navigation",
    "text",
    "container",
]


def draw_label(draw: ImageDraw.ImageDraw, text: str, xy: tuple[int, int], fill: tuple[int, int, int]) -> None:
    try:
        font = ImageFont.truetype("arial.ttf", 6)
    except OSError:
        font = ImageFont.load_default()
    draw.text(xy, text, fill=fill, font=font)


def add_object(objects: list[dict], sample_id: str, label: str, box: tuple[int, int, int, int]) -> None:
    objects.append({"id": f"{sample_id}-{len(objects) + 1:02d}", "label": label, "bbox": list(box)})


def create_sample(sample_id: str, seed: int, image_dir: Path) -> dict:
    rng = random.Random(seed)
    width = height = 128
    dark = rng.choice([True, False])
    background = (25, 30, 28) if dark else (241, 243, 238)
    surface = (38, 48, 42) if dark else (255, 255, 252)
    border = (78, 105, 87) if dark else (177, 195, 177)
    ink = (236, 241, 231) if dark else (38, 54, 42)
    accent = rng.choice([(76, 125, 93), (103, 139, 82), (88, 121, 76)])
    image = Image.new("RGB", (width, height), background)
    draw = ImageDraw.Draw(image)
    objects: list[dict] = []

    draw.rounded_rectangle((6, 6, 122, 22), radius=3, fill=surface, outline=border, width=1)
    draw.rectangle((10, 10, 22, 18), fill=accent)
    draw_label(draw, "Obscura", (27, 11), ink)
    draw_label(draw, "Home", (82, 11), ink)
    draw_label(draw, "Help", (103, 11), ink)
    add_object(objects, sample_id, "navigation", (6, 6, 116, 16))
    add_object(objects, sample_id, "link", (80, 9, 18, 10))
    add_object(objects, sample_id, "link", (101, 9, 15, 10))

    card_x = rng.choice([6, 10, 14])
    card_y = rng.choice([28, 30, 34])
    card_width = 116 - (card_x - 6) * 2
    card_height = rng.choice([82, 86, 90])
    draw.rounded_rectangle(
        (card_x, card_y, card_x + card_width, min(height - 5, card_y + card_height)),
        radius=4,
        fill=surface,
        outline=border,
        width=1,
    )
    add_object(objects, sample_id, "container", (card_x, card_y, card_width, card_height))
    draw_label(draw, rng.choice(["Account", "Overview", "Settings"]), (card_x + 7, card_y + 7), ink)
    add_object(objects, sample_id, "text", (card_x + 7, card_y + 6, 44, 9))

    row_y = card_y + 22
    controls = ["text_input", "select", "checkbox", "button"]
    rng.shuffle(controls)
    for index, label in enumerate(controls):
        y = row_y + index * 13
        if label == "text_input":
            box = (card_x + 8, y, 58, 9)
            draw.rectangle((box[0], box[1], box[0] + box[2], box[1] + box[3]), fill=background, outline=border)
            draw_label(draw, "Field", (box[0] + 3, box[1] + 1), ink)
        elif label == "select":
            box = (card_x + 8, y, 58, 9)
            draw.rectangle((box[0], box[1], box[0] + box[2], box[1] + box[3]), fill=background, outline=border)
            draw.polygon([(box[0] + 51, box[1] + 3), (box[0] + 55, box[1] + 3), (box[0] + 53, box[1] + 6)], fill=accent)
        elif label == "checkbox":
            box = (card_x + 8, y, 9, 9)
            draw.rectangle((box[0], box[1], box[0] + box[2], box[1] + box[3]), fill=background, outline=border)
            draw_label(draw, "Agree", (box[0] + 13, box[1] + 1), ink)
        else:
            box = (card_x + 8, y, 58, 10)
            draw.rounded_rectangle((box[0], box[1], box[0] + box[2], box[1] + box[3]), radius=2, fill=accent)
            draw_label(draw, "Continue", (box[0] + 16, box[1] + 2), (255, 255, 255))
        add_object(objects, sample_id, label, box)

    image_box = (card_x + 73, card_y + 22, 31, 31)
    draw.rectangle((image_box[0], image_box[1], image_box[0] + image_box[2], image_box[1] + image_box[3]), fill=accent, outline=border)
    draw.ellipse((image_box[0] + 8, image_box[1] + 6, image_box[0] + 15, image_box[1] + 13), fill=(230, 216, 142))
    draw.polygon([(image_box[0] + 4, image_box[1] + 27), (image_box[0] + 14, image_box[1] + 17), (image_box[0] + 22, image_box[1] + 25), (image_box[0] + 27, image_box[1] + 20), (image_box[0] + 31, image_box[1] + 27)], fill=(160, 201, 165))
    add_object(objects, sample_id, "image", image_box)
    radio_box = (card_x + 75, card_y + 59, 8, 8)
    draw.ellipse((radio_box[0], radio_box[1], radio_box[0] + radio_box[2], radio_box[1] + radio_box[3]), outline=border)
    draw.ellipse((radio_box[0] + 2, radio_box[1] + 2, radio_box[0] + 6, radio_box[1] + 6), fill=accent)
    add_object(objects, sample_id, "radio", radio_box)
    text_box = (card_x + 88, card_y + 58, 17, 10)
    draw_label(draw, "Text", (text_box[0], text_box[1]), ink)
    add_object(objects, sample_id, "text", text_box)

    image_path = image_dir / f"{sample_id}.png"
    image.save(image_path, format="PNG", optimize=True)
    return {
        "id": sample_id,
        "split": "train",
        "image": f"images/{image_path.name}",
        "width": width,
        "height": height,
        "objects": objects,
    }


def generate_dataset(output_dir: Path, count: int = 36, seed: int = 20260902) -> Path:
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for index in range(count):
        split = "train" if index < int(count * 2 / 3) else "val" if index < int(count * 5 / 6) else "test"
        sample_id = f"sanity-{index + 1:04d}"
        record = create_sample(sample_id, seed + index, image_dir)
        record["split"] = split
        records.append(record)
    manifest = {
        "schemaVersion": "1.0",
        "source": "obscura-procedural-synthetic-sanity",
        "coordinateSystem": "image-relative pixels at 128x128",
        "classes": CLASSES,
        "records": records,
    }
    manifest_path = output_dir / "raw_manifest.json"
    write_json(manifest_path, manifest)
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("training/artifacts/sanity"))
    parser.add_argument("--count", type=int, default=36)
    args = parser.parse_args()
    print(generate_dataset(args.output.resolve(), args.count))


if __name__ == "__main__":
    main()

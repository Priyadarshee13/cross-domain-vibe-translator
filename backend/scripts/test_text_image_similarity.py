import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.services.image_service import ImageService


OUTPUT_DIR = BACKEND_DIR / "scripts" / "generated_images"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def create_landscape():
    image = Image.new("RGB", (640, 480), (135, 206, 235))
    draw = ImageDraw.Draw(image)

    draw.rectangle((0, 300, 640, 480), fill=(70, 150, 65))
    draw.ellipse((460, 50, 550, 140), fill=(255, 220, 70))

    draw.polygon(
        [(50, 310), (220, 100), (390, 310)],
        fill=(75, 100, 85),
    )

    draw.rectangle((280, 220, 350, 360), fill=(100, 65, 40))
    draw.ellipse((240, 150, 390, 300), fill=(35, 110, 45))

    image.save(OUTPUT_DIR / "landscape.png")
    return image


def create_sunset():
    image = Image.new("RGB", (640, 480), (220, 100, 70))
    draw = ImageDraw.Draw(image)

    draw.rectangle((0, 250, 640, 480), fill=(35, 55, 90))
    draw.ellipse((230, 120, 410, 300), fill=(255, 180, 70))

    draw.polygon(
        [(0, 300), (150, 230), (300, 310), (480, 220), (640, 300), (640, 480), (0, 480)],
        fill=(25, 40, 65),
    )

    image.save(OUTPUT_DIR / "sunset.png")
    return image


def create_city():
    image = Image.new("RGB", (640, 480), (25, 30, 55))
    draw = ImageDraw.Draw(image)

    buildings = [
        (30, 180, 130, 480),
        (150, 100, 260, 480),
        (280, 210, 390, 480),
        (420, 130, 550, 480),
    ]

    for building in buildings:
        draw.rectangle(building, fill=(65, 70, 90))

    for x in range(45, 540, 35):
        for y in range(210, 430, 45):
            draw.rectangle(
                (x, y, x + 10, y + 15),
                fill=(255, 210, 100),
            )

    image.save(OUTPUT_DIR / "city.png")
    return image


def main():
    print("Loading pretrained CLIP model...")

    service = ImageService.from_pretrained(device="cpu")

    images = {
        "Landscape": create_landscape(),
        "Sunset": create_sunset(),
        "City": create_city(),
    }

    descriptions = [
        "A green landscape with trees, grass, mountains and blue sky.",
        "A beautiful orange sunset over a dark blue horizon.",
        "A city skyline with tall buildings and illuminated windows at night.",
    ]

    text_embeddings = {
        description: np.array(
            service.encode_text(description)
        )
        for description in descriptions
    }

    print("\nRunning image-text similarity experiment...\n")

    for image_name, image in images.items():

        image_embedding = np.array(
            service.analyze_image(image).image_embedding
        )

        results = []

        for description, text_embedding in text_embeddings.items():

            similarity = float(
                np.dot(image_embedding, text_embedding)
            )

            results.append((description, similarity))

        results.sort(
            key=lambda item: item[1],
            reverse=True,
        )

        print("=" * 75)
        print(f"IMAGE: {image_name}")
        print("-" * 75)

        for rank, (description, score) in enumerate(results, start=1):
            print(f"{rank}. Similarity: {score:.4f}")
            print(f"   Description: {description}")

        print(f"\nPredicted match: {results[0][0]}\n")


if __name__ == "__main__":
    main()
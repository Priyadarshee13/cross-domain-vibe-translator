import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

import time
from pathlib import Path

from PIL import Image, ImageDraw

from app.services.image_service import ImageService


def create_test_image():
    image = Image.new("RGB", (640, 480), (135, 190, 220))
    draw = ImageDraw.Draw(image)

    # Green ground
    draw.rectangle((0, 300, 640, 480), fill=(65, 130, 65))

    # Sun
    draw.ellipse((450, 50, 550, 150), fill=(255, 210, 70))

    # Tree
    draw.rectangle((150, 200, 180, 350), fill=(100, 65, 35))
    draw.ellipse((90, 120, 240, 270), fill=(35, 110, 45))

    # House
    draw.rectangle((350, 220, 500, 350), fill=(190, 110, 75))
    draw.polygon(
        [(330, 220), (425, 140), (520, 220)],
        fill=(100, 45, 40),
    )

    output_path = BACKEND_DIR / "scripts" / "test_landscape.png"
    image.save(output_path)

    return output_path


def main():
    print("\nLoading OpenCLIP model...")

    start = time.perf_counter()

    image_service = ImageService.from_pretrained(
        device="cpu"
    )

    load_time = time.perf_counter() - start

    print(f"Model loaded in {load_time:.2f} seconds")

    image_path = create_test_image()

    print("\nAnalyzing test image...")

    start = time.perf_counter()

    result = image_service.analyze_image(image_path)

    analysis_time = time.perf_counter() - start

    print(f"Analysis completed in {analysis_time:.2f} seconds")

    print("\nIMAGE INFORMATION")
    print("-------------------------")
    print("Dimensions:", result.image_width, "x", result.image_height)
    print("Embedding dimensions:", len(result.image_embedding))

    print("\nUVR FEATURES")
    print("-------------------------")

    for feature, value in result.uvr_profile.features.model_dump().items():
        print(f"{feature:15}: {value}")

    print("\nCONFIDENCE")
    print("-------------------------")

    for feature, value in result.uvr_profile.confidence.model_dump().items():
        print(f"{feature:15}: {value}")

    print("\nVISUAL FEATURES")
    print("-------------------------")
    print(result.visual_features.model_dump())

    print("\nMODEL METADATA")
    print("-------------------------")
    print(result.uvr_profile.metadata.model_dump())

    print("\nImage Analyzer real-model test completed.")


if __name__ == "__main__":
    main()


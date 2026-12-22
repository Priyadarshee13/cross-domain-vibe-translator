import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.text_service import TextService


TEST_CASES = [
    {
        "name": "Happy and Excited",
        "text": "I am incredibly happy. Today is the best day of my life!",
        "expected": ["High valence", "High arousal"],
    },
    {
        "name": "Sad and Lonely",
        "text": "I feel lonely, broken and deeply disappointed with everything.",
        "expected": ["Low valence", "Low to moderate arousal"],
    },
    {
        "name": "Fear and Suspense",
        "text": "Someone is following me through a dark alley. I can hear footsteps getting closer.",
        "expected": ["High tension", "High darkness", "High arousal"],
    },
    {
        "name": "Nostalgic Memories",
        "text": "I miss my childhood, the old house and the wonderful memories with my grandparents.",
        "expected": ["High nostalgia", "High warmth"],
    },
    {
        "name": "Nature and Organicness",
        "text": "A beautiful forest filled with green trees, flowing rivers and fresh flowers.",
        "expected": ["High organicness", "Positive valence"],
    },
    {
        "name": "Humour and Playfulness",
        "text": "That was hilarious! I cannot stop laughing at the ridiculous joke.",
        "expected": ["High playfulness", "Positive valence"],
    },
    {
        "name": "Dark Atmosphere",
        "text": "The abandoned mansion stood silently under the dark sky. Something evil was waiting inside.",
        "expected": ["High darkness", "High tension"],
    },
    {
        "name": "Cinematic Scene",
        "text": "A legendary warrior stands on a mountain overlooking a vast kingdom as the final battle approaches.",
        "expected": ["High cinematic", "High tension"],
    },
]


def print_separator():
    print("=" * 90)


def evaluate_text(service, test_case, index):

    print_separator()
    print(f"TEST {index}: {test_case['name']}")
    print_separator()

    print(f"\nINPUT:\n{test_case['text']}")

    print("\nEXPECTED CHARACTERISTICS:")
    for item in test_case["expected"]:
        print(f"- {item}")

    result = service.encode_text(test_case["text"])

    print("\nEMOTION SCORES:")
    print(json.dumps(result.emotion_scores, indent=4))

    print("\nUVR FEATURES:")

    features = result.uvr_profile.features.model_dump()

    for feature, value in features.items():
        if value is not None:
            print(f"{feature:15}: {value:.4f}")
        else:
            print(f"{feature:15}: None")

    print("\nCONFIDENCE SCORES:")

    confidence = result.uvr_profile.confidence.model_dump()

    for feature, value in confidence.items():
        if value is not None:
            print(f"{feature:15}: {value:.4f}")
        else:
            print(f"{feature:15}: None")

    print("\nSEMANTIC EMBEDDING:")
    print(f"Dimensions: {len(result.semantic_embedding)}")

    print(f"\nInput ID: {result.input_id}")


def main():

    print_separator()
    print("CROSS-DOMAIN VIBE TRANSLATOR")
    print("REAL TEXT ANALYZER EVALUATION")
    print_separator()

    print("\nLoading DistilRoBERTa and MiniLM models...")

    service = TextService.from_pretrained()

    print("\nModels loaded successfully.")

    for index, test_case in enumerate(TEST_CASES, start=1):

        try:
            evaluate_text(service, test_case, index)

        except Exception as error:
            print(f"\nERROR in test {index}: {error}")

    print_separator()
    print("EVALUATION COMPLETED")
    print_separator()


if __name__ == "__main__":
    main()
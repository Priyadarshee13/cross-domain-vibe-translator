import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.text_service import TextService


CONTRAST_PAIRS = {
    "valence": {
        "positive": "I feel incredibly happy, loved and excited about life.",
        "negative": "I feel miserable, lonely and deeply disappointed with life.",
    },
    "arousal": {
        "positive": "My heart is racing and I am bursting with excitement.",
        "negative": "I am sitting quietly, feeling sleepy and completely relaxed.",
    },
    "dominance": {
        "positive": "I am confident, powerful and completely in control.",
        "negative": "I feel helpless, powerless and unable to make decisions.",
    },
    "warmth": {
        "positive": "My family welcomed me with love, kindness and affection.",
        "negative": "Everyone treated me coldly, with hostility and indifference.",
    },
    "darkness": {
        "positive": "An abandoned mansion stood beneath a gloomy, frightening sky.",
        "negative": "A beautiful sunny garden was filled with colourful flowers.",
    },
    "tension": {
        "positive": "Someone is following me and I fear something terrible will happen.",
        "negative": "I am relaxing peacefully beside a quiet lake.",
    },
    "organicness": {
        "positive": "A beautiful forest contains trees, rivers, flowers and wildlife.",
        "negative": "A massive factory contains machines, computers and steel structures.",
    },
    "nostalgia": {
        "positive": "I miss my childhood and the wonderful memories of my grandparents.",
        "negative": "I am excited about my future plans and upcoming opportunities.",
    },
    "playfulness": {
        "positive": "Everyone is laughing, telling jokes and enjoying hilarious moments.",
        "negative": "Everyone is discussing serious matters in a formal meeting.",
    },
    "cinematic": {
        "positive": "A legendary warrior stands before an enormous kingdom as an epic battle approaches.",
        "negative": "A person is writing a routine daily report at an office desk.",
    },
}


def get_features(result):
    return result.uvr_profile.features.model_dump()


def main():
    print("=" * 85)
    print("CROSS-DOMAIN VIBE TRANSLATOR")
    print("SEMANTIC CONTRAST EVALUATION V1")
    print("=" * 85)

    print("\nLoading AI models...")

    service = TextService.from_pretrained()

    print("\nModels loaded successfully.")

    results = []

    for feature, pair in CONTRAST_PAIRS.items():

        print("\n" + "=" * 85)
        print(f"FEATURE: {feature.upper()}")
        print("=" * 85)

        positive_result = service.encode_text(pair["positive"])
        negative_result = service.encode_text(pair["negative"])

        positive_features = get_features(positive_result)
        negative_features = get_features(negative_result)

        positive_score = positive_features[feature]
        negative_score = negative_features[feature]

        difference = positive_score - negative_score

        passed = difference >= 0.15

        results.append({
            "feature": feature,
            "positive": positive_score,
            "negative": negative_score,
            "difference": difference,
            "passed": passed,
        })

        print(f"\nPositive input: {pair['positive']}")
        print(f"Positive score: {positive_score:.4f}")

        print(f"\nNegative input: {pair['negative']}")
        print(f"Negative score: {negative_score:.4f}")

        print(f"\nContrast difference: {difference:.4f}")

        print("RESULT:", "PASS" if passed else "NEEDS IMPROVEMENT")

    print("\n" + "=" * 85)
    print("FINAL EVALUATION SUMMARY")
    print("=" * 85)

    passed_count = sum(item["passed"] for item in results)

    print(
        f"\n{'FEATURE':<18}"
        f"{'POSITIVE':<13}"
        f"{'NEGATIVE':<13}"
        f"{'DIFFERENCE':<13}"
        f"{'RESULT'}"
    )

    print("-" * 75)

    for item in results:
        print(
            f"{item['feature']:<18}"
            f"{item['positive']:<13.4f}"
            f"{item['negative']:<13.4f}"
            f"{item['difference']:<13.4f}"
            f"{'PASS' if item['passed'] else 'FAIL'}"
        )

    print("-" * 75)

    print(f"\nPassed: {passed_count}/{len(results)}")
    print(f"Failed: {len(results) - passed_count}/{len(results)}")

    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()
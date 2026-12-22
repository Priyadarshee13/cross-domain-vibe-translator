import sys
import json
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.text_service import TextService


DATASET = {
    "happy": [
        "I feel incredibly happy today.",
        "Winning the competition made my entire week.",
        "I am excited about the wonderful news.",
        "Spending time with my friends makes me smile.",
        "Today has been one of the best days of my life.",
        "I cannot stop smiling after hearing the good news.",
        "Everything feels amazing and full of possibilities.",
        "I am grateful for all the beautiful things in my life.",
        "The celebration filled everyone with happiness.",
        "I feel cheerful, energetic, and optimistic about tomorrow."
    ],

    "sad": [
        "I feel lonely and empty inside.",
        "I miss the people who are no longer with me.",
        "Nothing seems to make me happy anymore.",
        "The memories make me feel deeply sad.",
        "I wish things had turned out differently.",
        "I feel disappointed and emotionally exhausted.",
        "The quiet room reminds me of everything I lost.",
        "I cannot stop thinking about that painful goodbye.",
        "Today feels heavy and difficult to get through.",
        "I feel like crying but cannot explain why."
    ],

    "anger": [
        "I am furious about the unfair treatment.",
        "It makes me angry when people refuse to listen.",
        "I cannot tolerate this disrespect anymore.",
        "The situation is completely unacceptable.",
        "I am frustrated because nobody takes responsibility.",
        "His behavior made me extremely irritated.",
        "I am tired of dealing with these repeated mistakes.",
        "That decision was unfair and completely unnecessary.",
        "I strongly disagree with what happened.",
        "The constant interruptions are driving me crazy."
    ],

    "fear": [
        "I am terrified of what might happen next.",
        "Walking alone in the dark makes me nervous.",
        "I fear that something terrible is about to happen.",
        "My heart races whenever I hear strange noises.",
        "I feel anxious about the uncertain future.",
        "The possibility of losing everything scares me.",
        "I am worried about the dangerous situation.",
        "Something about this place makes me uncomfortable.",
        "I feel nervous before entering the abandoned building.",
        "The sudden silence made everyone feel uneasy."
    ],

    "nature": [
        "Birds sing peacefully in the green forest.",
        "The sunlight passes gently through the trees.",
        "Fresh flowers bloom beside the flowing river.",
        "The mountains are covered with lush green vegetation.",
        "A gentle breeze moves through the tall grass.",
        "The forest smells fresh after the rainfall.",
        "Clear water flows between the rocks.",
        "The garden is filled with colourful flowers.",
        "Wild animals move quietly through the forest.",
        "The peaceful landscape is surrounded by trees and hills."
    ],

    "nostalgia": [
        "I miss playing outside with my childhood friends.",
        "That old photograph reminds me of my school days.",
        "I wish I could visit my childhood home again.",
        "The familiar smell reminds me of my grandmother.",
        "Those songs take me back to simpler times.",
        "I often remember the summers spent with my cousins.",
        "The old playground brings back so many memories.",
        "I miss the days when everything felt simple.",
        "Looking through my childhood albums makes me emotional.",
        "That familiar street reminds me of my younger years."
    ],

    "playfulness": [
        "We spent the afternoon laughing at silly jokes.",
        "His funny expressions made everyone laugh.",
        "Let's play a ridiculous game and have some fun.",
        "She enjoys making harmless jokes with her friends.",
        "Everyone was laughing during the playful conversation.",
        "The children chased each other around the garden.",
        "He made a hilarious joke at the perfect moment.",
        "We decided to turn the boring task into a fun challenge.",
        "Their conversation was full of jokes and laughter.",
        "I love playful conversations that make people smile."
    ],

    "cinematic": [
        "A lone figure walks through the foggy city at midnight.",
        "The camera slowly moves toward the abandoned mansion.",
        "Golden sunlight illuminates the battlefield.",
        "A dramatic storm approaches the isolated village.",
        "The final scene fades into complete darkness.",
        "A mysterious character stands beneath the flickering streetlight.",
        "The enormous mountains rise behind the ancient castle.",
        "A dramatic silence fills the empty theatre.",
        "The scene unfolds beneath a blood-red sunset.",
        "A distant silhouette disappears into the mist."
    ],

    "neutral": [
        "The meeting starts at ten in the morning.",
        "There are five books on the table.",
        "The train arrives at the station every hour.",
        "I bought groceries from the nearby shop.",
        "The computer needs a software update.",
        "The classroom has thirty students.",
        "Water boils at approximately one hundred degrees Celsius.",
        "The assignment must be submitted on Friday.",
        "The library closes at eight in the evening.",
        "My phone battery is currently at sixty percent."
    ],

    "sarcasm_ambiguity": [
        "Wonderful, another assignment to finish tonight.",
        "I just love waiting for hours without any updates.",
        "What a brilliant idea, completely wasting everyone's time.",
        "I am fine, everything is absolutely perfect.",
        "That was exactly what I needed today.",
        "Some days are good, and some days are difficult.",
        "I do not know whether to laugh or cry.",
        "It was an interesting experience, to say the least.",
        "Maybe things will improve, or maybe they will not.",
        "I expected something different, but here we are."
    ]
}


EXPECTED_FEATURES = {
    "happy": {
        "valence": 0.9,
        "arousal": 0.75,
        "warmth": 0.8
    },
    "sad": {
        "valence": 0.1,
        "arousal": 0.2,
        "darkness": 0.7
    },
    "anger": {
        "valence": 0.1,
        "arousal": 0.85,
        "tension": 0.8
    },
    "fear": {
        "valence": 0.1,
        "arousal": 0.9,
        "tension": 0.85
    },
    "nature": {
        "organicness": 0.9,
        "warmth": 0.7
    },
    "nostalgia": {
        "nostalgia": 0.9
    },
    "playfulness": {
        "playfulness": 0.9
    },
    "cinematic": {
        "cinematic": 0.9
    },
    "neutral": {
        "valence": 0.5,
        "arousal": 0.2
    }
}


def create_dataset():
    dataset = []

    for category, sentences in DATASET.items():
        for index, sentence in enumerate(sentences, start=1):
            dataset.append({
                "id": f"{category}_{index:02d}",
                "category": category,
                "text": sentence,
                "expected_features": EXPECTED_FEATURES.get(category),
                "evaluation_type": (
                    "exploratory"
                    if category == "sarcasm_ambiguity"
                    else "scored"
                )
            })

    return dataset


def main():
    dataset = create_dataset()

    dataset_path = Path(__file__).with_name(
        "semantic_eval_dataset.json"
    )

    with open(dataset_path, "w", encoding="utf-8") as file:
        json.dump(dataset, file, indent=4, ensure_ascii=False)

    print(f"Dataset created: {dataset_path}")
    print(f"Total sentences: {len(dataset)}")

    print("\nLoading Text Analyzer...")
    service = TextService.from_pretrained()

    results = []
    category_results = defaultdict(list)
    feature_errors = defaultdict(list)

    print("\nEvaluating sentences...\n")

    for index, item in enumerate(dataset, start=1):

        result = service.encode_text(item["text"])
        features = result.uvr_profile.features.model_dump()

        record = {
            "id": item["id"],
            "category": item["category"],
            "text": item["text"],
            "features": features
        }

        results.append(record)
        category_results[item["category"]].append(features)

        expected = item["expected_features"]

        if expected:
            for feature, expected_value in expected.items():
                actual_value = features[feature]
                error = abs(actual_value - expected_value)
                feature_errors[feature].append(error)

        print(
            f"[{index:03d}/{len(dataset)}] "
            f"{item['category']}: {item['text'][:65]}"
        )

    print("\n========== FEATURE EVALUATION ==========")

    total_errors = []

    for feature, errors in feature_errors.items():
        average_error = sum(errors) / len(errors)
        total_errors.extend(errors)

        print(
            f"{feature:15s} "
            f"MAE: {average_error:.4f} "
            f"Samples: {len(errors)}"
        )

    if total_errors:
        overall_mae = sum(total_errors) / len(total_errors)
        print(f"\nOverall MAE: {overall_mae:.4f}")

    print("\n========== CATEGORY AVERAGES ==========")

    for category, samples in category_results.items():
        print(f"\n{category.upper()}")

        feature_names = samples[0].keys()

        for feature in feature_names:
            values = [
                sample[feature]
                for sample in samples
                if sample[feature] is not None
            ]

            if values:
                average = sum(values) / len(values)
                print(f"  {feature:15s}: {average:.4f}")

    output_path = Path(__file__).with_name(
        "full_dataset_results.json"
    )

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)

    print("\n========================================")
    print("Evaluation completed.")
    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()

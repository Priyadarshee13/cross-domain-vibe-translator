from uuid import uuid4
from typing import Callable

import numpy as np
from pydantic import BaseModel, ConfigDict

from transformers import pipeline
from sentence_transformers import SentenceTransformer

from app.models.uvr import (
    UVRProfile,
    VibeFeatures,
    VibeConfidence,
    VibeMetadata,
)


EMOTION_MODEL = "j-hartmann/emotion-english-distilroberta-base"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


EMOTION_VALENCE = {
    "anger": -0.75,
    "disgust": -0.70,
    "fear": -0.85,
    "joy": 0.90,
    "neutral": 0.0,
    "sadness": -0.80,
    "surprise": 0.20,
}

EMOTION_AROUSAL = {
    "anger": 0.85,
    "disgust": 0.35,
    "fear": 0.90,
    "joy": 0.75,
    "neutral": 0.10,
    "sadness": 0.20,
    "surprise": 0.80,
}


FEATURE_REFERENCES = {
    "dominance": {
        "positive": [
            "I feel confident, powerful, in control and capable.",
            "I am determined and assertive.",
        ],
        "negative": [
            "I feel helpless, powerless and unable to control anything.",
            "I feel defeated and vulnerable.",
        ],
    },
    "warmth": {
        "positive": [
            "The message expresses kindness, affection, care and compassion.",
            "The language feels friendly, welcoming and emotionally warm.",
        ],
        "negative": [
            "The message feels cold, distant, unfriendly and emotionally detached.",
            "The language expresses hostility and indifference.",
        ],
    },
    "darkness": {
        "positive": [
            "The text describes gloomy, bleak, disturbing or threatening themes.",
            "The atmosphere feels sinister, tragic and dark.",
        ],
        "negative": [
            "The text describes bright, hopeful, cheerful and uplifting themes.",
            "The atmosphere feels light and positive.",
        ],
    },
    "tension": {
        "positive": [
            "The text expresses suspense, anxiety, urgency and emotional conflict.",
            "The situation feels stressful, uncertain and threatening.",
        ],
        "negative": [
            "The text expresses peace, relaxation, safety and emotional calm.",
            "The situation feels comfortable and free from pressure.",
        ],
    },
    "organicness": {
        "positive": [
            "The text describes nature, forests, plants, earth and natural materials.",
            "The atmosphere feels earthy, organic and connected to nature.",
        ],
        "negative": [
            "The text describes machines, technology, factories and artificial materials.",
            "The atmosphere feels synthetic, mechanical and industrial.",
        ],
    },
    "nostalgia": {
        "positive": [
            "The text expresses longing for childhood, old memories and the past.",
            "The message feels sentimental and reminds someone of earlier times.",
        ],
        "negative": [
            "The text focuses on new experiences, future plans and unfamiliar things.",
            "The message is about the present without references to memories.",
        ],
    },
    "playfulness": {
        "positive": [
            "The text is humorous, playful, fun, cheerful and lighthearted.",
            "The message expresses teasing, jokes and amusing situations.",
        ],
        "negative": [
            "The text is serious, formal, solemn and emotionally restrained.",
            "The message avoids humour and playful expression.",
        ],
    },
    "cinematic": {
        "positive": [
            "The text describes dramatic scenes, vivid imagery and film-like atmosphere.",
            "The message feels epic, atmospheric and visually evocative.",
        ],
        "negative": [
            "The text is plain, factual, routine and without dramatic imagery.",
            "The message is a simple everyday statement.",
        ],
    },
}


class TextAnalysisResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input_id: str
    emotion_scores: dict[str, float]
    uvr_profile: UVRProfile
    semantic_embedding: list[float]


class TextService:

    def __init__(
        self,
        emotion_model: Callable,
        embedding_model,
    ):
        self.emotion_model = emotion_model
        self.embedding_model = embedding_model

        self.reference_embeddings = {}

        for feature, references in FEATURE_REFERENCES.items():
            positive = self.embedding_model.encode(
                references["positive"],
                normalize_embeddings=True,
                convert_to_numpy=True,
            )

            negative = self.embedding_model.encode(
                references["negative"],
                normalize_embeddings=True,
                convert_to_numpy=True,
            )

            self.reference_embeddings[feature] = {
                "positive": np.mean(positive, axis=0),
                "negative": np.mean(negative, axis=0),
            }

    @classmethod
    def from_pretrained(cls):
        emotion_model = pipeline(
            "text-classification",
            model=EMOTION_MODEL,
            device=-1,
            top_k=None,
        )

        embedding_model = SentenceTransformer(
            EMBEDDING_MODEL,
            device="cpu",
        )

        return cls(
            emotion_model=emotion_model,
            embedding_model=embedding_model,
        )

    def _get_emotion_scores(self, text: str) -> dict[str, float]:
        result = self.emotion_model(text)

        if result and isinstance(result[0], list):
            result = result[0]

        scores = {
            item["label"].lower(): float(item["score"])
            for item in result
        }

        if not scores or any(not np.isfinite(v) for v in scores.values()):
            raise ValueError("Emotion model returned invalid scores.")

        total = sum(scores.values())

        if total <= 0:
            raise ValueError("Emotion model returned zero total score.")

        return {
            label: score / total
            for label, score in scores.items()
        }

    def _calculate_affect(
        self,
        emotion_scores: dict[str, float],
    ) -> tuple[float, float, float]:

        valence = sum(
            emotion_scores[label] * EMOTION_VALENCE[label]
            for label in emotion_scores
        )

        arousal = sum(
            emotion_scores[label] * EMOTION_AROUSAL[label]
            for label in emotion_scores
        )

        valence = (valence + 1) / 2

        scores = np.array(list(emotion_scores.values()))
        entropy = -np.sum(scores * np.log(scores + 1e-12))
        max_entropy = np.log(len(scores))

        certainty = 1 - (entropy / max_entropy) if max_entropy > 0 else 0

        return (
            float(np.clip(valence, 0, 1)),
            float(np.clip(arousal, 0, 1)),
            float(np.clip(certainty, 0, 1)),
        )

    def _calculate_semantic_features(
        self,
        embedding: np.ndarray,
    ) -> tuple[dict[str, float], dict[str, float]]:

        features = {}
        confidence = {}

        for feature, references in self.reference_embeddings.items():

            positive_similarity = float(
                np.dot(embedding, references["positive"])
            )

            negative_similarity = float(
                np.dot(embedding, references["negative"])
            )

            difference = positive_similarity - negative_similarity

            features[feature] = float(
                np.clip((difference + 1) / 2, 0, 1)
            )

            confidence[feature] = float(
                np.clip(abs(difference), 0, 1)
            )

        return features, confidence

    def encode_text(self, text: str) -> TextAnalysisResult:

        if not isinstance(text, str):
            raise TypeError("Input must be a string.")

        text = text.strip()

        if not text:
            raise ValueError("Input text cannot be empty.")

        emotion_scores = self._get_emotion_scores(text)

        valence, arousal, affect_confidence = self._calculate_affect(
            emotion_scores
        )

        embedding = self.embedding_model.encode(
            text,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        embedding = np.asarray(embedding, dtype=np.float32)

        semantic_features, semantic_confidence = (
            self._calculate_semantic_features(embedding)
        )

        features = VibeFeatures(
            valence=valence,
            arousal=arousal,
            dominance=semantic_features["dominance"],
            warmth=semantic_features["warmth"],
            darkness=semantic_features["darkness"],
            tension=semantic_features["tension"],
            organicness=semantic_features["organicness"],
            nostalgia=semantic_features["nostalgia"],
            playfulness=semantic_features["playfulness"],
            cinematic=semantic_features["cinematic"],
        )

        confidence = VibeConfidence(
            valence=affect_confidence,
            arousal=affect_confidence,
            dominance=semantic_confidence["dominance"],
            warmth=semantic_confidence["warmth"],
            darkness=semantic_confidence["darkness"],
            tension=semantic_confidence["tension"],
            organicness=semantic_confidence["organicness"],
            nostalgia=semantic_confidence["nostalgia"],
            playfulness=semantic_confidence["playfulness"],
            cinematic=semantic_confidence["cinematic"],
        )

        input_id = str(uuid4())

        profile = UVRProfile(
            input_id=input_id,
            modality="text",
            features=features,
            confidence=confidence,
            metadata=VibeMetadata(
                model_name=f"{EMOTION_MODEL} + {EMBEDDING_MODEL}",
                model_version="initial",
                processing_status="completed",
            ),
        )

        return TextAnalysisResult(
            input_id=input_id,
            emotion_scores=emotion_scores,
            uvr_profile=profile,
            semantic_embedding=embedding.tolist(),
        )
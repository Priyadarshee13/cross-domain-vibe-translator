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
            "I feel confident, powerful, and completely in control.",
            "I am determined, assertive, and capable of overcoming challenges.",
            "I have authority and influence over the situation.",
            "I feel strong, independent, and self-assured.",
            "I am fearless and ready to take responsibility.",
            "I feel victorious, commanding, and in control of my decisions.",
        ],
        "negative": [
            "I feel helpless, powerless, and unable to control anything.",
            "I feel defeated, weak, and vulnerable.",
            "I have no influence over what is happening around me.",
            "I feel insecure, uncertain, and dependent on others.",
            "I am overwhelmed and unable to make decisions.",
            "I feel trapped, submissive, and completely powerless.",
        ],
    },

    "warmth": {
        "positive": [
            "The message expresses kindness, affection, care, and compassion.",
            "The language feels friendly, welcoming, and emotionally warm.",
            "I feel loved, accepted, supported, and appreciated.",
            "The atmosphere is comforting, peaceful, and full of affection.",
            "The message expresses empathy, friendship, and genuine human connection.",
            "The scene feels cozy, intimate, gentle, and emotionally comforting.",
        ],
        "negative": [
            "The message feels cold, distant, unfriendly, and emotionally detached.",
            "The language expresses hostility, indifference, and rejection.",
            "I feel isolated, unwanted, ignored, and emotionally disconnected.",
            "The atmosphere is harsh, unpleasant, and uncomfortable.",
            "The message expresses cruelty, resentment, and lack of compassion.",
            "The scene feels sterile, cold, distant, and unwelcoming.",
        ],
    },

    "darkness": {
        "positive": [
            "The text describes gloomy, bleak, disturbing, or threatening themes.",
            "The atmosphere feels sinister, tragic, and dark.",
            "The scene is filled with shadows, fear, danger, and mystery.",
            "The story describes evil, death, destruction, and despair.",
            "The environment feels haunted, abandoned, and frightening.",
            "The mood is grim, depressing, unsettling, and ominous.",
        ],
        "negative": [
            "The text describes bright, hopeful, cheerful, and uplifting themes.",
            "The atmosphere feels light, joyful, and positive.",
            "The scene is filled with sunlight, happiness, and beautiful colours.",
            "The story describes hope, celebration, peace, and new beginnings.",
            "The environment feels welcoming, bright, and cheerful.",
            "The mood is optimistic, pleasant, refreshing, and uplifting.",
        ],
    },

    "tension": {
        "positive": [
            "Someone is following me and I am afraid something terrible will happen.",
            "The situation is suspenseful, stressful, and full of uncertainty.",
            "A dangerous confrontation is approaching and nobody knows what will happen.",
            "I am anxious, nervous, and constantly expecting something bad.",
            "The scene is filled with urgency, conflict, pressure, and anticipation.",
            "A frightening event is about to happen and the characters are struggling to survive.",
        ],
        "negative": [
            "I feel completely relaxed, peaceful, and free from worries.",
            "The situation is safe, comfortable, and predictable.",
            "Everyone is calm and there is no danger or conflict.",
            "I am enjoying a quiet afternoon without any pressure.",
            "The atmosphere is peaceful, soothing, and stress-free.",
            "Nothing urgent is happening and everyone feels comfortable.",
        ],
    },

    "organicness": {
        "positive": [
            "The text describes forests, trees, plants, rivers, and natural landscapes.",
            "The environment is filled with flowers, soil, mountains, and wildlife.",
            "The atmosphere feels earthy, organic, and connected to nature.",
            "The scene describes natural materials such as wood, leaves, and stone.",
            "The landscape contains flowing water, green vegetation, and fresh air.",
            "The environment is untouched wilderness with natural beauty.",
        ],
        "negative": [
            "The text describes machines, factories, computers, and industrial technology.",
            "The environment is filled with artificial materials and synthetic objects.",
            "The atmosphere feels mechanical, industrial, and manufactured.",
            "The scene describes concrete buildings, steel structures, and machinery.",
            "The landscape contains roads, power plants, and industrial infrastructure.",
            "The environment is dominated by digital devices and artificial systems.",
        ],
    },

    "nostalgia": {
        "positive": [
            "I miss my childhood and the wonderful memories from the past.",
            "The old house reminds me of my grandparents and family memories.",
            "I wish I could return to those beautiful days from years ago.",
            "The familiar music brings back memories of my younger days.",
            "I feel sentimental when remembering old friends and forgotten places.",
            "The past feels precious and I deeply miss those earlier moments.",
        ],
        "negative": [
            "I am excited about future opportunities and new experiences.",
            "I am planning my goals for the coming years.",
            "I am discovering unfamiliar places and meeting new people.",
            "My attention is focused entirely on the present moment.",
            "I am interested in upcoming technology and future developments.",
            "I am preparing for tomorrow without thinking about the past.",
        ],
    },

    "playfulness": {
        "positive": [
            "That joke was hilarious and I cannot stop laughing.",
            "The situation is funny, amusing, and full of playful moments.",
            "Everyone is joking, teasing, smiling, and having fun together.",
            "The message is humorous, witty, silly, and lighthearted.",
            "The children are playing games and laughing joyfully.",
            "The conversation is full of jokes, laughter, and cheerful humour.",
        ],
        "negative": [
            "The message is serious, formal, and emotionally restrained.",
            "The situation requires discipline, concentration, and professional behaviour.",
            "The conversation discusses a difficult problem without humour.",
            "Everyone is focused on their responsibilities and tasks.",
            "The subject is solemn, sensitive, and requires serious attention.",
            "The language is factual, professional, and completely humourless.",
        ],
    },

    "cinematic": {
        "positive": [
            "A legendary warrior stands on a mountain overlooking a vast kingdom.",
            "The scene feels like an epic movie with dramatic visuals and atmosphere.",
            "A powerful battle is approaching as the sky darkens over the kingdom.",
            "The story describes breathtaking landscapes and dramatic events.",
            "The scene is visually spectacular, emotional, and larger than life.",
            "A mysterious character walks through a beautiful landscape in a dramatic film-like scene.",
        ],
        "negative": [
            "The text describes an ordinary daily routine without dramatic events.",
            "The message contains simple factual information and basic instructions.",
            "The scene describes an everyday activity in a plain and direct manner.",
            "The writing is practical, routine, and without visual description.",
            "The message discusses ordinary tasks and common situations.",
            "The description is straightforward, technical, and without dramatic atmosphere.",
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

            positive_centroid = np.mean(positive, axis=0)
            negative_centroid = np.mean(negative, axis=0)

            positive_centroid = positive_centroid / (
                np.linalg.norm(positive_centroid) + 1e-12
            )
            negative_centroid = negative_centroid / (
                np.linalg.norm(negative_centroid) + 1e-12
            )

            self.reference_embeddings[feature] = {
                "positive": positive_centroid.astype(np.float32),
                "negative": negative_centroid.astype(np.float32),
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

        embedding = np.asarray(embedding, dtype=np.float32)
        embedding = embedding / (np.linalg.norm(embedding) + 1e-12)

        temperature = 0.1
        confidence_scale = 0.15

        for feature, references in self.reference_embeddings.items():

            positive_similarity = float(
                np.dot(embedding, references["positive"])
            )

            negative_similarity = float(
                np.dot(embedding, references["negative"])
            )

            difference = positive_similarity - negative_similarity

            score = 1.0 / (
                1.0 + np.exp(
                    -np.clip(difference / temperature, -50, 50)
                )
            )

            strength = np.tanh(
                abs(difference) / confidence_scale
            )

            features[feature] = float(np.clip(score, 0, 1))
            confidence[feature] = float(np.clip(strength, 0, 1))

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
                model_version="semantic-scoring-v3",
                processing_status="completed",
            ),
        )

        return TextAnalysisResult(
            input_id=input_id,
            emotion_scores=emotion_scores,
            uvr_profile=profile,
            semantic_embedding=embedding.tolist(),
        )
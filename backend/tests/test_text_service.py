import numpy as np
import pytest

from app.services.text_service import TextService


class MockEmotionModel:
    def __call__(self, text):
        return [[
            {"label": "joy", "score": 0.80},
            {"label": "neutral", "score": 0.10},
            {"label": "sadness", "score": 0.10},
            {"label": "anger", "score": 0.0},
            {"label": "fear", "score": 0.0},
            {"label": "disgust", "score": 0.0},
            {"label": "surprise", "score": 0.0},
        ]]


class MockEmbeddingModel:
    def encode(
        self,
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ):
        if isinstance(texts, str):
            return np.ones(384, dtype=np.float32) / np.sqrt(384)

        return np.tile(
            np.ones(384, dtype=np.float32) / np.sqrt(384),
            (len(texts), 1),
        )


@pytest.fixture
def text_service():
    return TextService(
        emotion_model=MockEmotionModel(),
        embedding_model=MockEmbeddingModel(),
    )


def test_text_analysis_returns_valid_uvr(text_service):
    result = text_service.encode_text("I feel happy today.")

    assert result.uvr_profile.modality == "text"
    assert result.uvr_profile.schema_version == "2.0"
    assert result.uvr_profile.features.valence is not None
    assert result.uvr_profile.features.arousal is not None


def test_all_ten_features_are_populated(text_service):
    result = text_service.encode_text("I feel happy today.")

    features = result.uvr_profile.features.model_dump()

    assert len(features) == 10
    assert all(value is not None for value in features.values())


def test_all_features_are_between_zero_and_one(text_service):
    result = text_service.encode_text("A beautiful sunny day.")

    for value in result.uvr_profile.features.model_dump().values():
        assert 0 <= value <= 1


def test_semantic_embedding_has_384_dimensions(text_service):
    result = text_service.encode_text("A beautiful sunny day.")

    assert len(result.semantic_embedding) == 384


def test_empty_text_is_rejected(text_service):
    with pytest.raises(ValueError):
        text_service.encode_text("   ")


def test_non_string_input_is_rejected(text_service):
    with pytest.raises(TypeError):
        text_service.encode_text(123)


def test_confidence_values_are_valid(text_service):
    result = text_service.encode_text("I feel happy today.")

    for value in result.uvr_profile.confidence.model_dump().values():
        assert 0 <= value <= 1
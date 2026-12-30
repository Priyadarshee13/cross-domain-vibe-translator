from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.models.movie import MovieMetadata
from app.models.uvr import (
    UVRProfile,
    VibeFeatures,
    VibeConfidence,
    VibeMetadata,
)
from app.services.movie_service import MovieService


def create_text_result(input_id="text-1"):
    features = VibeFeatures(
        valence=0.8,
        arousal=0.6,
        dominance=0.7,
        warmth=0.8,
        darkness=0.2,
        tension=0.3,
        organicness=0.5,
        nostalgia=0.6,
        playfulness=0.4,
        cinematic=0.9,
    )

    confidence = VibeConfidence(
        valence=0.8,
        arousal=0.8,
        dominance=0.7,
        warmth=0.7,
        darkness=0.7,
        tension=0.7,
        organicness=0.7,
        nostalgia=0.7,
        playfulness=0.7,
        cinematic=0.9,
    )

    profile = UVRProfile(
        input_id=input_id,
        modality="text",
        features=features,
        confidence=confidence,
        metadata=VibeMetadata(
            model_name="mock-text-model",
            model_version="test",
            processing_status="completed",
        ),
    )

    return SimpleNamespace(
        input_id=input_id,
        uvr_profile=profile,
        semantic_embedding=[0.1, 0.2, 0.3],
    )


@pytest.fixture
def movie_service():
    text_service = MagicMock()
    text_service.encode_text.side_effect = [
        create_text_result(),
        create_text_result("audience-1"),
    ]

    return MovieService(text_service), text_service


def test_analyze_movie_without_reviews(movie_service):
    service, text_service = movie_service

    movie = MovieMetadata(
        title="Interstellar",
        overview="A journey through space and time.",
        genres=["Sci-Fi", "Drama"],
    )

    result = service.analyze_movie(movie)

    assert result.title == "Interstellar"
    assert result.intrinsic_uvr.modality == "movie"
    assert result.audience_uvr is None
    assert len(result.semantic_embedding) == 3

    text_service.encode_text.assert_called_once()


def test_analyze_movie_with_reviews(movie_service):
    service, text_service = movie_service

    movie = MovieMetadata(
        title="Interstellar",
        overview="A journey through space and time.",
        genres=["Sci-Fi", "Drama"],
        audience_reviews=[
            "An emotional masterpiece.",
            "A visually stunning experience.",
        ],
    )

    result = service.analyze_movie(movie)

    assert result.intrinsic_uvr.modality == "movie"
    assert result.audience_uvr is not None
    assert result.audience_uvr.modality == "movie"

    assert result.intrinsic_uvr.input_id != result.audience_uvr.input_id

    assert text_service.encode_text.call_count == 2

    intrinsic_text = text_service.encode_text.call_args_list[0].args[0]
    audience_text = text_service.encode_text.call_args_list[1].args[0]

    assert "Interstellar" in intrinsic_text
    assert "An emotional masterpiece." not in intrinsic_text
    assert "An emotional masterpiece." in audience_text


def test_movie_embedding_is_normalized_by_text_service(movie_service):
    service, _ = movie_service

    movie = MovieMetadata(
        title="Inception",
        overview="A dream within a dream.",
    )

    result = service.analyze_movie(movie)

    assert result.semantic_embedding == [0.1, 0.2, 0.3]


def test_movie_profile_has_correct_model_version(movie_service):
    service, _ = movie_service

    movie = MovieMetadata(
        title="The Dark Knight",
        overview="A crime thriller.",
    )

    result = service.analyze_movie(movie)

    assert result.intrinsic_uvr.metadata.model_version == "movie-analyzer-v1"
    assert result.intrinsic_uvr.metadata.processing_status == "completed"


def test_invalid_movie_input(movie_service):
    service, _ = movie_service

    with pytest.raises(TypeError):
        service.analyze_movie("Interstellar")


def test_movie_input_id_is_unique(movie_service):
    service, _ = movie_service

    movie = MovieMetadata(
        title="Inception",
        overview="A dream within a dream.",
    )

    first = service.analyze_movie(movie)
    second = service.analyze_movie(movie)

    assert first.input_id != second.input_id
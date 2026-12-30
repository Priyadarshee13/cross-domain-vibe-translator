import numpy as np

from app.models.movie import MovieMetadata
from app.models.uvr import VibeFeatures
from app.services.movie_service import MovieService


def test_real_movie_analysis():
    service = MovieService.from_pretrained()

    movie = MovieMetadata(
        title="Interstellar",
        overview=(
            "A team of astronauts travels through a wormhole "
            "in search of a new home for humanity. The story explores "
            "love, sacrifice, isolation, and the survival of mankind."
        ),
        genres=["Science Fiction", "Drama", "Adventure"],
        keywords=["space", "time travel", "humanity", "black hole"],
        tagline="Mankind was born on Earth. It was never meant to die here.",
        audience_reviews=[
            "An emotionally powerful and visually breathtaking masterpiece.",
            "A beautiful exploration of love, sacrifice, and human survival.",
        ],
    )

    result = service.analyze_movie(movie)

    assert result.title == "Interstellar"
    assert result.intrinsic_uvr.modality == "movie"
    assert result.audience_uvr is not None

    embedding = np.asarray(result.semantic_embedding)

    assert embedding.shape == (384,)
    assert np.isclose(np.linalg.norm(embedding), 1.0, atol=1e-4)

    for feature in VibeFeatures.model_fields:
        value = getattr(result.intrinsic_uvr.features, feature)
        confidence = getattr(result.intrinsic_uvr.confidence, feature)

        if value is not None:
            assert 0 <= value <= 1
            assert confidence is not None
            assert 0 <= confidence <= 1

    print("\nMovie:", result.title)
    print("Embedding dimensions:", embedding.shape[0])
    print("Embedding norm:", np.linalg.norm(embedding))
    print("Intrinsic UVR:", result.intrinsic_uvr.features.model_dump())
    print("Audience UVR:", result.audience_uvr.features.model_dump())


def test_movie_without_reviews():
    service = MovieService.from_pretrained()

    movie = MovieMetadata(
        title="Inception",
        overview="A thief enters people's dreams to steal information.",
        genres=["Science Fiction", "Thriller"],
    )

    result = service.analyze_movie(movie)

    assert result.audience_uvr is None
    assert result.intrinsic_uvr.modality == "movie"
    assert len(result.semantic_embedding) == 384
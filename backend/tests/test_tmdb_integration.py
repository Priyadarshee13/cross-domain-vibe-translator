import numpy as np

from app.models.uvr import VibeFeatures
from app.services.movie_service import MovieService
from app.services.tmdb_service import TMDBService


def test_tmdb_to_movie_analysis():

    tmdb_service = TMDBService()
    movie_service = MovieService.from_pretrained()

    movie_metadata = tmdb_service.get_movie_by_title(
        title="Interstellar",
        year=2014,
    )

    result = movie_service.analyze_movie(movie_metadata)

    embedding = np.asarray(result.semantic_embedding)

    assert result.title == "Interstellar"
    assert result.intrinsic_uvr.modality == "movie"
    assert result.audience_uvr is not None

    assert embedding.shape == (384,)
    assert np.isclose(np.linalg.norm(embedding), 1.0, atol=1e-4)

    for profile in [result.intrinsic_uvr, result.audience_uvr]:

        for feature in VibeFeatures.model_fields:
            value = getattr(profile.features, feature)
            confidence = getattr(profile.confidence, feature)

            if value is not None:
                assert 0 <= value <= 1
                assert confidence is not None
                assert 0 <= confidence <= 1

    print("\nTMDB → Movie Analyzer integration successful")
    print("Movie:", result.title)
    print("Genres:", movie_metadata.genres)
    print("Keywords:", len(movie_metadata.keywords))
    print("Audience reviews:", len(movie_metadata.audience_reviews))
    print("Embedding dimensions:", embedding.shape[0])
    print("Embedding norm:", np.linalg.norm(embedding))
    print("Intrinsic UVR:", result.intrinsic_uvr.features.model_dump())
    print("Audience UVR:", result.audience_uvr.features.model_dump())
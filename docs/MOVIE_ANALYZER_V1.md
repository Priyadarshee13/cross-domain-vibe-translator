# Movie Analyzer V1

## 1. Overview

The Movie Analyzer is a metadata-based component of the Cross-Domain Vibe Translator. It analyzes a movie's semantic and emotional characteristics and represents them using the Unified Vibe Representation (UVR).

Version 1 does not perform direct video or frame-level analysis. It uses structured movie metadata retrieved from The Movie Database (TMDB).

## 2. Architecture

The processing pipeline is:

1. Receive a movie title and optional release year through the API.
2. Retrieve movie metadata from TMDB.
3. Construct intrinsic movie text using the title, overview, genres, keywords, and tagline.
4. Process the intrinsic text using the existing Text Analyzer.
5. Generate an intrinsic UVR profile and semantic embedding.
6. If audience reviews are available, process them separately to generate an audience UVR profile.
7. Return both profiles and the intrinsic semantic embedding.

## 3. Data Source

TMDB provides the movie metadata.

The analyzer uses:
- Movie title
- Plot overview
- Genres
- Keywords
- Tagline
- Audience reviews, when available

TMDB credentials are stored in environment variables and must not be committed to the repository.

## 4. Unified Vibe Representation

The Movie Analyzer uses UVR schema version 2.0.

The ten UVR dimensions are:

- Valence
- Arousal
- Dominance
- Warmth
- Darkness
- Tension
- Organicness
- Nostalgia
- Playfulness
- Cinematic

Supported feature values are normalized between 0 and 1. Unsupported or unavailable values remain null.

## 5. Intrinsic and Audience Vibe

The analyzer maintains two separate profiles.

### Intrinsic UVR

Represents the semantic and emotional characteristics inferred from the movie's metadata, including its plot, genres, keywords, and tagline.

### Audience UVR

Represents characteristics inferred from available audience reviews.

Keeping these profiles separate allows the system to distinguish the movie's metadata-derived vibe from the vibe expressed in audience feedback.

## 6. Models and Embeddings

The Movie Analyzer reuses the existing TextService.

Models used by the Text Analyzer:

- j-hartmann/emotion-english-distilroberta-base
- sentence-transformers/all-MiniLM-L6-v2

The semantic embedding has 384 dimensions.

The embedding is normalized before being returned.

Movie embeddings use the same MiniLM embedding space as text embeddings. They should not be directly compared with OpenCLIP image embeddings or CLAP audio embeddings because those models use different embedding spaces.

Cross-modal matching should use UVR features rather than assuming raw embeddings are interchangeable.

## 7. API Integration

Endpoint:

`POST /analyze/movie`

Request fields:

- `title`: Movie title
- `year`: Optional release year

The endpoint retrieves metadata through TMDB and passes it to the MovieService.

The response contains:

- Input ID
- Movie title
- Intrinsic UVR profile
- Audience UVR profile, when available
- Semantic embedding
- Modality
- Data source

## 8. Implementation Files

Core files:

- `app/models/movie.py` - Movie metadata validation model
- `app/models/uvr.py` - Shared UVR schema
- `app/services/movie_service.py` - Movie analysis logic
- `app/services/tmdb_service.py` - TMDB API integration
- `app/routes.py` - Movie analysis API endpoint

Tests:

- `tests/test_movie_service.py`
- `tests/test_movie_integration.py`
- `tests/test_tmdb_integration.py`

## 9. Testing

The complete backend test suite passed:

`58 passed`

The TMDB-to-Movie Analyzer integration was also tested using a real movie metadata response and the locally loaded analysis models.

The API endpoint was manually tested through Swagger.

## 10. Limitations

- V1 analyzes metadata, not the actual movie video.
- Results depend on the quality and availability of TMDB metadata.
- Audience UVR depends on the availability and content of audience reviews.
- UVR values are heuristic model outputs and are not calibrated probabilities.
- The current implementation analyzes movies but does not generate movie recommendations.
- TMDB availability and API limits can affect metadata retrieval.

## 11. Future Work

Potential extensions include:

- Movie similarity retrieval using UVR.
- Cross-modal movie and music recommendations.
- Improved audience feedback aggregation.
- Human evaluation and calibration of UVR predictions.
- Future video-based semantic and emotional analysis.

## 12. V1 Status

The metadata-based Movie Analyzer V1 is implemented and integrated with the Cross-Domain Vibe Translator backend.

The analyzer supports TMDB metadata retrieval, intrinsic and audience UVR generation, semantic embeddings, and an API endpoint.

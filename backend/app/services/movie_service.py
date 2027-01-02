from uuid import uuid4

from pydantic import BaseModel, ConfigDict

from app.models.movie import MovieMetadata
from app.models.uvr import UVRProfile, VibeMetadata
from app.services.text_service import TextService


class MovieAnalysisResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input_id: str
    title: str
    intrinsic_uvr: UVRProfile
    audience_uvr: UVRProfile | None = None
    semantic_embedding: list[float]


class MovieService:

    def __init__(self, text_service: TextService):
        self.text_service = text_service

    @classmethod
    def from_pretrained(cls):
        return cls(text_service=TextService.from_pretrained())

    def _build_intrinsic_text(self, movie: MovieMetadata) -> str:
        sections = [
            f"Movie title: {movie.title}",
            f"Plot overview: {movie.overview}",
            f"Genres: {', '.join(movie.genres)}",
            f"Keywords: {', '.join(movie.keywords)}",
            f"Tagline: {movie.tagline}",
        ]

        return "\n".join(
            section
            for section in sections
            if section.split(":", 1)[1].strip()
        )

    def _build_movie_profile(self, text: str, input_id: str):
        result = self.text_service.encode_text(text)

        original = result.uvr_profile

        profile = UVRProfile(
            input_id=input_id,
            modality="movie",
            features=original.features,
            confidence=original.confidence,
            metadata=VibeMetadata(
                model_name=original.metadata.model_name,
                model_version="movie-analyzer-v1",
                processing_status="completed",
            ),
        )

        return profile, result.semantic_embedding

    def analyze_movie(self, movie: MovieMetadata) -> MovieAnalysisResult:

        if not isinstance(movie, MovieMetadata):
            raise TypeError("Input must be a MovieMetadata object.")

        intrinsic_text = self._build_intrinsic_text(movie)

        input_id = str(uuid4())

        intrinsic_profile, intrinsic_embedding = self._build_movie_profile(
            text=intrinsic_text,
            input_id=input_id,
        )

        audience_profile = None

        if movie.audience_reviews:

            audience_text = " ".join(
                review.strip()
                for review in movie.audience_reviews
                if review.strip()
            )

            # Keep audience review input within the model's token limit.
            audience_text = audience_text[:1500]

            audience_profile, _ = self._build_movie_profile(
                text=audience_text,
                input_id=str(uuid4()),
            )

        return MovieAnalysisResult(
            input_id=input_id,
            title=movie.title,
            intrinsic_uvr=intrinsic_profile,
            audience_uvr=audience_profile,
            semantic_embedding=intrinsic_embedding,
        )
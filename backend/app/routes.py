from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from app.services.music_service import (
    MusicService,
    SUPPORTED_EXTENSIONS,
)
from app.services.movie_service import MovieService
from app.services.tmdb_service import (
    TMDBService,
    TMDBServiceError,
)


router = APIRouter()

MAX_UPLOAD_SIZE = 50 * 1024 * 1024

ALLOWED_AUDIO_TYPES = {
    "audio/mpeg",
    "audio/mp3",
    "audio/wav",
    "audio/x-wav",
    "audio/wave",
    "audio/flac",
    "audio/ogg",
    "audio/x-ogg",
    "application/octet-stream",
}


class TextRequest(BaseModel):
    text: str = Field(min_length=1, max_length=10000)


class MovieRequest(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    year: int | None = Field(default=None, ge=1888, le=2100)


@lru_cache(maxsize=1)
def get_music_service():
    return MusicService.from_pretrained(device="cpu")


@lru_cache(maxsize=1)
def get_movie_service():
    return MovieService.from_pretrained()


@lru_cache(maxsize=1)
def get_tmdb_service():
    return TMDBService()


@router.post("/analyze/text")
def analyze_text(payload: TextRequest):
    return {
        "modality": "text",
        "descriptors": {},
        "embedding": [],
        "model_version": "placeholder",
    }


@router.post("/analyze/image")
async def analyze_image(file: UploadFile = File(...)):
    if file.content_type not in {
        "image/jpeg",
        "image/png",
        "image/webp",
    }:
        raise HTTPException(
            status_code=415,
            detail="Upload JPG, PNG or WEBP.",
        )

    return {
        "modality": "image",
        "filename": file.filename,
        "descriptors": {},
        "embedding": [],
        "model_version": "placeholder",
    }


@router.post("/analyze/audio")
async def analyze_audio(file: UploadFile = File(...)):
    filename = file.filename or "audio"

    extension = Path(filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail="Upload WAV, MP3, FLAC or OGG audio.",
        )

    if file.content_type not in ALLOWED_AUDIO_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Unsupported audio content type.",
        )

    audio_bytes = await file.read(MAX_UPLOAD_SIZE + 1)

    if not audio_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded audio file is empty.",
        )

    if len(audio_bytes) > MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Audio file exceeds the 50 MB upload limit.",
        )

    temporary_path = None

    try:
        with NamedTemporaryFile(
            suffix=extension,
            delete=False,
        ) as temporary_file:
            temporary_file.write(audio_bytes)
            temporary_path = Path(temporary_file.name)

        service = await run_in_threadpool(get_music_service)

        result = await run_in_threadpool(
            service.analyze_audio,
            temporary_path,
        )

        response = result.model_dump()

        response["modality"] = "audio"
        response["filename"] = filename

        return response

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Audio analysis failed: {str(exc)}",
        ) from exc

    finally:
        if temporary_path and temporary_path.exists():
            temporary_path.unlink()

        await file.close()


@router.post("/analyze/movie")
async def analyze_movie(payload: MovieRequest):

    title = payload.title.strip()

    if not title:
        raise HTTPException(
            status_code=400,
            detail="Movie title cannot be empty.",
        )

    try:
        tmdb_service = await run_in_threadpool(
            get_tmdb_service
        )

        movie_metadata = await run_in_threadpool(
            tmdb_service.get_movie_by_title,
            title,
            payload.year,
        )

        movie_service = await run_in_threadpool(
            get_movie_service
        )

        result = await run_in_threadpool(
            movie_service.analyze_movie,
            movie_metadata,
        )

        response = result.model_dump()

        response["modality"] = "movie"
        response["source"] = "TMDB"

        return response

    except TMDBServiceError as exc:
        if str(exc).startswith("No movie found"):
            raise HTTPException(
                status_code=404,
                detail=str(exc),
            ) from exc

        raise HTTPException(
            status_code=502,
            detail=f"TMDB request failed: {str(exc)}",
        ) from exc

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Movie analysis failed.",
        ) from exc


class FuseRequest(BaseModel):
    items: list[dict[str, Any]]
    weights: dict[str, float] = Field(
        default_factory=lambda: {
            "text": 1.0,
            "image": 1.0,
            "audio": 1.0,
            "movie": 1.0,
        }
    )


@router.post("/profile/fuse")
def fuse_profile(payload: FuseRequest):
    if not payload.items:
        raise HTTPException(
            status_code=400,
            detail="At least one analyzed item is required.",
        )

    return {
        "profile": {},
        "used_modalities": [],
        "model_version": "fusion-placeholder",
    }


class TranslateRequest(BaseModel):
    source: dict[str, Any]
    target_modality: str


@router.post("/translate")
def translate(payload: TranslateRequest):
    if payload.target_modality not in {
        "text",
        "image",
        "audio",
        "movie",
    }:
        raise HTTPException(
            status_code=400,
            detail="target_modality must be text, image, audio or movie.",
        )

    return {
        "target_modality": payload.target_modality,
        "recommendations": [],
        "explanation": "Implement matching_service.",
    }
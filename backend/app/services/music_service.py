from pathlib import Path
from typing import Optional
from uuid import uuid4

import librosa
import numpy as np
import torch
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field

from app.models.uvr import (
    UVRProfile,
    VibeFeatures,
    VibeConfidence,
    VibeMetadata,
)


MODEL_NAME = "openmirlab/larger_clap_music"
SAMPLE_RATE = 48000
WINDOW_SECONDS = 10
MAX_DURATION_SECONDS = 300
SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".oga"}


class MusicAcousticFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    duration_seconds: float = Field(ge=0)
    sample_rate: int
    tempo_bpm: Optional[float] = Field(None, ge=0)
    rms_energy: float = Field(ge=0, le=1)
    spectral_centroid_hz: float = Field(ge=0)
    spectral_rolloff_hz: float = Field(ge=0)
    zero_crossing_rate: float = Field(ge=0, le=1)


class MusicAnalysisResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input_id: str
    uvr_profile: UVRProfile
    audio_embedding: list[float]
    acoustic_features: MusicAcousticFeatures


class MusicService:

    FEATURE_PROMPTS = {
        "valence": (
            "Happy, positive, cheerful and uplifting music.",
            "Sad, negative, melancholic and emotionally depressing music.",
        ),
        "arousal": (
            "Fast, energetic, intense and high-energy music.",
            "Slow, gentle, calm and low-energy music.",
        ),
        "warmth": (
            "Warm, mellow, cozy and emotionally comforting music.",
            "Cold, harsh, distant and emotionally detached music.",
        ),
        "darkness": (
            "Dark, ominous, mysterious and brooding music.",
            "Bright, cheerful, optimistic and uplifting music.",
        ),
        "tension": (
            "Suspenseful, anxious, dramatic and tense music.",
            "Peaceful, relaxed, soothing and stress-free music.",
        ),
        "organicness": (
            "Acoustic music featuring natural instruments and organic sounds.",
            "Electronic music featuring synthetic sounds and digital instruments.",
        ),
        "nostalgia": (
            "Nostalgic, vintage, sentimental and reminiscent music.",
            "Modern, futuristic, experimental and contemporary music.",
        ),
        "playfulness": (
            "Playful, lighthearted, whimsical and fun music.",
            "Serious, solemn, grave and emotionally restrained music.",
        ),
        "cinematic": (
            "Cinematic orchestral music with dramatic film soundtrack qualities.",
            "Simple background music with minimal cinematic or dramatic qualities.",
        ),
    }

    def __init__(self, model, processor, device="cpu"):
        self.model = model
        self.processor = processor
        self.device = device

        self.model.to(self.device)
        self.model.eval()

        self.reference_embeddings = self._load_reference_embeddings()

    @classmethod
    def from_pretrained(cls, device="cpu"):
        from transformers import ClapModel, ClapProcessor

        processor = ClapProcessor.from_pretrained(MODEL_NAME)
        model = ClapModel.from_pretrained(MODEL_NAME)

        return cls(
            model=model,
            processor=processor,
            device=device,
        )

    def _normalize(self, embeddings):
        return F.normalize(embeddings, p=2, dim=-1)

    def _load_reference_embeddings(self):
        prompts = []

        for positive, negative in self.FEATURE_PROMPTS.values():
            prompts.extend([positive, negative])

        inputs = self.processor(
            text=prompts,
            return_tensors="pt",
            padding=True,
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
            if isinstance(value, torch.Tensor)
        }

        with torch.inference_mode():
            outputs = self.model.get_text_features(
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
            )

        embeddings = self._normalize(outputs.pooler_output)

        references = {}

        for index, feature in enumerate(self.FEATURE_PROMPTS):
            references[feature] = {
                "positive": embeddings[index * 2],
                "negative": embeddings[index * 2 + 1],
            }

        return references

    def _validate_audio_path(self, audio_path):
        path = Path(audio_path)

        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"Audio file not found: {path}")

        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported audio format: {path.suffix}"
            )

        return path

    def _load_audio(self, audio_path):
        path = self._validate_audio_path(audio_path)

        try:
            audio, sample_rate = librosa.load(
                str(path),
                sr=SAMPLE_RATE,
                mono=True,
            )
        except Exception as exc:
            raise ValueError(
                f"Unable to decode audio file: {exc}"
            ) from exc

        if audio is None or len(audio) == 0:
            raise ValueError("Audio file is empty.")

        if not np.all(np.isfinite(audio)):
            raise ValueError("Audio contains invalid numerical values.")

        duration = len(audio) / SAMPLE_RATE

        if duration < 2:
            raise ValueError("Audio must be at least 2 seconds long.")

        if duration > MAX_DURATION_SECONDS:
            raise ValueError(
                f"Audio duration cannot exceed {MAX_DURATION_SECONDS} seconds."
            )

        if np.sqrt(np.mean(np.square(audio))) < 1e-5:
            raise ValueError("Audio is silent or too quiet to analyze.")

        return audio.astype(np.float32), duration

    def _get_audio_windows(self, audio):
        window_size = SAMPLE_RATE * WINDOW_SECONDS

        if len(audio) <= window_size:
            padded = np.zeros(window_size, dtype=np.float32)
            padded[:len(audio)] = audio
            return [padded]

        max_start = len(audio) - window_size

        positions = np.linspace(
            0,
            max_start,
            num=3,
            dtype=int,
        )

        return [
            audio[start:start + window_size]
            for start in positions
        ]

    def _extract_audio_embedding(self, audio):
        windows = self._get_audio_windows(audio)

        inputs = self.processor(
            audio=windows,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
            if isinstance(value, torch.Tensor)
        }

        with torch.inference_mode():
            outputs = self.model.get_audio_features(
                input_features=inputs["input_features"],
                is_longer=inputs.get("is_longer"),
            )

        window_embeddings = self._normalize(outputs.pooler_output)

        combined_embedding = window_embeddings.mean(dim=0, keepdim=True)
        combined_embedding = self._normalize(combined_embedding)

        return combined_embedding

    def _calculate_semantic_features(self, audio_embedding):
        features = {}
        confidence = {}

        for feature, references in self.reference_embeddings.items():
            positive_similarity = torch.sum(
                audio_embedding * references["positive"].unsqueeze(0),
                dim=-1,
            )

            negative_similarity = torch.sum(
                audio_embedding * references["negative"].unsqueeze(0),
                dim=-1,
            )

            difference = (
                positive_similarity - negative_similarity
            ).item()

            score = torch.sigmoid(
                torch.tensor(difference / 0.1)
            ).item()

            certainty = torch.tanh(
                torch.tensor(abs(difference) / 0.15)
            ).item()

            features[feature] = round(score, 4)
            confidence[feature] = round(certainty, 4)

        features["dominance"] = None
        confidence["dominance"] = None

        return VibeFeatures(**features), VibeConfidence(**confidence)

    def _extract_acoustic_features(self, audio, duration):
        try:
            rms = float(
                np.mean(librosa.feature.rms(y=audio))
            )

            centroid = float(
                np.mean(
                    librosa.feature.spectral_centroid(
                        y=audio,
                        sr=SAMPLE_RATE,
                    )
                )
            )

            rolloff = float(
                np.mean(
                    librosa.feature.spectral_rolloff(
                        y=audio,
                        sr=SAMPLE_RATE,
                    )
                )
            )

            zero_crossing = float(
                np.mean(
                    librosa.feature.zero_crossing_rate(audio)
                )
            )

            tempo = None

            try:
                tempo_values = librosa.feature.tempo(
                    y=audio,
                    sr=SAMPLE_RATE,
                )

                if len(tempo_values) > 0:
                    tempo = float(tempo_values[0])

                if tempo is not None and not np.isfinite(tempo):
                    tempo = None

            except Exception:
                tempo = None

            return MusicAcousticFeatures(
                duration_seconds=round(duration, 3),
                sample_rate=SAMPLE_RATE,
                tempo_bpm=round(tempo, 2) if tempo is not None else None,
                rms_energy=round(min(max(rms, 0), 1), 4),
                spectral_centroid_hz=round(max(centroid, 0), 2),
                spectral_rolloff_hz=round(max(rolloff, 0), 2),
                zero_crossing_rate=round(
                    min(max(zero_crossing, 0), 1),
                    4,
                ),
            )

        except Exception as exc:
            raise RuntimeError(
                f"Acoustic feature extraction failed: {exc}"
            ) from exc

    def analyze_audio(self, audio_path, input_id=None):
        audio, duration = self._load_audio(audio_path)

        audio_embedding = self._extract_audio_embedding(audio)

        vibe_features, vibe_confidence = (
            self._calculate_semantic_features(audio_embedding)
        )

        acoustic_features = self._extract_acoustic_features(
            audio,
            duration,
        )

        identifier = input_id or str(uuid4())

        uvr_profile = UVRProfile(
            input_id=identifier,
            modality="audio",
            features=vibe_features,
            confidence=vibe_confidence,
            metadata=VibeMetadata(
                model_name=MODEL_NAME,
                model_version="transformers-clap",
                processing_status="completed",
            ),
        )

        return MusicAnalysisResult(
            input_id=identifier,
            uvr_profile=uvr_profile,
            audio_embedding=audio_embedding.squeeze(0).cpu().tolist(),
            acoustic_features=acoustic_features,
        )

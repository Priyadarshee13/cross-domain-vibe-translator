from typing import Optional, Literal

from pydantic import BaseModel, Field, ConfigDict, model_validator


class VibeFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    valence: Optional[float] = Field(None, ge=0, le=1)
    arousal: Optional[float] = Field(None, ge=0, le=1)
    dominance: Optional[float] = Field(None, ge=0, le=1)

    warmth: Optional[float] = Field(None, ge=0, le=1)
    darkness: Optional[float] = Field(None, ge=0, le=1)
    tension: Optional[float] = Field(None, ge=0, le=1)
    organicness: Optional[float] = Field(None, ge=0, le=1)

    nostalgia: Optional[float] = Field(None, ge=0, le=1)
    playfulness: Optional[float] = Field(None, ge=0, le=1)
    cinematic: Optional[float] = Field(None, ge=0, le=1)


class VibeConfidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    valence: Optional[float] = Field(None, ge=0, le=1)
    arousal: Optional[float] = Field(None, ge=0, le=1)
    dominance: Optional[float] = Field(None, ge=0, le=1)

    warmth: Optional[float] = Field(None, ge=0, le=1)
    darkness: Optional[float] = Field(None, ge=0, le=1)
    tension: Optional[float] = Field(None, ge=0, le=1)
    organicness: Optional[float] = Field(None, ge=0, le=1)

    nostalgia: Optional[float] = Field(None, ge=0, le=1)
    playfulness: Optional[float] = Field(None, ge=0, le=1)
    cinematic: Optional[float] = Field(None, ge=0, le=1)


class VibeMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_name: str
    model_version: str = "unknown"
    processing_status: Literal["completed", "failed", "partial"]


class UVRProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = "2.0"
    input_id: str

    modality: Literal[
        "text",
        "image",
        "audio",
        "movie",
        "fused",
    ]

    features: VibeFeatures
    confidence: VibeConfidence
    metadata: VibeMetadata

    @model_validator(mode="after")
    def validate_feature_confidence(self):
        for feature in VibeFeatures.model_fields:
            value = getattr(self.features, feature)
            confidence = getattr(self.confidence, feature)

            if (value is None) != (confidence is None):
                raise ValueError(
                    f"{feature}: feature value and confidence "
                    "must both be null or non-null"
                )

        return self
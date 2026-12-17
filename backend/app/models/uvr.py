
from typing import Optional, Literal
from pydantic import BaseModel, Field, model_validator


class VibeFeatures(BaseModel):
    valence: Optional[float] = Field(None, ge=0, le=1)
    arousal: Optional[float] = Field(None, ge=0, le=1)
    intensity: Optional[float] = Field(None, ge=0, le=1)
    nostalgia: Optional[float] = Field(None, ge=0, le=1)
    playfulness: Optional[float] = Field(None, ge=0, le=1)

    warmth: Optional[float] = Field(None, ge=0, le=1)
    darkness: Optional[float] = Field(None, ge=0, le=1)
    cinematic: Optional[float] = Field(None, ge=0, le=1)
    organic: Optional[float] = Field(None, ge=0, le=1)
    acoustic: Optional[float] = Field(None, ge=0, le=1)


class VibeConfidence(BaseModel):
    valence: Optional[float] = Field(None, ge=0, le=1)
    arousal: Optional[float] = Field(None, ge=0, le=1)
    intensity: Optional[float] = Field(None, ge=0, le=1)
    nostalgia: Optional[float] = Field(None, ge=0, le=1)
    playfulness: Optional[float] = Field(None, ge=0, le=1)

    warmth: Optional[float] = Field(None, ge=0, le=1)
    darkness: Optional[float] = Field(None, ge=0, le=1)
    cinematic: Optional[float] = Field(None, ge=0, le=1)
    organic: Optional[float] = Field(None, ge=0, le=1)
    acoustic: Optional[float] = Field(None, ge=0, le=1)


class VibeMetadata(BaseModel):
    model_name: str
    processing_status: Literal["completed", "failed", "partial"]


class UVRProfile(BaseModel):
    schema_version: str = "1.0"
    input_id: str
    modality: Literal["text", "image", "audio", "fused"]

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
                    f"{feature}: feature value and confidence must both be null or non-null"
                )

        return self

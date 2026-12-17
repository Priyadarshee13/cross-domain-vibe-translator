import pytest
from pydantic import ValidationError

from app.models.uvr import (
    UVRProfile,
    VibeFeatures,
    VibeConfidence,
    VibeMetadata
)


def test_valid_uvr_profile():
    profile = UVRProfile(
        input_id="test_001",
        modality="text",
        features=VibeFeatures(
            valence=0.8,
            arousal=0.4
        ),
        confidence=VibeConfidence(
            valence=0.9,
            arousal=0.85
        ),
        metadata=VibeMetadata(
            model_name="test_model",
            processing_status="completed"
        )
    )

    assert profile.features.valence == 0.8


def test_invalid_feature_value():
    with pytest.raises(ValidationError):
        VibeFeatures(valence=1.5)


def test_missing_confidence():
    with pytest.raises(ValidationError):
        UVRProfile(
            input_id="test_002",
            modality="text",
            features=VibeFeatures(valence=0.8),
            confidence=VibeConfidence(valence=None),
            metadata=VibeMetadata(
                model_name="test_model",
                processing_status="completed"
            )
        )
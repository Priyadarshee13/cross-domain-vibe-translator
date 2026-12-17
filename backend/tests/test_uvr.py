import pytest
from pydantic import ValidationError

from app.models.uvr import (
    UVRProfile,
    VibeFeatures,
    VibeConfidence,
    VibeMetadata,
)


def create_valid_profile():
    return UVRProfile(
        input_id="test_001",
        modality="text",
        features=VibeFeatures(
            valence=0.8,
            arousal=0.7,
            dominance=0.6,
            warmth=0.9,
        ),
        confidence=VibeConfidence(
            valence=0.95,
            arousal=0.90,
            dominance=0.80,
            warmth=0.85,
        ),
        metadata=VibeMetadata(
            model_name="test_model",
            model_version="1.0",
            processing_status="completed",
        ),
    )


def test_valid_uvr_profile():
    profile = create_valid_profile()

    assert profile.schema_version == "2.0"
    assert profile.features.valence == 0.8
    assert profile.features.arousal == 0.7
    assert profile.modality == "text"


def test_invalid_feature_value():
    with pytest.raises(ValidationError):
        VibeFeatures(valence=1.5)


def test_invalid_confidence_value():
    with pytest.raises(ValidationError):
        VibeConfidence(arousal=-0.2)


def test_missing_confidence_rejected():
    with pytest.raises(ValidationError):
        UVRProfile(
            input_id="test_002",
            modality="text",
            features=VibeFeatures(valence=0.8),
            confidence=VibeConfidence(),
            metadata=VibeMetadata(
                model_name="test_model",
                processing_status="completed",
            ),
        )


def test_both_null_values_allowed():
    profile = UVRProfile(
        input_id="test_003",
        modality="image",
        features=VibeFeatures(valence=None, arousal=None),
        confidence=VibeConfidence(valence=None, arousal=None),
        metadata=VibeMetadata(
            model_name="test_model",
            processing_status="partial",
        ),
    )

    assert profile.features.valence is None


def test_invalid_modality_rejected():
    with pytest.raises(ValidationError):
        UVRProfile(
            input_id="test_004",
            modality="video",
            features=VibeFeatures(),
            confidence=VibeConfidence(),
            metadata=VibeMetadata(
                model_name="test_model",
                processing_status="completed",
            ),
        )
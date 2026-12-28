from types import SimpleNamespace
from unittest.mock import Mock

from fastapi.testclient import TestClient

from app.main import app
import app.routes as routes


client = TestClient(app)


def create_mock_service():
    result = {
        "input_id": "test-audio-id",
        "uvr_profile": {
            "modality": "audio",
            "features": {
                "valence": 0.7,
                "arousal": 0.3,
            },
        },
        "audio_embedding": [0.1] * 512,
        "acoustic_features": {
            "duration_seconds": 15,
            "sample_rate": 48000,
            "tempo_bpm": 75,
        },
    }

    service = Mock()
    service.analyze_audio.return_value = SimpleNamespace(
        model_dump=lambda: result
    )

    return service


def test_audio_endpoint_success(monkeypatch):
    service = create_mock_service()

    monkeypatch.setattr(
        routes,
        "get_music_service",
        lambda: service,
    )

    response = client.post(
        "/api/v1/analyze/audio",
        files={
            "file": (
                "test_music.wav",
                b"fake audio data",
                "audio/wav",
            )
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["modality"] == "audio"
    assert data["filename"] == "test_music.wav"
    assert data["input_id"] == "test-audio-id"
    assert len(data["audio_embedding"]) == 512

    service.analyze_audio.assert_called_once()


def test_audio_endpoint_rejects_unsupported_format():
    response = client.post(
        "/api/v1/analyze/audio",
        files={
            "file": (
                "test.txt",
                b"invalid file",
                "text/plain",
            )
        },
    )

    assert response.status_code == 415


def test_audio_endpoint_rejects_empty_upload():
    response = client.post(
        "/api/v1/analyze/audio",
        files={
            "file": (
                "empty.wav",
                b"",
                "audio/wav",
            )
        },
    )

    assert response.status_code == 400


def test_audio_endpoint_rejects_oversized_upload(monkeypatch):
    monkeypatch.setattr(routes, "MAX_UPLOAD_SIZE", 10)

    response = client.post(
        "/api/v1/analyze/audio",
        files={
            "file": (
                "large.wav",
                b"x" * 20,
                "audio/wav",
            )
        },
    )

    assert response.status_code == 413


def test_audio_endpoint_handles_analysis_failure(monkeypatch):
    service = Mock()
    service.analyze_audio.side_effect = RuntimeError(
        "Test analysis failure"
    )

    monkeypatch.setattr(
        routes,
        "get_music_service",
        lambda: service,
    )

    response = client.post(
        "/api/v1/analyze/audio",
        files={
            "file": (
                "test_music.wav",
                b"fake audio data",
                "audio/wav",
            )
        },
    )

    assert response.status_code == 500
    assert "Audio analysis failed" in response.json()["detail"]
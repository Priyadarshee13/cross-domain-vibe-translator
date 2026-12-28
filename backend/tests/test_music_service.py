from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch

from app.services.music_service import MusicService, SAMPLE_RATE


class MockProcessor:
    def __call__(self, audio=None, text=None, sampling_rate=None, return_tensors=None, padding=None):
        if audio is not None:
            return {
                "input_features": torch.ones(len(audio), 1, 1001, 64),
                "is_longer": torch.zeros(len(audio), 1, dtype=torch.long),
            }

        return {
            "input_ids": torch.ones(len(text), 8, dtype=torch.long),
            "attention_mask": torch.ones(len(text), 8, dtype=torch.long),
        }


class MockModel:
    def to(self, device):
        return self

    def eval(self):
        return self

    def get_text_features(self, input_ids, attention_mask=None):
        embeddings = torch.zeros(input_ids.shape[0], 512)

        for index in range(input_ids.shape[0]):
            embeddings[index, index] = 1.0
            embeddings[index, (index + 1) % 512] = 0.5

        return SimpleNamespace(pooler_output=embeddings)

    def get_audio_features(self, input_features, is_longer=None):
        embeddings = torch.ones(input_features.shape[0], 512)
        return SimpleNamespace(pooler_output=embeddings)


@pytest.fixture
def music_service():
    return MusicService(MockModel(), MockProcessor())


@pytest.fixture
def audio_file(tmp_path):
    sr = 48000
    duration = 5
    time = np.linspace(0, duration, sr * duration, endpoint=False)
    audio = (0.4 * np.sin(2 * np.pi * 440 * time)).astype(np.float32)

    path = tmp_path / "test_audio.wav"
    sf.write(path, audio, sr)
    return path


def test_music_service_initialization(music_service):
    assert len(music_service.reference_embeddings) == 9


def test_audio_analysis_returns_valid_result(music_service, audio_file):
    result = music_service.analyze_audio(audio_file, input_id="test-audio-001")

    assert result.input_id == "test-audio-001"
    assert result.uvr_profile.modality == "audio"
    assert len(result.audio_embedding) == 512
    assert result.acoustic_features.duration_seconds == 5.0


def test_audio_embedding_is_normalized(music_service, audio_file):
    result = music_service.analyze_audio(audio_file)
    assert np.linalg.norm(result.audio_embedding) == pytest.approx(1.0, abs=1e-4)


def test_uvr_features_are_valid(music_service, audio_file):
    result = music_service.analyze_audio(audio_file)
    features = result.uvr_profile.features
    confidence = result.uvr_profile.confidence

    for name in music_service.FEATURE_PROMPTS:
        assert 0 <= getattr(features, name) <= 1
        assert 0 <= getattr(confidence, name) <= 1

    assert features.dominance is None
    assert confidence.dominance is None


def test_silent_audio_is_rejected(music_service, tmp_path):
    path = tmp_path / "silent.wav"
    sf.write(path, np.zeros(48000 * 5, dtype=np.float32), 48000)

    with pytest.raises(ValueError, match="silent"):
        music_service.analyze_audio(path)


def test_unsupported_format_is_rejected(music_service, tmp_path):
    path = tmp_path / "audio.txt"
    path.write_text("not audio")

    with pytest.raises(ValueError, match="Unsupported"):
        music_service.analyze_audio(path)


def test_missing_file_is_rejected(music_service, tmp_path):
    with pytest.raises(FileNotFoundError):
        music_service.analyze_audio(tmp_path / "missing.wav")


def test_short_audio_is_rejected(music_service, tmp_path):
    path = tmp_path / "short.wav"
    sf.write(path, np.ones(48000, dtype=np.float32) * 0.2, 48000)

    with pytest.raises(ValueError, match="at least 2 seconds"):
        music_service.analyze_audio(path)


def test_long_audio_uses_three_windows():
    service = MusicService(MockModel(), MockProcessor())
    audio = np.ones(SAMPLE_RATE * 25, dtype=np.float32)

    windows = service._get_audio_windows(audio)

    assert len(windows) == 3
    assert all(len(window) == SAMPLE_RATE * 10 for window in windows)

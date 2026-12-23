import numpy as np
import pytest
import torch

from PIL import Image

from app.services.image_service import ImageService


class MockTokenizer:

    def __call__(self, texts):
        return torch.ones(
            (len(texts), 10),
            dtype=torch.long,
        )


class MockImageModel:

    def eval(self):
        return self

    def encode_text(self, tokens):
        batch_size = tokens.shape[0]

        return torch.ones(
            (batch_size, 512),
            dtype=torch.float32,
        )

    def encode_image(self, images):
        batch_size = images.shape[0]

        return torch.ones(
            (batch_size, 512),
            dtype=torch.float32,
        )


def mock_preprocess(image):

    return torch.ones(
        (3, 224, 224),
        dtype=torch.float32,
    )


@pytest.fixture
def image_service():

    return ImageService(
        model=MockImageModel(),
        preprocess=mock_preprocess,
        tokenizer=MockTokenizer(),
        device="cpu",
    )


@pytest.fixture
def sample_image():

    return Image.new(
        "RGB",
        (640, 480),
        color=(120, 180, 90),
    )


def test_image_analysis_returns_valid_uvr(
    image_service,
    sample_image,
):

    result = image_service.analyze_image(sample_image)

    assert result.uvr_profile.modality == "image"
    assert result.uvr_profile.schema_version == "2.0"
    assert result.uvr_profile.features.valence is not None
    assert result.uvr_profile.features.arousal is not None


def test_all_supported_features_are_populated(
    image_service,
    sample_image,
):

    result = image_service.analyze_image(sample_image)

    features = result.uvr_profile.features.model_dump()

    assert features["dominance"] is None

    populated_features = [
        value
        for key, value in features.items()
        if key != "dominance"
    ]

    assert all(
        value is not None
        for value in populated_features
    )


def test_all_features_are_between_zero_and_one(
    image_service,
    sample_image,
):

    result = image_service.analyze_image(sample_image)

    for value in result.uvr_profile.features.model_dump().values():

        if value is not None:
            assert 0 <= value <= 1


def test_image_embedding_has_512_dimensions(
    image_service,
    sample_image,
):

    result = image_service.analyze_image(sample_image)

    assert len(result.image_embedding) == 512


def test_image_embedding_is_normalized(
    image_service,
    sample_image,
):

    result = image_service.analyze_image(sample_image)

    embedding = np.array(result.image_embedding)

    assert np.isclose(
        np.linalg.norm(embedding),
        1.0,
        atol=1e-5,
    )


def test_visual_features_are_valid(
    image_service,
    sample_image,
):

    result = image_service.analyze_image(sample_image)

    visual = result.visual_features

    assert 0 <= visual.brightness <= 1
    assert 0 <= visual.contrast <= 1
    assert 0 <= visual.saturation <= 1

    assert len(visual.dominant_color_rgb) == 3

    for channel in visual.dominant_color_rgb:
        assert 0 <= channel <= 255


def test_image_dimensions_are_correct(
    image_service,
    sample_image,
):

    result = image_service.analyze_image(sample_image)

    assert result.image_width == 640
    assert result.image_height == 480


def test_confidence_values_are_valid(
    image_service,
    sample_image,
):

    result = image_service.analyze_image(sample_image)

    for value in result.uvr_profile.confidence.model_dump().values():

        if value is not None:
            assert 0 <= value <= 1


def test_dominance_confidence_is_none(
    image_service,
    sample_image,
):

    result = image_service.analyze_image(sample_image)

    assert result.uvr_profile.confidence.dominance is None


def test_image_can_be_loaded_from_path(
    image_service,
    sample_image,
    tmp_path,
):

    image_path = tmp_path / "test_image.png"

    sample_image.save(image_path)

    result = image_service.analyze_image(image_path)

    assert result.uvr_profile.modality == "image"


def test_missing_image_path_is_rejected(image_service):

    with pytest.raises(FileNotFoundError):

        image_service.analyze_image(
            "nonexistent_image.png"
        )


def test_invalid_image_file_is_rejected(
    image_service,
    tmp_path,
):

    invalid_path = tmp_path / "invalid.png"

    invalid_path.write_text("This is not an image.")

    with pytest.raises(ValueError):

        image_service.analyze_image(invalid_path)


def test_non_image_input_is_rejected(image_service):

    with pytest.raises(TypeError):

        image_service.analyze_image(123)


def test_uvr_metadata_is_valid(
    image_service,
    sample_image,
):

    result = image_service.analyze_image(sample_image)

    metadata = result.uvr_profile.metadata

    assert metadata.processing_status == "completed"
    assert metadata.model_name == "OpenCLIP-ViT-B-32"
    assert metadata.model_version == "laion2b_s34b_b79k"


def test_each_analysis_generates_unique_id(
    image_service,
    sample_image,
):

    first = image_service.analyze_image(sample_image)
    second = image_service.analyze_image(sample_image)

    assert first.input_id != second.input_id
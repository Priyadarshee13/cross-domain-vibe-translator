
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


def test_text_embedding_has_512_dimensions(image_service):

    embedding = image_service.encode_text(
        "A peaceful green forest"
    )

    assert len(embedding) == 512


def test_text_embedding_is_normalized(image_service):

    embedding = np.array(
        image_service.encode_text(
            "A beautiful sunset"
        )
    )

    assert np.isclose(
        np.linalg.norm(embedding),
        1.0,
        atol=1e-5,
    )


def test_empty_text_is_rejected(image_service):

    with pytest.raises(ValueError):
        image_service.encode_text("")


def test_whitespace_text_is_rejected(image_service):

    with pytest.raises(ValueError):
        image_service.encode_text("   ")


def test_non_string_text_is_rejected(image_service):

    with pytest.raises(TypeError):
        image_service.encode_text(123)


def test_text_and_image_embeddings_share_dimensions(
    image_service,
    sample_image,
):

    text_embedding = np.array(
        image_service.encode_text(
            "A peaceful landscape"
        )
    )

    image_embedding = np.array(
        image_service.analyze_image(
            sample_image
        ).image_embedding
    )

    assert text_embedding.shape == image_embedding.shape

    similarity = np.dot(
        text_embedding,
        image_embedding,
    )

    assert -1 <= similarity <= 1

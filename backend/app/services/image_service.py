
from uuid import uuid4
from pathlib import Path
from typing import Union

import numpy as np
import torch
import open_clip
import cv2

from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field

from app.models.uvr import (
    UVRProfile,
    VibeFeatures,
    VibeConfidence,
    VibeMetadata,
)


CLIP_MODEL = "ViT-B-32"
CLIP_PRETRAINED = "laion2b_s34b_b79k"

IMAGE_MODEL_NAME = f"OpenCLIP-{CLIP_MODEL}"


FEATURE_PROMPTS = {
    "valence": {
        "positive": [
            "A beautiful and joyful scene full of happiness.",
            "A bright and cheerful image that feels positive.",
            "A peaceful and pleasant moment.",
            "A scene filled with hope and optimism.",
            "A visually uplifting and delightful photograph.",
            "A warm and happy atmosphere.",
        ],
        "negative": [
            "A depressing and unpleasant scene.",
            "A sad image filled with sorrow.",
            "A gloomy and emotionally negative photograph.",
            "A disturbing and unpleasant visual scene.",
            "A scene that feels hopeless and depressing.",
            "A dark and emotionally painful moment.",
        ],
    },
    "arousal": {
        "positive": [
            "An energetic and exciting scene full of activity.",
            "A dynamic and intense photograph.",
            "An action-packed and stimulating visual scene.",
            "A fast-paced and highly energetic moment.",
            "A visually intense and exciting atmosphere.",
            "A scene full of movement and excitement.",
        ],
        "negative": [
            "A calm and quiet peaceful scene.",
            "A still and relaxing landscape.",
            "A slow and uneventful visual moment.",
            "A quiet atmosphere with very little activity.",
            "A peaceful and motionless scene.",
            "A gentle and restful photograph.",
        ],
    },
    "warmth": {
        "positive": [
            "A warm scene with golden sunlight and cozy colors.",
            "A welcoming and comforting visual atmosphere.",
            "A photograph with warm orange and yellow tones.",
            "A cozy and inviting environment.",
            "A scene filled with warmth and comfort.",
            "A soft golden sunset over a beautiful landscape.",
        ],
        "negative": [
            "A cold scene with icy blue colors.",
            "A photograph with cool and distant visual tones.",
            "A chilly and unwelcoming environment.",
            "A cold blue and grey visual atmosphere.",
            "A scene that feels emotionally distant.",
            "A sterile and cold environment.",
        ],
    },
    "darkness": {
        "positive": [
            "A dark and shadowy visual scene.",
            "A mysterious photograph with deep shadows.",
            "A gloomy and dimly lit environment.",
            "A scene with dark and muted colors.",
            "A visually mysterious and shadow-filled atmosphere.",
            "A low-light cinematic photograph.",
        ],
        "negative": [
            "A bright and well-lit visual scene.",
            "A sunny photograph with vibrant colors.",
            "A clear and luminous environment.",
            "A cheerful scene filled with daylight.",
            "A brightly illuminated landscape.",
            "A vivid and colorful photograph.",
        ],
    },
    "tension": {
        "positive": [
            "A suspenseful and unsettling visual scene.",
            "A photograph filled with danger and uncertainty.",
            "A dramatic and threatening atmosphere.",
            "A visually stressful and intense situation.",
            "A mysterious scene filled with suspense.",
            "A tense and uncomfortable environment.",
        ],
        "negative": [
            "A peaceful and relaxing visual scene.",
            "A safe and comfortable environment.",
            "A calm photograph without conflict.",
            "A soothing and harmonious atmosphere.",
            "A quiet and reassuring landscape.",
            "A visually peaceful moment.",
        ],
    },
    "organicness": {
        "positive": [
            "A natural landscape with trees, plants and greenery.",
            "An organic scene with natural materials.",
            "A photograph of untouched natural surroundings.",
            "A lush forest and beautiful natural environment.",
            "A scene featuring natural textures and vegetation.",
            "A peaceful outdoor environment.",
        ],
        "negative": [
            "An artificial industrial environment.",
            "A modern urban scene made of concrete and steel.",
            "A synthetic and manufactured environment.",
            "A geometric artificial structure.",
            "A photograph dominated by machines and technology.",
            "An artificial indoor environment.",
        ],
    },
    "nostalgia": {
        "positive": [
            "A nostalgic photograph that evokes old memories.",
            "A vintage scene with a sense of the past.",
            "An old-fashioned photograph with faded colors.",
            "A sentimental scene reminding us of childhood.",
            "A timeless photograph filled with memories.",
            "A retro visual atmosphere.",
        ],
        "negative": [
            "A futuristic and modern visual scene.",
            "A contemporary photograph with a new aesthetic.",
            "A technologically advanced environment.",
            "A modern and recently built urban scene.",
            "A futuristic digital environment.",
            "A scene with a fresh and contemporary appearance.",
        ],
    },
    "playfulness": {
        "positive": [
            "A playful and fun visual scene.",
            "A cheerful photograph filled with creativity.",
            "A colorful and lively environment.",
            "A whimsical and amusing visual moment.",
            "A joyful and lighthearted atmosphere.",
            "A fun and imaginative scene.",
        ],
        "negative": [
            "A serious and formal visual environment.",
            "A rigid and disciplined atmosphere.",
            "A solemn and emotionally restrained scene.",
            "A strict and professional environment.",
            "A serious photograph without humor.",
            "A formal and structured visual scene.",
        ],
    },
    "cinematic": {
        "positive": [
            "A cinematic photograph with dramatic composition.",
            "A movie-like scene with atmospheric lighting.",
            "A film still with dramatic visual storytelling.",
            "A cinematic landscape with beautiful lighting.",
            "A dramatic scene with depth and visual composition.",
            "A movie scene with atmospheric colors.",
        ],
        "negative": [
            "A simple casual snapshot without cinematic composition.",
            "An ordinary everyday photograph.",
            "A plain documentary-style image.",
            "A basic photograph without dramatic lighting.",
            "A simple unedited snapshot.",
            "An ordinary scene without visual storytelling.",
        ],
    },
}


class ImageVisualFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    brightness: float = Field(ge=0, le=1)
    contrast: float = Field(ge=0, le=1)
    saturation: float = Field(ge=0, le=1)

    dominant_color_rgb: tuple[int, int, int]


class ImageAnalysisResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input_id: str
    uvr_profile: UVRProfile
    image_embedding: list[float]
    visual_features: ImageVisualFeatures
    image_width: int
    image_height: int


class ImageService:

    def __init__(
        self,
        model,
        preprocess,
        tokenizer,
        device="cpu",
    ):
        self.model = model
        self.preprocess = preprocess
        self.tokenizer = tokenizer
        self.device = device

        self.model.eval()

        self.reference_embeddings = (
            self._load_reference_embeddings()
        )

    @classmethod
    def from_pretrained(cls, device="cpu"):

        model, _, preprocess = (
            open_clip.create_model_and_transforms(
                CLIP_MODEL,
                pretrained=CLIP_PRETRAINED,
                device=device,
            )
        )

        tokenizer = open_clip.get_tokenizer(CLIP_MODEL)

        return cls(
            model=model,
            preprocess=preprocess,
            tokenizer=tokenizer,
            device=device,
        )

    @staticmethod
    def _normalize_embedding(embedding):

        return embedding / embedding.norm(
            dim=-1,
            keepdim=True,
        ).clamp(min=1e-12)

    def _load_reference_embeddings(self):

        references = {}

        with torch.no_grad():

            for feature, prompts in FEATURE_PROMPTS.items():

                positive_tokens = self.tokenizer(
                    prompts["positive"]
                ).to(self.device)

                negative_tokens = self.tokenizer(
                    prompts["negative"]
                ).to(self.device)

                positive_embeddings = (
                    self.model.encode_text(positive_tokens)
                )

                negative_embeddings = (
                    self.model.encode_text(negative_tokens)
                )

                positive_embeddings = (
                    self._normalize_embedding(
                        positive_embeddings
                    )
                )

                negative_embeddings = (
                    self._normalize_embedding(
                        negative_embeddings
                    )
                )

                positive_centroid = (
                    positive_embeddings.mean(dim=0)
                )

                negative_centroid = (
                    negative_embeddings.mean(dim=0)
                )

                positive_centroid = (
                    self._normalize_embedding(
                        positive_centroid.unsqueeze(0)
                    ).squeeze(0)
                )

                negative_centroid = (
                    self._normalize_embedding(
                        negative_centroid.unsqueeze(0)
                    ).squeeze(0)
                )

                references[feature] = {
                    "positive": positive_centroid,
                    "negative": negative_centroid,
                }

        return references

    @staticmethod
    def _load_image(
        image: Union[str, Path, Image.Image]
    ):

        if isinstance(image, Image.Image):
            return image.convert("RGB")

        if isinstance(image, (str, Path)):

            image_path = Path(image)

            if not image_path.exists():
                raise FileNotFoundError(
                    f"Image not found: {image_path}"
                )

            try:
                with Image.open(image_path) as img:
                    return img.convert("RGB")

            except (
                UnidentifiedImageError,
                OSError,
                ValueError,
            ) as error:

                raise ValueError(
                    "The provided file is not a valid image."
                ) from error

        raise TypeError(
            "Image input must be a file path or PIL Image."
        )

    @staticmethod
    def _extract_visual_features(image):

        image_array = np.array(image)

        gray = cv2.cvtColor(
            image_array,
            cv2.COLOR_RGB2GRAY,
        )

        hsv = cv2.cvtColor(
            image_array,
            cv2.COLOR_RGB2HSV,
        )

        brightness = float(
            np.mean(gray) / 255.0
        )

        contrast = float(
            np.clip(
                np.std(gray) / 128.0,
                0,
                1,
            )
        )

        saturation = float(
            np.mean(hsv[:, :, 1]) / 255.0
        )

        dominant_color = np.median(
            image_array.reshape(-1, 3),
            axis=0,
        ).astype(int)

        return ImageVisualFeatures(
            brightness=brightness,
            contrast=contrast,
            saturation=saturation,
            dominant_color_rgb=tuple(
                int(value)
                for value in dominant_color
            ),
        )

    def _calculate_semantic_features(
        self,
        image_embedding,
    ):

        features = {}
        confidence = {}

        with torch.no_grad():

            for feature, references in (
                self.reference_embeddings.items()
            ):

                positive_similarity = torch.matmul(
                    image_embedding,
                    references["positive"],
                )

                negative_similarity = torch.matmul(
                    image_embedding,
                    references["negative"],
                )

                difference = (
                    positive_similarity - negative_similarity
                )

                score = torch.sigmoid(
                    difference / 0.1
                )

                confidence_score = torch.tanh(
                    torch.abs(difference) / 0.15
                )

                features[feature] = float(
                    torch.clamp(
                        score,
                        0,
                        1,
                    ).item()
                )

                confidence[feature] = float(
                    torch.clamp(
                        confidence_score,
                        0,
                        1,
                    ).item()
                )

        return features, confidence

    def encode_text(self, text: str) -> list[float]:

        if not isinstance(text, str):
            raise TypeError(
                "Text input must be a string."
            )

        if not text.strip():
            raise ValueError(
                "Text cannot be empty."
            )

        tokens = self.tokenizer(
            [text]
        ).to(self.device)

        with torch.no_grad():

            text_embedding = self.model.encode_text(
                tokens
            )

            text_embedding = (
                self._normalize_embedding(
                    text_embedding
                )
            )

        return (
            text_embedding.squeeze(0).cpu().tolist()
        )

    def analyze_image(
        self,
        image: Union[str, Path, Image.Image],
    ):

        pil_image = self._load_image(image)

        image_width, image_height = pil_image.size

        processed_image = self.preprocess(
            pil_image
        ).unsqueeze(0).to(self.device)

        with torch.no_grad():

            image_embedding = self.model.encode_image(
                processed_image
            )

            image_embedding = (
                self._normalize_embedding(
                    image_embedding
                )
            )

        embedding_vector = (
            image_embedding.squeeze(0)
        )

        embedding_list = (
            embedding_vector.cpu().tolist()
        )

        semantic_features, semantic_confidence = (
            self._calculate_semantic_features(
                embedding_vector
            )
        )

        visual_features = (
            self._extract_visual_features(
                pil_image
            )
        )

        input_id = str(uuid4())

        uvr_profile = UVRProfile(
            input_id=input_id,
            modality="image",

            features=VibeFeatures(
                valence=semantic_features["valence"],
                arousal=semantic_features["arousal"],
                dominance=None,
                warmth=semantic_features["warmth"],
                darkness=semantic_features["darkness"],
                tension=semantic_features["tension"],
                organicness=semantic_features["organicness"],
                nostalgia=semantic_features["nostalgia"],
                playfulness=semantic_features["playfulness"],
                cinematic=semantic_features["cinematic"],
            ),

            confidence=VibeConfidence(
                valence=semantic_confidence["valence"],
                arousal=semantic_confidence["arousal"],
                dominance=None,
                warmth=semantic_confidence["warmth"],
                darkness=semantic_confidence["darkness"],
                tension=semantic_confidence["tension"],
                organicness=semantic_confidence["organicness"],
                nostalgia=semantic_confidence["nostalgia"],
                playfulness=semantic_confidence["playfulness"],
                cinematic=semantic_confidence["cinematic"],
            ),

            metadata=VibeMetadata(
                model_name=IMAGE_MODEL_NAME,
                model_version=CLIP_PRETRAINED,
                processing_status="completed",
            ),
        )

        return ImageAnalysisResult(
            input_id=input_id,
            uvr_profile=uvr_profile,
            image_embedding=embedding_list,
            visual_features=visual_features,
            image_width=image_width,
            image_height=image_height,
        )

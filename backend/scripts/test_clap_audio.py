from pathlib import Path
import time

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from transformers import ClapModel, ClapProcessor


MODEL_NAME = "openmirlab/larger_clap_music"

AUDIO_PATH = (
    Path(__file__).resolve().parents[1]
    / "datasets"
    / "music_eval"
    / "test_music.wav"
)

TEXT_PROMPTS = [
    "A calm ambient instrumental with soft piano notes and warm sustained chords.",
    "A relaxing acoustic guitar instrumental.",
    "A slow orchestral cinematic soundtrack.",
    "A person speaking in a quiet room.",
    "A dark atmospheric electronic music track.",
    "A cheerful upbeat electronic dance music track with a strong beat.",
    "A fast aggressive heavy metal song with distorted electric guitars and drums.",
]


def main():
    print("Loading audio...")

    if not AUDIO_PATH.exists():
        raise FileNotFoundError(
            f"Audio file not found: {AUDIO_PATH}\n"
            "Place test_music.wav inside backend/datasets/music_eval/"
        )

    audio, sample_rate = sf.read(str(AUDIO_PATH))

    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)

    if sample_rate != 48000:
        raise ValueError(f"Expected 48000 Hz audio, received {sample_rate} Hz")

    if len(audio) == 0:
        raise ValueError("Audio file is empty.")

    if not np.isfinite(audio).all():
        raise ValueError("Audio contains invalid numerical values.")

    if np.max(np.abs(audio)) < 1e-6:
        raise ValueError("Audio is silent.")

    duration = len(audio) / sample_rate

    print(f"Audio duration: {duration:.1f} seconds")

    print("\nLoading CLAP processor...")
    processor = ClapProcessor.from_pretrained(MODEL_NAME)

    print("Loading CLAP model...")
    model = ClapModel.from_pretrained(MODEL_NAME)
    model.eval()

    print("\nGenerating audio embedding...")

    start_time = time.time()

    audio_inputs = processor(
        audio=[audio.astype(np.float32)],
        sampling_rate=sample_rate,
        return_tensors="pt",
    )

    with torch.no_grad():
        audio_output = model.get_audio_features(
            input_features=audio_inputs["input_features"],
            is_longer=audio_inputs.get("is_longer"),
        )

    audio_embedding = F.normalize(
        audio_output.pooler_output,
        p=2,
        dim=-1,
    )

    print("Generating text embeddings...")

    text_inputs = processor(
        text=TEXT_PROMPTS,
        return_tensors="pt",
        padding=True,
    )

    with torch.no_grad():
        text_output = model.get_text_features(
            input_ids=text_inputs["input_ids"],
            attention_mask=text_inputs["attention_mask"],
        )

    text_embeddings = F.normalize(
        text_output.pooler_output,
        p=2,
        dim=-1,
    )

    similarities = (
        audio_embedding @ text_embeddings.T
    ).squeeze(0)

    inference_time = time.time() - start_time

    print("\n========== CLAP AUDIO EVALUATION ==========")

    print(f"Embedding shape: {tuple(audio_embedding.shape)}")
    print(f"Embedding norm: {audio_embedding.norm().item():.4f}")
    print(f"Inference time: {inference_time:.2f} seconds")

    print("\nSimilarity rankings:")

    ranked_results = sorted(
        zip(similarities.tolist(), TEXT_PROMPTS),
        reverse=True,
    )

    for score, prompt in ranked_results:
        print(f"{score:.4f} | {prompt}")

    print("\nCLAP AUDIO TEST COMPLETED")


if __name__ == "__main__":
    main()
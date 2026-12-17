# Unified Vibe Representation (UVR)

## 1. Overview

UVR is a standardized representation of emotional and aesthetic characteristics extracted from text, images, and audio.

Its purpose is to provide a common feature structure that enables cross-domain vibe comparison and retrieval.

Schema version: 2.0

## 2. Core Features

All numerical features use a normalized range from 0.0 to 1.0.

| Feature | Description |
|---|---|
| valence | Negative to positive emotional tone |
| arousal | Calm to highly energetic |
| dominance | Powerless or submissive to confident or in-control |
| warmth | Cold to warm aesthetic quality |
| darkness | Bright or light to dark aesthetic quality |
| tension | Relaxed to tense |
| organicness | Synthetic to natural or organic |
| nostalgia | Not nostalgic to strongly nostalgic |
| playfulness | Serious to playful |
| cinematic | Everyday to cinematic quality |

Features may be null when the analyzer cannot estimate them reliably.

## 3. Feature Categories

### Core affect
- valence
- arousal
- dominance

### Aesthetic features
- warmth
- darkness
- tension
- organicness

### Experimental features
- nostalgia
- playfulness
- cinematic

Experimental features require additional evaluation before being treated as reliable.

## 4. Modality-Specific Features

Some characteristics are meaningful only for particular modalities.

Examples:
- Audio: tempo, acousticness, spectral characteristics.
- Image: brightness, contrast, saturation, dominant colors.
- Text: emotion probabilities, semantic embeddings.

These features remain separate from the shared UVR representation.

## 5. Confidence

Each estimated UVR feature must have a corresponding confidence value between 0.0 and 1.0.

If a feature is null, its confidence must also be null.

Confidence represents the reliability of the estimator and should not automatically be interpreted as a calibrated probability.

## 6. Metadata

Each UVR profile contains:

- schema_version
- input_id
- modality
- model_name
- model_version
- processing_status

Supported modalities:
- text
- image
- audio
- fused

Supported processing statuses:
- completed
- failed
- partial

## 7. Fusion Rules

1. Raw embeddings from unrelated models must never be directly averaged.
2. Only compatible, normalized UVR features may be fused.
3. Missing features must be ignored during fusion.
4. Feature confidence must influence fusion weights.
5. Fusion must preserve the provenance of contributing modalities.
6. Modality-specific features must not be treated as universal features.

## 8. Cross-Domain Retrieval

The system will initially use pretrained multimodal encoders:

- CLIP for text-image similarity.
- CLAP for text-audio similarity.

For image-to-audio and audio-to-image retrieval, text descriptions may act as an intermediate semantic bridge.

UVR features can supplement retrieval and provide interpretable comparisons.

## 9. Evaluation

Evaluation will include:

- Text emotion classification metrics.
- Image-text retrieval relevance.
- Audio-text retrieval relevance.
- Cross-domain retrieval Precision@K and Recall@K.
- Human evaluation of vibe similarity.
- Agreement between predicted UVR features and human annotations.

Subjective features require human-labelled evaluation data before being considered reliable.
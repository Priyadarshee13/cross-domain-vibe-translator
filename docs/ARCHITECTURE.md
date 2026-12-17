# Architecture

Browser (React)
  -> FastAPI REST API
     -> input validation / file storage
     -> modality services
        - text_service: text embedding + emotion probabilities
        - image_service: CLIP embedding + visual descriptors
        - audio_service: Librosa features
     -> fusion_service: normalize + weighted aggregation
     -> matching_service: cosine similarity + recommendation ranking
     -> persistence (SQLite for MVP; PostgreSQL later)

## Core design rule
Keep each modality encoder independent. Each service returns a common response shape:
`{ modality, embedding, descriptors, confidence, model_version }`.

Do not average raw vectors from unrelated models directly. Project/normalize each modality into a common feature schema first, or compare modality embeddings through a calibrated similarity layer.

## Initial shared feature schema
Use a documented 12-20 dimensional interpretable vector, e.g.:
- valence (negative-to-positive)
- arousal (calm-to-energetic)
- intensity
- warmth
- darkness
- nostalgia
- playful
- cinematic
- acoustic
- electronic
- organic
- minimal

The exact dimensions and mapping rules must be versioned and evaluated. Values are estimates, not objective truths.

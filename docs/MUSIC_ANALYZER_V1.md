# Music Analyzer V1

## 1. Overview

The Music Analyzer is the audio-processing component of the Cross-Domain Vibe Translator.

Its purpose is to analyze music and extract semantic and acoustic characteristics, converting them into the project's shared Unified Vibe Representation (UVR).

This allows music to be compared with other modalities, including text and images, using a common representation.

### Key capabilities

- Audio file validation and preprocessing.
- Music embedding generation using CLAP.
- Semantic vibe analysis.
- Acoustic feature extraction.
- UVR profile generation.
- REST API integration through FastAPI.

## 2. Model Architecture

### CLAP

The analyzer uses Contrastive Language-Audio Pretraining (CLAP), which maps audio and natural-language descriptions into a shared embedding space.

**Model:** `openmirlab/larger_clap_music`

**Implementation:** Hugging Face Transformers

**Inference device:** CPU

**Embedding dimension:** 512

**Sample rate:** 48,000 Hz

The model and processor are loaded locally using `from_pretrained()`.

No paid inference API is required.

### Why CLAP?

CLAP allows the system to compare music with descriptive text prompts.

For example, an audio recording can be compared against descriptions such as:

- Calm ambient instrumental music.
- Energetic electronic dance music.
- Dark atmospheric music.
- Emotional orchestral soundtrack.

The resulting similarities help estimate semantic characteristics of the audio.

## 3. Audio Processing Pipeline

The analyzer follows this pipeline:

1. Receive an audio file.
2. Validate the file extension and existence.
3. Load the audio using Librosa.
4. Convert audio to mono.
5. Resample audio to 48 kHz.
6. Validate duration and audio signal.
7. Divide longer recordings into multiple windows.
8. Generate CLAP audio embeddings.
9. Generate semantic reference text embeddings.
10. Calculate semantic similarity scores.
11. Convert semantic scores into UVR features.
12. Extract acoustic characteristics.
13. Return the final analysis result.

### Audio validation

Supported formats:

- WAV
- MP3
- FLAC
- OGG
- OGA

Constraints:

- Minimum duration: 2 seconds.
- Maximum duration: 300 seconds.
- Silent or invalid audio is rejected.

### Windowing

The analyzer uses audio windows of up to 10 seconds.

For longer recordings, three evenly spaced windows are selected. Their normalized embeddings are averaged to produce a final audio representation.

This provides a practical first version for analyzing longer recordings without processing the entire recording as one input.

## 4. Unified Vibe Representation

The Music Analyzer generates nine semantic UVR features.

| Feature | Description |
|---|---|
| Valence | Positive or negative emotional character |
| Arousal | Energy and intensity |
| Warmth | Warm and comforting character |
| Darkness | Dark or melancholic character |
| Tension | Suspense and emotional pressure |
| Organicness | Natural or acoustic character |
| Nostalgia | Nostalgic or reminiscent character |
| Playfulness | Playful or lighthearted character |
| Cinematic | Film-like or atmospheric character |

Each supported feature is normalized to a value between 0 and 1.

Dominance is currently unsupported by the Music Analyzer and is represented as null.

### Semantic estimation

The analyzer uses positive and negative descriptive text prompts for each semantic feature.

It compares the audio embedding against the corresponding text embeddings.

The similarity differences are transformed into normalized feature values.

Confidence values are also generated from the similarity differences.

**Important:** These values are heuristic estimates. They are not calibrated probabilities or measurements of human emotional perception.

## 5. Acoustic Feature Extraction

In addition to semantic analysis, the service extracts seven acoustic characteristics.

| Feature | Description |
|---|---|
| Duration | Total audio duration in seconds |
| Sample Rate | Audio sampling frequency |
| Tempo | Estimated beats per minute |
| RMS Energy | Average signal energy |
| Spectral Centroid | Approximation of spectral brightness |
| Spectral Rolloff | Frequency below which most spectral energy is concentrated |
| Zero Crossing Rate | Frequency of signal sign changes |

These features provide measurable acoustic information alongside the semantic UVR representation.

Acoustic characteristics and semantic characteristics are kept separate in the analysis result.

## 6. Backend Integration

The analyzer is implemented in:

`backend/app/services/music_service.py`

The audio API endpoint is integrated into:

`backend/app/routes.py`

### API endpoint

`POST /api/v1/analyze/audio`

The endpoint accepts an uploaded audio file and returns its analysis.

### Response structure

The response contains:

- Input ID
- UVR profile
- Audio embedding
- Acoustic features
- Modality information
- Original filename

The generated audio embedding contains 512 normalized dimensions.

The UVR profile follows the shared project schema, including its schema version, modality, features, confidence values, and metadata.

### API implementation details

- FastAPI handles file uploads.
- File size is limited to 50 MB.
- Unsupported formats are rejected.
- Model initialization and inference run through a thread pool.
- Temporary uploaded files are cleaned up after processing.
- Analysis errors are returned through HTTP error responses.

## 7. Testing and Evaluation

### Unit testing

The Music Analyzer includes automated tests for:

- Service initialization.
- Successful audio analysis.
- Embedding normalization.
- UVR feature validation.
- Silent audio rejection.
- Unsupported format rejection.
- Missing file handling.
- Minimum duration validation.
- Windowing of longer recordings.

The audio API also has tests for:

- Successful upload.
- Unsupported file formats.
- Empty uploads.
- Oversized uploads.
- Analysis failures.

### CLAP smoke test

A synthetic 15-second ambient instrumental recording was used to test real model inference.

Test configuration:

| Parameter | Result |
|---|---|
| Duration | 15 seconds |
| Sample Rate | 48,000 Hz |
| Embedding Dimension | 512 |
| Embedding Norm | 1.0000 |
| Inference Time | Approximately 0.66 seconds |

The highest similarity was obtained for the description:

" A calm ambient instrumental with soft piano notes and warm sustained chords. "

The aggressive heavy metal description received a substantially lower similarity score.

This is an encouraging technical smoke test, not a benchmark of general music-understanding accuracy.

### Automated test suite

The complete backend test suite passed:

**49 tests passed.**

The API tests use mocked MusicService instances, while the separate CLAP smoke test verifies actual model inference.

## 8. Current Limitations

The current implementation is a functional V1, with several limitations:

1. Semantic feature scores are heuristic and have not been calibrated against human annotations.
2. Real-audio evaluation currently uses only one synthetic recording.
3. The semantic reference prompts may not capture every musical genre or emotional interpretation.
4. Tempo and other acoustic measurements may be unreliable for some complex audio recordings.
5. The current windowing strategy samples longer recordings rather than analyzing every segment.
6. No large-scale human-annotated music evaluation dataset has been established.

The current results should therefore be treated as preliminary engineering validation rather than evidence of general model accuracy.

## 9. Future Improvements

Potential improvements include:

- Build a diverse music evaluation dataset.
- Evaluate multiple genres and musical moods.
- Introduce human annotations for semantic feature validation.
- Improve semantic reference prompts.
- Calibrate UVR feature scores and confidence values.
- Evaluate longer recordings and different audio conditions.
- Implement music similarity retrieval.
- Integrate music recommendations with the shared UVR representation.
- Support cross-modal retrieval between text, images, and music.

## 10. Conclusion

Music Analyzer V1 establishes the audio-analysis component of the Cross-Domain Vibe Translator.

It combines CLAP-based semantic embeddings, heuristic UVR feature estimation, acoustic feature extraction, and FastAPI integration.

The implementation has passed its current automated tests and a real-model inference smoke test.

It provides the foundation for future music retrieval, recommendation, and cross-modal vibe matching.
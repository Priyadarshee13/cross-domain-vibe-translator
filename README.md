# Cross-Domain Vibe Translator

A multimodal AI system designed to understand, represent, compare, and translate emotional and semantic characteristics across different domains, including text, images, music, and movies.

The project introduces a **Unified Vibe Representation (UVR)**, a shared feature space that describes the emotional and semantic characteristics of different modalities.

The ultimate goal is to build a cross-domain recommendation system capable of finding content with similar vibes, even when that content belongs to entirely different modalities.

## Project Overview

Traditional recommendation systems primarily rely on categories, tags, user preferences, or collaborative filtering.

Cross-Domain Vibe Translator explores a different approach: understanding the underlying vibe of content and representing it through a unified numerical representation.

For example:

- A user provides a text prompt describing a peaceful, nostalgic atmosphere.
- The system generates its UVR profile.
- It searches for images, music, and movies with similar characteristics.
- It returns recommendations with explainable similarity scores.

## Unified Vibe Representation (UVR)

The system represents content using ten normalized dimensions:

| Feature | Description |
|---|---|
| Valence | Positive or negative emotional tone |
| Arousal | Calmness or intensity |
| Dominance | Sense of control or power |
| Warmth | Emotional warmth or coldness |
| Darkness | Lightheartedness or dark atmosphere |
| Tension | Relaxation or suspense |
| Organicness | Natural or artificial characteristics |
| Nostalgia | Connection to memories and the past |
| Playfulness | Seriousness or playfulness |
| Cinematic | Ordinary or dramatic atmosphere |

Each supported feature is represented on a scale from 0 to 1.

Unsupported features remain null rather than receiving fabricated values.

## Supported Modalities

### 1. Text Semantic Analyzer

**Status: V1 Completed**

Analyzes text to extract emotional and semantic characteristics.

**Technologies:**
- Hugging Face Transformers
- DistilRoBERTa emotion classifier
- Sentence Transformers
- all-MiniLM-L6-v2

**Capabilities:**
- Emotion classification
- Semantic embedding generation
- UVR feature extraction
- Semantic reference-based scoring

### 2. Image Semantic Analyzer

**Status: V1 Completed**

Analyzes images to extract visual and semantic characteristics.

**Technologies:**
- OpenCLIP
- ViT-B-32
- LAION pretrained weights
- PyTorch
- OpenCV

**Capabilities:**
- Image embedding generation
- Semantic vibe extraction
- Visual feature extraction
- Image similarity retrieval

Image embeddings are 512-dimensional.

### 3. Music Semantic Analyzer

**Status: V1 Completed**

Analyzes audio files to understand their musical and emotional characteristics.

**Technologies:**
- CLAP
- openmirlab/larger_clap_music
- Librosa
- PyTorch

**Capabilities:**
- Audio embedding generation
- Semantic music understanding
- UVR feature extraction
- Acoustic feature extraction
- Audio similarity analysis

Acoustic features include tempo, RMS energy, spectral centroid, spectral rolloff, and zero-crossing rate.

Music embeddings are 512-dimensional.

### 4. Movie Semantic Analyzer

**Status: In Development**

Analyzes movie metadata to understand the emotional and semantic characteristics of films.

**Planned inputs:**
- Movie title
- Plot overview
- Genres
- Keywords
- Tagline
- Optional audience reviews

**Planned capabilities:**
- Intrinsic movie vibe extraction
- Separate audience-perceived vibe extraction
- Movie UVR generation
- Semantic movie embeddings
- Movie similarity retrieval
- Cross-domain movie recommendations

The initial implementation reuses the existing Text Analyzer and Sentence Transformer model rather than introducing another independent model.

Intrinsic movie characteristics and audience opinions are maintained as separate representations.

## System Architecture

```text
                 INPUT DATA
                     |
       +-------------+-------------+
       |             |             |
      TEXT         IMAGE         MUSIC
       |             |             |
   Text Model    OpenCLIP        CLAP
       |             |             |
       +-------------+-------------+
                     |
             MOVIE ANALYZER
                     |
              Text Service
                     |
                     |
          UNIFIED VIBE REPRESENTATION
                     |
          Feature Normalization
                     |
           Similarity Matching
                     |
          Recommendation Engine
                     |
             EXPLAINABLE
           RECOMMENDATIONS
```

The architecture is designed to support additional modalities in the future.

## Important Embedding Design

Different pretrained models generate embeddings in different vector spaces.

For example:
- Text: 384 dimensions
- Image: 512 dimensions
- Music: 512 dimensions

Even when two embeddings have the same dimensionality, they do not necessarily share the same semantic space.

Therefore, raw embeddings from unrelated models are not directly compared.

The system uses UVR features as a common representation for cross-modal similarity, while modality-specific embeddings are retained for within-modality semantic retrieval.

## Technology Stack

**Backend**
- Python
- FastAPI
- Pydantic
- NumPy

**Machine Learning**
- PyTorch
- Hugging Face Transformers
- Sentence Transformers
- OpenCLIP
- CLAP

**Feature Extraction**
- Librosa
- OpenCV

**Frontend**
- React
- JavaScript
- Tailwind CSS

**Development**
- Git
- GitHub
- VS Code
- Python Virtual Environment

## Project Development Status

| Component | Status |
|---|---|
| UVR Schema | Completed |
| Text Analyzer V1 | Completed |
| Image Analyzer V1 | Completed |
| Music Analyzer V1 | Completed |
| Movie Metadata Model | Initial implementation |
| Movie Analyzer | In Development |
| Cross-Modal Fusion | Planned |
| Recommendation Engine | Planned |
| Frontend Integration | Planned |
| Final Evaluation | Planned |

## Evaluation

The project uses engineering tests, evaluation datasets, embedding validation, and retrieval experiments to assess individual components.

Current image retrieval experiments use:
- 50 images
- 10 categories
- 30 natural-language queries

Evaluation metrics include:
- Recall@K
- Hit@K
- Mean Reciprocal Rank (MRR)

These are preliminary engineering evaluations, not claims of human-level understanding or recommendation accuracy.

## Project Objectives

1. Develop independent semantic analyzers for multiple modalities.
2. Establish a shared Unified Vibe Representation.
3. Enable cross-modal similarity comparison.
4. Develop explainable recommendation mechanisms.
5. Build a unified recommendation server.
6. Evaluate the system using structured datasets and experiments.

## Model Strategy

The project prioritizes pretrained models and locally executed inference.

Large multimodal models are not trained from scratch.

This approach reduces computational requirements while allowing independent development and evaluation of each modality.

## Disclaimer

Cross-Domain Vibe Translator is an experimental AI-based recommendation and decision-support prototype.

It is not a psychological assessment system and does not attempt to infer sensitive personal characteristics from user inputs.

## Author

**Priyadarshee Gorai**

B.Tech Computer Science and Engineering  
Artificial Intelligence and Machine Learning

KIIT University

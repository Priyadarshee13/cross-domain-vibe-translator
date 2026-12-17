# Cross-Domain Vibe Translator

A multimodal prototype that builds a user-controlled "vibe profile" from text, images and music, then compares profiles and translates a vibe between domains (for example, a text mood prompt into visual and music descriptors).

## MVP scope
- Text input -> emotion + semantic embedding
- Image upload -> CLIP image embedding + interpretable visual tags
- Music upload -> audio features (tempo, energy, spectral features) + optional pretrained audio embedding
- Normalize modality vectors -> weighted profile
- Cross-domain similarity + explainable recommendations
- FastAPI backend + React frontend

This is a decision-support/recommendation prototype, not a psychological assessment. Do not infer sensitive traits.

## Quick start
### Backend
```powershell
cd backend
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
uvicorn app.main:app --reload
```
Open http://127.0.0.1:8000/docs

### Frontend
```powershell
cd frontend
npm install
npm run dev
```

## Model strategy
Start with pretrained models and feature extraction. Do not train a large multimodal model from scratch.
- Text: Sentence Transformers (`all-MiniLM-L6-v2`) for semantic embedding; GoEmotions-compatible classifier later.
- Image: OpenAI CLIP (`openai/clip-vit-base-patch32`) for image embeddings and text-image similarity.
- Audio: Librosa handcrafted features first; add a pretrained audio embedding model only after the basic pipeline works.

## Milestones
1. API contracts + UI wireframe
2. Text and image pipelines
3. Audio pipeline
4. Feature normalization and fusion
5. Cross-domain retrieval/recommendations
6. User testing, evaluation, report and demo

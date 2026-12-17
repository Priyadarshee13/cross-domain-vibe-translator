# API contract (initial)

## POST /api/v1/analyze/text
JSON: `{ "text": "..." }`
Returns: `{ "modality": "text", "descriptors": {}, "embedding": [], "model_version": "..." }`

## POST /api/v1/analyze/image
Multipart form: `file`
Returns: `{ "modality": "image", "descriptors": {}, "embedding": [], "model_version": "..." }`

## POST /api/v1/analyze/audio
Multipart form: `file`
Returns: `{ "modality": "audio", "descriptors": {}, "embedding": [], "model_version": "..." }`

## POST /api/v1/profile/fuse
JSON: `{ "items": [analysis objects], "weights": {"text": 1, "image": 1, "audio": 1} }`

## POST /api/v1/translate
JSON: `{ "source": analysis object, "target_modality": "audio" }`
Returns: ranked target descriptors/recommendations with explanation.

## GET /api/v1/health
Returns service status.

All endpoints should return clear 4xx errors for unsupported file types, oversized files, empty text, and missing modalities.

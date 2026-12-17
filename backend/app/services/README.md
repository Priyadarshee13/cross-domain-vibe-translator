Implement one service per modality:
- text_service.py -> encode_text(text)
- image_service.py -> encode_image(image_bytes)
- audio_service.py -> extract_audio_features(audio_bytes)
- fusion_service.py -> fuse(analysis_items, weights)
- matching_service.py -> translate(source_profile, target_modality)

Each encoder should return normalized, versioned output and unit tests. Keep model loading cached at process startup, not on every request.

self.reference_embeddings = {}

for feature, references in FEATURE_REFERENCES.items():
    positive = self.embedding_model.encode(
        references["positive"],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    negative = self.embedding_model.encode(
        references["negative"],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    self.reference_embeddings[feature] = {
        "positive": np.mean(positive, axis=0),
        "negative": np.mean(negative, axis=0),
    }
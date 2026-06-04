import numpy as np
import pickle
import os


class MiniVectorDB:
    def __init__(self, storage_path="vector_db.pkl"):
        """Initializes the DB and loads data from the file if it exists."""
        self.storage_path = storage_path
        self.vectors = None  # NumPy array of shape (N, Dimensions)
        self.metadata = []  # List of dictionaries
        self._load()

    def add(self, vector, meta: dict):
        """Adds a single vector and its associated metadata."""
        vector = np.array(vector, dtype=np.float32)

        if self.vectors is None:
            # Initialize storage with the first vector's shape
            self.vectors = vector.reshape(1, -1)
        else:
            # Stack the new vector onto existing ones
            self.vectors = np.vstack([self.vectors, vector])

        self.metadata.append(meta)

    def query(self, query_vector, k=5):
        """Finds the top-k most similar vectors using Cosine Similarity."""
        if self.vectors is None:
            return []

        query_vector = np.array(query_vector, dtype=np.float32).reshape(1, -1)

        # 1. Normalize vectors to unit length for Cosine Similarity
        # (Using dot product on normalized vectors is equivalent to Cosine Similarity)
        norm_vectors = self.vectors / np.linalg.norm(self.vectors, axis=1, keepdims=True)
        norm_query = query_vector / np.linalg.norm(query_vector)

        # 2. Calculate dot products (similarities)
        similarities = np.dot(norm_vectors, norm_query.T).flatten()

        # 3. Get indices of top-k highest scores
        # argsort gives ascending, so we take the last k and reverse them
        top_indices = np.argsort(similarities)[-k:][::-1]

        results = []
        for idx in top_indices:
            results.append({
                "metadata": self.metadata[idx],
                "score": float(similarities[idx])
            })
        return results

    def save(self):
        """Saves the current state to the disk."""
        with open(self.storage_path, "wb") as f:
            pickle.dump({"vectors": self.vectors, "metadata": self.metadata}, f)

    def _load(self):
        """Loads data from disk if the file exists."""
        if os.path.exists(self.storage_path):
            with open(self.storage_path, "rb") as f:
                data = pickle.load(f)
                self.vectors = data["vectors"]
                self.metadata = data["metadata"]

    def __len__(self):
        return len(self.metadata)
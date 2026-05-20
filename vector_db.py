import math

class VectorDB:
    def __init__(self, dim=None):
        self.dim = dim
        self.items = []
        self.current_id = 0

    def insert(self, embedding, metadata):
        if self.dim is None:
            self.dim = len(embedding)
        elif len(embedding) != self.dim:
            raise ValueError(f"Expected embedding dimension {self.dim}, got {len(embedding)}")

        idx = self.current_id
        self.items.append({
            "id": idx,
            "embedding": embedding,
            "metadata": metadata,
        })
        self.current_id += 1

    def search(self, query, k=5):
        scored = []
        for item in self.items:
            scored.append((self._cosine_distance(query, item["embedding"]), item))

        scored.sort(key=lambda row: row[0])
        return [
            {
                "id": item["id"],
                "distance": float(distance),
                "metadata": item["metadata"],
            }
            for distance, item in scored[:k]
        ]

    @staticmethod
    def _cosine_distance(a, b):
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))
        if norm_a == 0 or norm_b == 0:
            return 1.0
        return 1.0 - (dot / (norm_a * norm_b))

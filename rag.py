from ollama_client import embed_text, generate
from vector_db import VectorDB

class RAGPipeline:
    def __init__(self):
        self.db = VectorDB()

    def insert_document(self, text):
        embedding = embed_text(text)
        self.db.insert(embedding, text)

    def ask(self, question):
        q_embedding = embed_text(question)

        contexts = self.db.search(q_embedding, k=3)

        context_text = "\n".join(
            [c["metadata"] for c in contexts]
        )

        prompt = f"""
        Context:
        {context_text}

        Question:
        {question}

        Answer:
        """

        return generate(prompt)
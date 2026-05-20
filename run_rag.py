from rag import RAGPipeline


def main():
    rag = RAGPipeline()

    print("Adding sample documents...")
    rag.insert_document("Ollama is running locally on port 11434.")
    rag.insert_document("A vector database stores embeddings and searches by similarity.")
    rag.insert_document("This project uses nomic-embed-text for embeddings and llama3.2 for answers.")

    question = input("Ask a question: ")
    print()
    print(rag.ask(question))


if __name__ == "__main__":
    main()

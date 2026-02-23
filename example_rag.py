import os
from dotenv import load_dotenv
from rag_core import SimpleRAG, create_demo_file

load_dotenv()


def run_demo():
    file_path = "docs/demo.txt"

    if not os.path.exists(file_path):
        print("Creating demo knowledge base...")
        file_path = create_demo_file()

    rag = SimpleRAG()
    rag.init_index()

    docs = rag.load_file(file_path)
    rag.build_store(docs)

    print("\nDemo RAG ready. Type 'q' to exit.")

    while True:
        q = input("\nAsk: ").strip()

        if q.lower() in ["q", "quit", "exit"]:
            break

        if not q:
            continue

        result = rag.ask(q)
        print("\nAnswer:\n", result["answer"])


if __name__ == "__main__":
    run_demo()
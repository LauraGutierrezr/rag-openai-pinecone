import os
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from rag_core import SimpleRAG

load_dotenv()


def load_docs(path):
    loader = DirectoryLoader(
        path,
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"}
    )
    return loader.load()


def run_rag(folder="docs"):
    """Run an interactive RAG over all .txt files in a folder"""
    if not os.path.exists(folder):
        os.makedirs(folder)
        print(f"Folder '{folder}' created. Add .txt files and run again.")
        return

    files = [f for f in os.listdir(folder) if f.endswith(".txt")]
    if not files:
        print("No .txt files found.")
        return

    print(f"Found {len(files)} file(s)")

    rag = SimpleRAG()
    rag.init_index()

    docs = load_docs(folder)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    parts = splitter.split_documents(docs)
    rag.build_store(parts)

    print("\nRAG ready. Ask questions (type 'q' to exit)")

    while True:
        q = input("\nQuestion: ").strip()
        if q.lower() in ["q", "quit", "exit"]:
            break
        if not q:
            continue

        result = rag.ask(q)
        print("\nAnswer:\n", result["answer"])


if __name__ == "__main__":
    run_rag()
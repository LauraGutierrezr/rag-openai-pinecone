# RAG with OpenAI and Pinecone

This repository implements a small Retrieval-Augmented Generation (RAG) system
using **LangChain**, **OpenAI** (for embeddings and LLM), and **Pinecone** as
the vector database.

There are two main entry points:
- `example_rag.py`: builds a tiny demo knowledge base from a single text file.
- `document_rag.py`: indexes all `.txt` files inside a `docs/` folder.

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
	- [Key Components](#key-components)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
	- [1. Clone the repository](#1-clone-the-repository)
	- [2. Create and activate a virtual environment](#2-create-and-activate-a-virtual-environment)
	- [3. Install dependencies](#3-install-dependencies)
- [Configuration](#configuration)
- [Running the examples](#running-the-examples)
	- [Demo with a single file](#demo-with-a-single-file)
	- [RAG over a docs/ folder](#rag-over-a-docs-folder)
- [Project explanation](#project-explanation)


---

## Overview

Retrieval-Augmented Generation (RAG) combines:

- a **retriever**, which finds the most relevant text chunks from a knowledge
	base (stored as vector embeddings in Pinecone), and
- a **generator**, which is a Large Language Model (LLM) that uses both the
	question and retrieved context to produce grounded answers.

This project follows the official LangChain RAG tutorial structure, adapted to
use Pinecone as the vector store and OpenAI for both embeddings and LLM.

---

## Architecture

The core logic lives in `rag_core.py`, which defines the `SimpleRAG` class
used by both entry-point scripts.

```text
example_rag.py / document_rag.py
				│
				└── SimpleRAG (rag_core.py)
							├── OpenAIEmbeddings
							├── Pinecone index + vector store
							└── ChatOpenAI LLM chain
```

### Key Components

- `SimpleRAG` (in `rag_core.py`): encapsulates the full RAG pipeline.
	- creates / connects to a Pinecone index.
	- builds a `PineconeVectorStore` from LangChain.
	- exposes `build_store`, `ask`, and an internal `chain()` that wires
		retriever → prompt → LLM.
- `example_rag.py`: minimal interactive CLI that creates a demo text file (if
	needed), builds the index, and lets you ask free-form questions.
- `document_rag.py`: loads all `.txt` documents under `docs/` using
	`DirectoryLoader`, splits them into chunks, builds the vector store, and
	provides an interactive Q&A loop.

---

## Prerequisites

- Python 3.10+ (recommended)
- An OpenAI API key
- A Pinecone API key and environment
- Git (to clone the repository)

You should already be familiar with the basic LangChain LLM Chain tutorial and
the LangChain RAG tutorial, as described in the lab instructions.

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/LauraGutierrezr/rag-openai-pinecone.git
cd rag-openai-pinecone
```

### 2. Create and activate a virtual environment

On macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Configuration

Create a `.env` file in the project root with at least the following
variables (never commit your real keys):

```env
OPENAI_API_KEY=your_openai_api_key_here
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_INDEX_NAME=simple-rag
PINECONE_ENVIRONMENT=us-east-1
```

- `PINECONE_INDEX_NAME`: optional, defaults to `simple-rag` if not set.
- `PINECONE_ENVIRONMENT`: optional; must match the region where your Pinecone
	serverless index is created (e.g. `us-east-1`).

Both `example_rag.py` and `document_rag.py` automatically call
`load_dotenv()`, so environment variables from `.env` are loaded when you run
the scripts.

---

## Running the examples

Make sure your virtual environment is active and `.env` is configured.

### Demo with a single file

This script creates a simple text file under `docs/demo.txt` (if it does not
exist yet), indexes it into Pinecone, and starts an interactive Q&A loop.

```bash
python example_rag.py
```

You can then type natural language questions. Type `q`, `quit`, or `exit` to
end the session.

### RAG over a `docs/` folder

To run a RAG over your own `.txt` documents:

1. Create a `docs/` folder in the project root (if it does not exist).
2. Add one or more `.txt` files into `docs/`.
3. Run:

```bash
python document_rag.py
```

The script will:
- load all `.txt` files from `docs/` using `DirectoryLoader`,
- split them into overlapping chunks using `RecursiveCharacterTextSplitter`,
- build a Pinecone-backed vector store, and
- start an interactive Q&A session over those documents.

---

## Project explanation

Conceptually, the pipeline works as follows:

1. **Load documents**: from a single file (`example_rag.py`) or from a
	 directory (`document_rag.py`).
2. **Chunk documents**: long documents are split into overlapping chunks using
	 `RecursiveCharacterTextSplitter` for better retrieval quality.
3. **Embed chunks**: each chunk is converted into a vector using
	 `OpenAIEmbeddings` (`text-embedding-3-small`).
4. **Store in Pinecone**: the vectors are stored in a Pinecone index via
	 `PineconeVectorStore`.
5. **Retrieve relevant chunks**: at query time, the most similar chunks are
	 retrieved from Pinecone.
6. **Generate answer**: a `ChatOpenAI` model (`gpt-4o-mini`) receives a prompt
	 that includes both the question and the retrieved context, and returns a
	 grounded answer.

This structure follows the RAG tutorial pattern: retriever + LLM chain stitched
with LangChain `Runnable` components.

---

## Notes

- This repository corresponds to the **RAG project** part of the lab.
	The basic LangChain LLM Chain tutorial should live in a separate repository
	as requested in the instructions.
- Never hardcode API keys in the code; always use environment variables or a
	`.env` file (which should be excluded from version control).

---

**Author**: Laura Gutierrez  
**Framework**: LangChain  
**LLM Provider**: OpenAI  
**Vector DB**: Pinecone

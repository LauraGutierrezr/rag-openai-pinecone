import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain.prompts import ChatPromptTemplate
from langchain.schema.runnable import RunnablePassthrough
from langchain.schema import StrOutputParser
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader

load_dotenv()


class SimpleRAG:
    """Minimal RAG pipeline using OpenAI + Pinecone via LangChain

    1. Create / connect to a Pinecone index
    2. Build a vector store from documents using OpenAI embeddings
    3. Expose a retriever and an LLM chain to answer questions
    """

    def __init__(self):
        self.embed = OpenAIEmbeddings(
            model="text-embedding-3-small"
        )

        self.llm = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0
        )

        self.pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
        self.index = os.getenv("PINECONE_INDEX_NAME", "simple-rag")

        self.store = None
        self.ret = None

    def init_index(self):
        names = [i.name for i in self.pc.list_indexes()]

        if self.index not in names:
            self.pc.create_index(
                name=self.index,
                dimension=1536,
                metric="cosine",
                spec=ServerlessSpec(
                    cloud="aws",
                    region=os.getenv("PINECONE_ENVIRONMENT", "us-east-1")
                )
            )

    def load_file(self, path):
        """Load a single text file and split it into chunks"""
        loader = TextLoader(path, encoding="utf-8")
        docs = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=150
        )

        return splitter.split_documents(docs)

    def build_store(self, docs):
        """Build the Pineconebacked vector store from a list of document"""
        self.store = PineconeVectorStore.from_documents(
            documents=docs,
            embedding=self.embed,
            index_name=self.index
        )

        self.ret = self.store.as_retriever(search_kwargs={"k": 3})

    def chain(self):
        template = """

Context:
{context}

Question:
{question}

If the answer is not in the context, say so.
"""
        prompt = ChatPromptTemplate.from_template(template)

        return (
            {"context": self.ret, "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )

    def ask(self, q):
        """Run a query through the RAG chain and return answer + sources."""
        if not self.ret:
            raise ValueError("Index not ready.")

        ch = self.chain()
        docs = self.ret.get_relevant_documents(q)
        ans = ch.invoke(q)

        return {
            "question": q,
            "answer": ans,
            "sources": docs
        }


def create_demo_file():
    os.makedirs("docs", exist_ok=True)

    content = """RAG (Retrieval-Augmented Generation) combines retrieval from a vector database 
with a language model to produce grounded answers.

Pinecone is a vector database used to store embeddings
Embeddings convert text into numeric vectors
Large Language Models generate natural language answers"""

    path = "docs/demo.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)

    return path
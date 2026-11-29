import argparse
import os
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams
import requests


def load_pdf_source(pdf_source: Path):
    if pdf_source.is_file():
        if pdf_source.suffix.lower() != ".pdf":
            raise ValueError(f"Not a PDF file: {pdf_source}")
        pdf_files = [pdf_source]
    elif pdf_source.is_dir():
        pdf_files = sorted(
            (
                path
                for path in pdf_source.rglob("*")
                if path.is_file() and path.suffix.lower() == ".pdf"
            ),
            key=lambda path: str(path).lower(),
        )
    else:
        raise FileNotFoundError(f"PDF source does not exist: {pdf_source}")

    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in: {pdf_source}")

    documents = []
    for pdf_path in pdf_files:
        print(f"Loading document: {pdf_path}")
        try:
            pdf_documents = PyPDFLoader(str(pdf_path)).load()
            for document in pdf_documents:
                if not document.page_content.strip():
                    continue
                document.metadata["source_file"] = pdf_path.name
                document.metadata["source_path"] = str(pdf_path)
                document.metadata["page_num"] = document.metadata.get("page", 0) + 1
                documents.append(document)
        except Exception as exc:
            print(f"Skipping {pdf_path.name}: {exc}")

    if not documents:
        raise RuntimeError("No non-empty PDF pages could be loaded.")

    print(
        f"Loaded {len(documents)} non-empty page(s) from "
        f"{len(pdf_files)} PDF file(s)."
    )
    return documents


def build_rag_chain(documents, api_key: str):
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\nQ", "\n\n", "\n", " ", ""],
        chunk_size=500,
        chunk_overlap=50,
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Created {len(chunks)} Q&A-aware text chunks.")

    print("Creating embeddings and indexing PDFs into Qdrant...")
    embeddings = FastEmbedEmbeddings()
    client = QdrantClient(location=":memory:")
    client.create_collection(
        collection_name="rag_collection",
        vectors_config=VectorParams(size=384, distance=Distance.COSINE),
    )

    vectorstore = QdrantVectorStore(
        client=client,
        collection_name="rag_collection",
        embedding=embeddings,
    )
    vectorstore.add_documents(chunks)
    print("Indexing complete!")

    llm = ChatNVIDIA(
        model="nvidia/nemotron-3.5-lightning-30b-a3b",
        nvidia_api_key=api_key,
        temperature=0.1,
        max_completion_tokens=1024,
    )
    llm._client.timeout = 180

    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a precise Question-and-Answer study assistant. "
                "Answer the user's question based ONLY on the provided PDF context.\n"
                "Rules:\n"
                "1. Give the direct, accurate answer from the matching Q&A entry.\n"
                "2. Always cite the Question number (if present), PDF filename, and Page number.\n"
                "3. If the answer is not in the context, state: 'I could not find that in the provided PDF.'\n\n"
                "Context:\n{context}",
            ),
            ("human", "{question}"),
        ]
    )
    rag_chain = prompt | llm | StrOutputParser()
    return retriever, rag_chain


def query_rag(question: str, retriever, rag_chain):
    print("\n" + "=" * 60)
    print(f"Query: {question}")
    print("=" * 60)

    retrieved_documents = retriever.invoke(question)
    print(f"\nRetrieved {len(retrieved_documents)} relevant chunk(s):")

    formatted_chunks = []
    for index, document in enumerate(retrieved_documents, start=1):
        source_file = document.metadata.get("source_file", "Unknown")
        page_num = document.metadata.get("page_num", "Unknown")
        content = document.page_content.strip()
        preview = content.replace("\n", " ")[:140]

        print(f" [{index}] {source_file} (Page {page_num}): {preview}...")
        formatted_chunks.append(
            f"[Source: {source_file} | Page: {page_num}]\n{content}"
        )

    context = "\n\n---\n\n".join(formatted_chunks)
    print("\nGenerating answer...")

    for attempt in range(1, 4):
        try:
            response = rag_chain.invoke(
                {"context": context, "question": question}
            )
            break
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
            if attempt == 3:
                raise RuntimeError(
                    "The NVIDIA API did not respond after 3 attempts. "
                    "Check your internet connection and API key."
                ) from exc
            print(f"API attempt {attempt} timed out; retrying...")
            time.sleep(5)

    print("\nAnswer:")
    print(response)
    print("=" * 60)
    return response


if __name__ == "__main__":
    script_dir = Path(__file__).resolve().parent
    project_dir = script_dir.parent
    load_dotenv(script_dir / ".env")
    load_dotenv(project_dir / ".env")
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Answer questions from a Q&A PDF or folder of PDFs."
    )
    parser.add_argument(
        "pdf_source",
        nargs="?",
        default=str(script_dir),
        help="Path to the PDF file or folder containing PDFs.",
    )
    parser.add_argument(
        "question",
        nargs="?",
        default=None,
        help="Question to ask. Omit to enter interactive Q&A mode.",
    )
    args = parser.parse_args()

    api_key = os.getenv("NVIDIA_API_KEY")
    if not api_key:
        parser.exit(
            2,
            "Error: NVIDIA_API_KEY is not set.\n"
            f"Add NVIDIA_API_KEY=your_key to {script_dir / '.env'}\n",
        )

    pdf_source = Path(args.pdf_source).expanduser().resolve()
    documents = load_pdf_source(pdf_source)
    retriever, rag_chain = build_rag_chain(documents, api_key)

    if args.question:
        query_rag(args.question, retriever, rag_chain)
    else:
        print("\nInteractive Mode Ready! Ask any question from your PDF (type 'exit' to quit).")
        while True:
            question = input("\nQuestion: ").strip()
            if question.lower() in {"exit", "quit"}:
                break
            if question:
                query_rag(question, retriever, rag_chain)

# lanhchain_doc_retreiver_url_batch_env.py

import os
import json
import time
import uuid
import tempfile
from typing import List, Tuple
from dotenv import load_dotenv

from chromadb import Client as ChromaClient
from chromadb.config import Settings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_docling.loader import ExportType, DoclingLoader
from langchain_text_splitters import MarkdownHeaderTextSplitter
from openai import OpenAI
# (si tu veux Mistral : from mistralai.client import MistralClient)

# ------------- 1) Charger les clés d'API depuis .env ----------------
load_dotenv()

openai_key = os.getenv("OPENAI_API_KEY")
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")

print("OpenAI Key:", openai_key[:8] + "..." if openai_key else "non défini")
print("Mistral Key:", mistral_key[:8] + "..." if mistral_key else "non défini")

# Clients
openai_client = OpenAI(api_key=openai_key)
# mistral_client = MistralClient(api_key=mistral_key)

# ------------- 2) Charger et splitter les docs ----------------
splitter = MarkdownHeaderTextSplitter([("#", "title 1"), ("##", "title 2"), ("###", "title 3")])

def load_urls(urls: List[str]) -> List[Document]:
    chunks: List[Document] = []
    batch_size = 4
    batches = len(urls) // batch_size
    for batch_idx in range(batches + 1):
        urls_batch = urls[batch_idx * batch_size : (batch_idx + 1) * batch_size]
        if not urls_batch:
            continue
        loader = DoclingLoader(urls_batch, export_type=ExportType.MARKDOWN)
        docs = loader.load()
        for doc in docs:
            for d in splitter.split_text(doc.page_content):
                d.metadata = d.metadata or {}
                d.metadata.update({"source": doc.metadata.get("source", "unknown")})
                d.page_content = d.page_content.strip()
                chunks.append(Document(page_content=d.page_content, metadata=d.metadata))
    return chunks

urls = [
    "https://docs.langchain.com/oss/python/langchain/install",
    "https://docs.langchain.com/oss/python/langchain/quickstart",
    "https://docs.langchain.com/oss/python/langchain/agents",
]

documents = load_urls(urls)

# ------------- 3) Créer un batch JSONL pour embeddings OpenAI ----------------
def make_batch_jsonl(docs: List[Document], model: str = "text-embedding-3-small") -> Tuple[str, List[str]]:
    ids = []
    fd, path = tempfile.mkstemp(suffix=".jsonl")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        for doc in docs:
            doc_id = str(uuid.uuid4())
            ids.append(doc_id)
            body = {
                "model": model,
                "input": doc.page_content
            }
            line = {
                "custom_id": doc_id,
                "method": "POST",
                "url": "/v1/embeddings",
                "body": body
            }
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
    return path, ids

jsonl_path, chunk_ids = make_batch_jsonl(documents)

# ------------- 4) Envoyer le batch à OpenAI ----------------
up = openai_client.files.create(file=open(jsonl_path, "rb"), purpose="batch")
input_file_id = up.id

batch = openai_client.batches.create(
    input_file_id=input_file_id,
    endpoint="/v1/embeddings",
    completion_window="24h"
)
print("Batch créé:", batch.id)

def wait_for_batch(batch_id: str):
    while True:
        b = openai_client.batches.retrieve(batch_id)
        print(f"Status: {b.status}")
        if b.status in ("completed", "failed", "canceled", "expired"):
            return b
        time.sleep(5)

batch = wait_for_batch(batch.id)
if batch.status != "completed":
    raise RuntimeError(f"Batch not terminé. Status={batch.status}")

# ------------- 5) Récupérer résultats embeddings ----------------
out_file_id = batch.output_file_id
out_text = openai_client.files.content(out_file_id).text

vectors_by_id = {}
for line in out_text.splitlines():
    if not line.strip():
        continue
    obj = json.loads(line)
    cid = obj.get("custom_id")
    body = obj.get("response", {}).get("body", {})
    data = body.get("data", [])
    if cid and data:
        vectors_by_id[cid] = data[0]["embedding"]

# ------------- 6) Stocker dans Chroma ----------------
chroma_client = ChromaClient(Settings(allow_reset=True))
collection_name = "example_collection_batch_env"
try:
    chroma_client.delete_collection(collection_name)
except Exception:
    pass
collection = chroma_client.create_collection(collection_name)

texts = [d.page_content for d in documents]
metadatas = [d.metadata for d in documents]
embeddings = [vectors_by_id[cid] for cid in chunk_ids]
ids = chunk_ids

collection.add(documents=texts, embeddings=embeddings, metadatas=metadatas, ids=ids)

vector_store = Chroma(client=chroma_client, collection_name=collection_name, embedding_function=None)
retriever = vector_store.as_retriever(search_kwargs={"k": 1})

# ------------- 7) Test ----------------
res = retriever.invoke("What is LangChain?")
print(">>> Résultat:", res.page_content[:200], " | source:", res.metadata.get("source"))

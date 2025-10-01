from langchain_chroma import Chroma
from chromadb.utils import embedding_functions
from langchain_core.documents import Document
from langchain_docling.loader import ExportType, DoclingLoader
from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter
import os
from dotenv import load_dotenv

# Charger le fichier .env
load_dotenv()

# Récupérer les variables
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")

class LangChainChromaEmbeddings:
    def __init__(self):
        self.embd=embedding_functions.DefaultEmbeddingFunction()
    def embed_query(self, query):
        return self.embd([query])[0]
    def embed_documents(self,docs):
        return self.embd(docs)
embeddings=LangChainChromaEmbeddings()

vector_store = Chroma(
    collection_name="example_collection",
    embedding_function=embeddings
)

# Configuration du splitter
# from langchain_text_splitters import MarkdownHeaderTextSplitter
# /!\ MarkdownHeaderTextSplitter ne limite pas la longueur,
# TODO: il faudrait le coupler avec un Recursive pour limiter la taille des blocs
splitter = MarkdownHeaderTextSplitter([("#", "title 1"), ("##", "title 2"), ("###", "title 3")])
# Code final en combinant toute la logique


# NOTE: we could use a SitemapLoader instead
# https://python.langchain.com/docs/integrations/document_loaders/sitemap/
def load_urls(urls: List[str])->List[Document]:
  chunks=[]
  batch_size=4
  batches=len(urls)//batch_size
  for batch_idx in range(batches+1):
    print(f"Retrieving batch {batch_idx+1} over {batches+1}")
    urls_batch = urls[batch_idx*batch_size:(batch_idx+1)*batch_size]
    #print(urls_batch)
    loader = DoclingLoader(urls_batch, export_type=ExportType.MARKDOWN)
    docs = loader.load()
    # Les fonctions du splitter peuvent varier selon le type
    # Recursive possède une fonction "split_documents"
    # MarkdownTextHeader n'en possède pas, mais son "split_text" renvoie des documents
    for doc in docs:
      splitted_docs = splitter.split_text(doc.page_content)
      chunks = chunks + splitted_docs
  return chunks

langchain_docs_urls=[
    "https://docs.langchain.com/oss/python/langchain/install",
    "https://docs.langchain.com/oss/python/langchain/quickstart",
    "https://docs.langchain.com/oss/python/langchain/agents"
]


documents =load_urls(langchain_docs_urls)

vector_store.add_documents(documents)
retriever=vector_store.as_retriever(search_kwargs={
    "k":1
})
res_langchain=retriever.invoke("What is LangChain?")[0]
res_langgraph=retriever.invoke("What is LangGraph?")[0]
print(f"Expects LangChain document, got {res_langchain}")
print(f"Expects LangGraph document, got {res_langgraph}")
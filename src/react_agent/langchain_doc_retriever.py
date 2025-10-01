from langchain_chroma import Chroma
from chromadb.utils import embedding_functions
from langchain_core.documents import Document
import os
from dotenv import load_dotenv

# Charger le fichier .env
load_dotenv()

# Récupérer les variables
openai_key = os.getenv("OPENAI_API_KEY")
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


documents=[
    Document("LangChain invokes LLMs"),
    Document("LangGraph runs agents")
]
vector_store.add_documents(documents)
retriever=vector_store.as_retriever(search_kwargs={
    "k":1
})
res_langchain=retriever.invoke("What is LangChain?")[0]
res_langgraph=retriever.invoke("What is LangGraph?")[0]
print(f"Expects LangChain document, got {res_langchain}")
print(f"Expects LangGraph document, got {res_langgraph}")
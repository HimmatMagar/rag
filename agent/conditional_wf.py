from dotenv import load_dotenv
from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()

embeddings = HuggingFaceEmbeddings(model_name = "sentence-transformers/all-MiniLM-L6-v2" )

def build_retriver(pdf_path : str):
    loader = PyPDFLoader(pdf_path)
    document = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size = 800, 
                                              chunk_overlap = 100)
    
    chunks = splitter.split_documents(document)

    vectorstore = Chroma.from_documents(chunks,embeddings)

    return vectorstore.as_retriever(search_kwargs = {"k":4})

acedemic_retriever = build_retriver("academics_handbook.pdf")
fee_retriever = build_retriver("fee_structure.pdf")

llm = ChatGoogleGenerativeAI(model = "gemini-3.5-flash-lite")

class State(TypedDict):
    program: str
    message: Annotated[list, add_messages]
    query_type: str
    retrieved_context: str
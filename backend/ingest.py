import os
import fitz

from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma


load_dotenv()

DOCUMENTS_PATH = "./documents"
CHROMA_PATH = "./chroma_db"

documents = []


# LOAD PDFS
for file in os.listdir(DOCUMENTS_PATH):

    if file.endswith(".pdf"):

        pdf_path = os.path.join(DOCUMENTS_PATH, file)

        pdf = fitz.open(pdf_path)

        for page_num in range(len(pdf)):

            page = pdf[page_num]

            text = page.get_text()

            document = Document(
                page_content=text,
                metadata={
                    "source": file,
                    "page": page_num + 1
                }
            )

            documents.append(document)

print(f"Loaded {len(documents)} pages")


# CHUNKING
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)

print(f"Created {len(chunks)} chunks")


# EMBEDDINGS
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# VECTOR DATABASE
vectordb = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=CHROMA_PATH
)

vectordb.persist()

print("Chroma DB created successfully!")
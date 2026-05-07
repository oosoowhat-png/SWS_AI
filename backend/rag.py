import os

os.environ["HF_HUB_DISABLE_SSL_VERIFICATION"] = "1"

from dotenv import load_dotenv
from groq import Groq

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


# LOAD ENV VARIABLES
load_dotenv(dotenv_path=".env")

CHROMA_PATH = "./chroma_db"


# EMBEDDING MODEL
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# LOAD VECTOR DATABASE
vectordb = Chroma(
    persist_directory=CHROMA_PATH,
    embedding_function=embeddings
)


# RETRIEVER
retriever = vectordb.as_retriever(
    search_kwargs={"k": 4}
)


# GROQ CLIENT
client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)


def ask_question(question):

    # RETRIEVE RELEVANT DOCUMENTS
    docs = retriever.invoke(question)

    context = ""

    sources = []

    for doc in docs:

        context += doc.page_content + "\n\n"

        source = f"{doc.metadata['source']} (Page {doc.metadata['page']})"

        if source not in sources:
            sources.append(source)

    # PROMPT
    prompt = f"""
You are an internal company policy assistant.

Answer ONLY using the provided context.

If the answer is not present in the context, say:
"I don't have that information in the company documents."

Keep answers concise and factual.

Context:
{context}

Question:
{question}
"""

    # GROQ RESPONSE
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0
    )

    answer = response.choices[0].message.content

    return {
        "answer": answer,
        "sources": sources
    }


# TEST
result = ask_question(
    "What is the leave policy?"
)

print(result)
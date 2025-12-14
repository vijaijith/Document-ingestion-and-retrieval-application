from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from typing import List

from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import weaviate
import ollama
import os

app = FastAPI()

model = SentenceTransformer("all-MiniLM-L6-v2")
client = weaviate.Client(os.getenv("WEAVIATE_HOST", "http://localhost:8080"))

ollama_client = ollama.Client(host=os.getenv("OLLAMA_HOST", "http://localhost:11434"))

# ---------------- PDF READER -------------------

def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        reader = PdfReader(pdf.file)   # FIXED
        for page in reader.pages:
            extracted = page.extract_text() or ""
            text += extracted
    return text


# ---------------- CHUNKING ---------------------

def get_text_chunks(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=200
    )
    return splitter.split_text(text)


# ---------------- WEAVIATE INSERTION -----------

def store_chunks_vector_db(chunks):

    schema = {
        "classes": [
            {
                "class": "Chunk",
                "vectorizer": "none",
                "properties": [{"name": "text", "dataType": ["text"]}]
            }
        ]
    }

    existing = client.schema.get()
    existing_classes = [c["class"] for c in existing.get("classes", [])]

    if "Chunk" not in existing_classes:
        client.schema.delete_all()
        client.schema.create(schema)

    chunks = [c for c in chunks if isinstance(c, str) and c.strip() != ""]
    vectors = model.encode(chunks).tolist()

    with client.batch(batch_size=50) as batch:
        for text, vec in zip(chunks, vectors):
            batch.add_data_object(
                data_object={"text": text},
                class_name="Chunk",
                vector=vec
            )


# ---------------- LLaMA RESPONSE -------------------

def llama_stream(context, question):

    prompt = f"""
Answer the question using ONLY the context below.
If answer is not found, respond exactly: "answer is not available in the context".

Context:
{context}

Question:
{question}

Answer:
"""
    client = ollama.Client(host=os.getenv("OLLAMA_HOST", "http://localhost:11434"))
    reply = ""
    for chunk in ollama.chat(
        model="llama3.1:8b",
        messages=[{"role": "user", "content": prompt}],
        stream=True
    ):
        reply += chunk["message"]["content"]

    return reply


# ---------------------------------------------------
# FASTAPI ENDPOINTS
# ---------------------------------------------------

class ProcessResponse(BaseModel):
    status: str
    message: str

@app.get("/")
def index():
    return {"message": "PDF Processing and Q&A API is running."}

@app.post("/process_pdfs", response_model=ProcessResponse)
async def process_pdfs(pdf_files: List[UploadFile] = File(...)):
    text = get_pdf_text(pdf_files)   # FIXED
    chunks = get_text_chunks(text)
    store_chunks_vector_db(chunks)

    return ProcessResponse(
        status="success",
        message="PDF processed and stored in Weaviate"
    )


class QuestionRequest(BaseModel):
    question: str


class AnswerResponse(BaseModel):
    answer: str


@app.post("/ask_question", response_model=AnswerResponse)
def ask_question(req: QuestionRequest):

    q_vec = model.encode(req.question).tolist()

    result = client.query.get("Chunk", ["text"]) \
                .with_near_vector({"vector": q_vec}) \
                .with_limit(5).do()

    chunks = result["data"]["Get"]["Chunk"]

    if not chunks:
        raise HTTPException(404, "No relevant context found")

    context = "\n".join([c["text"] for c in chunks])

    llama_reply = llama_stream(context, req.question)

    return AnswerResponse(answer=llama_reply)

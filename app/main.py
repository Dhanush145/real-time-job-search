from fastapi import FastAPI

app = FastAPI(
    title="Real-Time Semantic Job Search Engine",
    description="Hybrid job search using BM25, FAISS and Cross-Encoder",
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "message": "Real-Time Semantic Job Search Engine",
        "status": "running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }
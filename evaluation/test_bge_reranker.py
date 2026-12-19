
import time
import torch
from sentence_transformers import CrossEncoder

MODEL_NAME = "BAAI/bge-reranker-v2-m3"

def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    print("GPU:", torch.cuda.get_device_name(0))
    print("Loading BGE Reranker v2 M3...")

    model = CrossEncoder(
        MODEL_NAME,
        max_length=1024,
        device="cuda",
        model_kwargs={"torch_dtype": torch.float16}
    )

    print("Device:", model.model.device)
    print("Configured max length:", model.max_length)

    query = "Python backend developer with FastAPI PostgreSQL Docker"

    documents = [
        "Python backend engineer using FastAPI, PostgreSQL and Docker.",
        "Frontend developer specializing in React and CSS.",
        "Backend engineer working with Python, Django, REST APIs and PostgreSQL."
    ]

    pairs = [(query, document) for document in documents]

    start = time.perf_counter()

    scores = model.predict(
        pairs,
        batch_size=2,
        show_progress_bar=False
    )

    elapsed = time.perf_counter() - start

    print("\nRanking results:")

    for index in sorted(
        range(len(scores)),
        key=lambda i: float(scores[i]),
        reverse=True
    ):
        print(f"{float(scores[index]):.4f} | {documents[index]}")

    print(f"\nInference time: {elapsed:.3f} seconds")
    print(
        "GPU memory allocated:",
        round(torch.cuda.memory_allocated() / 1024**2, 2),
        "MB"
    )

if __name__ == "__main__":
    main()

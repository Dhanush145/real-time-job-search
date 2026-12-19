
import gc
import json
import time
from pathlib import Path

import torch
from sentence_transformers import CrossEncoder

ROOT = Path(__file__).resolve().parents[1]
JOBS_FILE = ROOT / "data" / "processed" / "all_jobs.json"

MODEL_NAME = "BAAI/bge-reranker-v2-m3"

QUERY = (
    "Python backend developer with FastAPI "
    "PostgreSQL Docker and REST API experience"
)

CONTEXT_LENGTHS = [1024, 2048, 4096]


def prepare_job_text(job):
    return f"""
Job Title: {job.get('title', '')}
Skills: {', '.join(job.get('skills') or [])}
Description: {job.get('description', '')}
Company: {job.get('company', '')}
Location: {job.get('location', '')}
Experience: {job.get('experience_years', '')}
Employment Type: {job.get('employment_type', '')}
""".strip()


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    with open(JOBS_FILE, "r", encoding="utf-8") as f:
        jobs = json.load(f)

    # Use a real, unusually long job description.
    job = max(
        jobs,
        key=lambda x: len(x.get("description") or "")
    )

    job_text = prepare_job_text(job)
    pair = (QUERY, job_text)

    print("GPU:", torch.cuda.get_device_name(0))
    print("Test job:", job["job_id"])
    print("Job title:", job["title"])
    print("Description characters:", len(job_text))

    results = []

    for seq_len in CONTEXT_LENGTHS:
        print(f"\nTesting context: {seq_len}")

        model = None

        try:
            torch.cuda.empty_cache()
            gc.collect()

            model = CrossEncoder(
                MODEL_NAME,
                max_length=seq_len,
                device="cuda",
                model_kwargs={"torch_dtype": torch.float16}
            )

            # Measure actual tokenized pair length.
            encoded = model.tokenizer(
                QUERY,
                job_text,
                truncation=False
            )

            actual_tokens = len(encoded["input_ids"])

            torch.cuda.reset_peak_memory_stats()

            start = time.perf_counter()

            score = model.predict(
                [pair],
                batch_size=1,
                show_progress_bar=False
            )

            torch.cuda.synchronize()

            elapsed = time.perf_counter() - start

            peak_memory = (
                torch.cuda.max_memory_allocated() / 1024**3
            )

            result = {
                "context": seq_len,
                "tokens_before_truncation": actual_tokens,
                "score": float(score[0]),
                "latency_seconds": round(elapsed, 3),
                "peak_gpu_memory_gb": round(peak_memory, 3),
                "status": "SUCCESS"
            }

            results.append(result)
            print(result)

        except torch.cuda.OutOfMemoryError:
            print(f"OUT OF MEMORY at {seq_len} tokens")

            results.append({
                "context": seq_len,
                "status": "OUT OF MEMORY"
            })

        finally:
            if model is not None:
                del model

            gc.collect()
            torch.cuda.empty_cache()

    output = ROOT / "evaluation" / "bge_context_benchmark.json"

    with open(output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    print("\nBenchmark saved:", output)


if __name__ == "__main__":
    main()

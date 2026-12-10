
import json
import time
import urllib.request
import statistics

from concurrent.futures import ThreadPoolExecutor, as_completed
from math import ceil


# ==========================================
# CONFIGURATION
# ==========================================

URL = "http://127.0.0.1:8000/api/v1/search"

PAYLOAD = {
    "query": "Python machine learning NLP engineer",
    "top_k": 5,
    "candidate_k": 8,
    "location": "Bengaluru"
}

TOTAL_REQUESTS = 100
CONCURRENT_USERS = 5
WARMUP_REQUESTS = 5
REQUEST_TIMEOUT = 30


# ==========================================
# SEND HTTP REQUEST
# ==========================================

def send_request():

    body = json.dumps(PAYLOAD).encode("utf-8")

    request = urllib.request.Request(
        URL,
        data=body,
        headers={
            "Content-Type": "application/json"
        },
        method="POST"
    )

    start = time.perf_counter()

    try:

        with urllib.request.urlopen(
            request,
            timeout=REQUEST_TIMEOUT
        ) as response:

            response.read()

            elapsed = (
                time.perf_counter() - start
            ) * 1000

            return {
                "success": response.status == 200,
                "latency_ms": elapsed
            }

    except Exception as exc:

        return {
            "success": False,
            "error": str(exc)
        }


# ==========================================
# WARM-UP
# ==========================================

def warm_up():

    print("\nWarming up API...")

    for i in range(WARMUP_REQUESTS):

        result = send_request()

        if not result["success"]:
            raise RuntimeError(
                f"Warm-up request {i + 1} failed: "
                f"{result.get('error')}"
            )

        print(f"Warm-up {i + 1}/{WARMUP_REQUESTS} completed")

    print("Warm-up completed successfully.\n")


# ==========================================
# RUN CONCURRENT BENCHMARK
# ==========================================

def run_benchmark():

    print("Starting concurrent benchmark...")

    print(f"Total requests: {TOTAL_REQUESTS}")
    print(f"Concurrent users: {CONCURRENT_USERS}")

    benchmark_start = time.perf_counter()

    results = []

    with ThreadPoolExecutor(
        max_workers=CONCURRENT_USERS
    ) as executor:

        futures = [
            executor.submit(send_request)
            for _ in range(TOTAL_REQUESTS)
        ]

        for future in as_completed(futures):

            results.append(future.result())

    total_time = (
        time.perf_counter() - benchmark_start
    )

    successful = [
        result["latency_ms"]
        for result in results
        if result["success"]
    ]

    failed = [
        result
        for result in results
        if not result["success"]
    ]

    # ======================================
    # RESULTS
    # ======================================

    print("\n========== BENCHMARK RESULTS ==========")

    print(f"Total requests       : {TOTAL_REQUESTS}")
    print(f"Concurrent users     : {CONCURRENT_USERS}")
    print(f"Warm-up requests     : {WARMUP_REQUESTS}")

    print(f"Successful requests  : {len(successful)}")
    print(f"Failed requests      : {len(failed)}")

    print(f"Total duration       : {total_time:.2f} seconds")

    if successful:

        sorted_times = sorted(successful)

        p95_index = ceil(
            0.95 * len(sorted_times)
        ) - 1

        average_latency = statistics.mean(successful)

        median_latency = statistics.median(successful)

        p95_latency = sorted_times[p95_index]

        min_latency = min(successful)

        max_latency = max(successful)

        throughput = len(successful) / total_time

        print("\n---------- LATENCY ----------")

        print(
            f"Average latency      : {average_latency:.2f} ms"
        )

        print(
            f"Median latency       : {median_latency:.2f} ms"
        )

        print(
            f"P95 latency          : {p95_latency:.2f} ms"
        )

        print(
            f"Minimum latency      : {min_latency:.2f} ms"
        )

        print(
            f"Maximum latency      : {max_latency:.2f} ms"
        )

        print("\n---------- THROUGHPUT ----------")

        print(
            f"Throughput           : {throughput:.2f} requests/sec"
        )

        print("\n---------- RELIABILITY ----------")

        success_rate = (
            len(successful) / TOTAL_REQUESTS
        ) * 100

        print(
            f"Success rate         : {success_rate:.2f}%"
        )

    if failed:

        print("\n---------- ERRORS ----------")

        for result in failed:

            print(
                "Request error:",
                result.get("error", "Unknown error")
            )

    print("\n========================================")


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    warm_up()

    run_benchmark()

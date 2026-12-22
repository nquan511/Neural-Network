import heapq
import numpy as np
import pandas as pd
import plotly.express as px

# GPU & serving economics config
GPU_MEMORY_GB = 80.0
GPU_HOURLY_RATE_USD = 2.50
MODEL_PARAMS = 8e9
BYTES_PER_PARAM = 2
RESERVED_MEMORY_GB = 4.0

# Transformer config
N_LAYERS = 32
N_HEADS = 32
HEAD_DIM = 128
BYTES_PER_KV = 2

# MLA config
MLA_LATENT_DIM = 512
MLA_ROPE_DIM = 64

# Simplified performance assumptions
PREFILL_SPEED = 50_000.0  # tokens/sec
DECODE_SPEED = 100.0      # tokens/sec (per-request decode rate)
MAX_CONCURRENCY = 16


def generate_requests(
    arrival_rate: float = 0.5,
    simulation_time: float = 300.0,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    arrival_times = []
    current_time = 0.0

    while True:
        inter_arrival_time = rng.exponential(1.0 / arrival_rate)
        current_time += inter_arrival_time
        if current_time > simulation_time:
            break
        arrival_times.append(current_time)

    n_requests = len(arrival_times)
    input_tokens = rng.integers(low=10_000, high=150_001, size=n_requests)
    output_tokens = rng.integers(low=100, high=2_001, size=n_requests)

    return pd.DataFrame({
        "request_id": np.arange(n_requests),
        "arrival_time": arrival_times,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    })


def model_memory_gb() -> float:
    return MODEL_PARAMS * BYTES_PER_PARAM / 1e9


def available_kv_memory_gb() -> float:
    return GPU_MEMORY_GB - model_memory_gb() - RESERVED_MEMORY_GB


def kv_memory_gb(n_tokens: int, attention_type: str = "standard") -> float:
    if attention_type == "standard":
        kv_dim = 2 * N_HEADS * HEAD_DIM
    elif attention_type == "mla":
        kv_dim = MLA_LATENT_DIM + MLA_ROPE_DIM
    else:
        raise ValueError(f"Unknown attention type: {attention_type}")

    memory_bytes = N_LAYERS * n_tokens * kv_dim * BYTES_PER_KV
    return memory_bytes / 1e9


def simulate_server(
    requests: pd.DataFrame,
    attention_type: str = "standard",
    max_concurrency: int = MAX_CONCURRENCY,
) -> pd.DataFrame:
    results = []
    max_kv_memory = available_kv_memory_gb()

    # Min-heap of (finish_time, request_id, kv_mem) for active requests
    active_heap: list[tuple[float, int, float]] = []
    active_kv_gb = 0.0
    gpu_available_time = 0.0

    sorted_requests = requests.sort_values("arrival_time")
    for _, req in sorted_requests.iterrows():
        req_id = int(req["request_id"])
        arrival = float(req["arrival_time"])
        in_tokens = int(req["input_tokens"])
        out_tokens = int(req["output_tokens"])

        total_tokens = in_tokens + out_tokens
        kv_mem = kv_memory_gb(total_tokens, attention_type=attention_type)

        # Cannot fit even in isolation
        if kv_mem > max_kv_memory:
            results.append({
                "request_id": req_id,
                "status": "OOM",
                "arrival_time": arrival,
                "queue_wait": np.nan,
                "prefill_time": np.nan,
                "decode_time": np.nan,
                "finish_time": np.nan,
                "total_latency": np.nan,
                "input_tokens": in_tokens,
                "output_tokens": out_tokens,
            })
            continue

        # Free completed requests up to arrival time
        while active_heap and active_heap[0][0] <= arrival:
            _, _, freed_kv = heapq.heappop(active_heap)
            active_kv_gb -= freed_kv

        start_time = arrival
        # Wait until enough KV VRAM and a concurrency slot are available
        while active_heap and (
            active_kv_gb + kv_mem > max_kv_memory
            or len(active_heap) >= max_concurrency
        ):
            finish_prev, _, freed_kv = heapq.heappop(active_heap)
            active_kv_gb -= freed_kv
            start_time = max(start_time, finish_prev)

        # Prefill uses the compute engine; decode overlaps across active batch
        prefill_start = max(start_time, gpu_available_time)
        prefill_time = in_tokens / PREFILL_SPEED
        decode_time = out_tokens / DECODE_SPEED
        finish_time = prefill_start + prefill_time + decode_time

        gpu_available_time = prefill_start + prefill_time
        queue_wait = prefill_start - arrival

        heapq.heappush(active_heap, (finish_time, req_id, kv_mem))
        active_kv_gb += kv_mem

        results.append({
            "request_id": req_id,
            "status": "completed",
            "arrival_time": arrival,
            "queue_wait": queue_wait,
            "prefill_time": prefill_time,
            "decode_time": decode_time,
            "finish_time": finish_time,
            "total_latency": finish_time - arrival,
            "input_tokens": in_tokens,
            "output_tokens": out_tokens,
        })

    return pd.DataFrame(results)


def summarize_results(results: pd.DataFrame, attention_type: str) -> dict:
    completed = results[results["status"] == "completed"]
    oom_rate = float((results["status"] == "OOM").mean())

    total_tokens = (
        completed["input_tokens"].sum() + completed["output_tokens"].sum()
        if not completed.empty
        else 0
    )
    span_hours = (
        (results["arrival_time"].max() - results["arrival_time"].min()) / 3600.0
        if len(results) > 1
        else 0.0
    )
    cost_per_1m_tokens = (
        (span_hours * GPU_HOURLY_RATE_USD) / (total_tokens / 1e6)
        if total_tokens > 0
        else np.nan
    )

    return {
        "attention": attention_type,
        "total_reqs": len(results),
        "completed": len(completed),
        "oom_rate": f"{oom_rate:.2%}",
        "avg_queue_wait_s": round(float(completed["queue_wait"].mean()), 2),
        "avg_latency_s": round(float(completed["total_latency"].mean()), 2),
        "cost_per_1m_tok_usd": round(float(cost_per_1m_tokens), 4),
    }


if __name__ == "__main__":
    requests = generate_requests()
    requests["kv_memory_gb_standard"] = requests["input_tokens"].apply(
        kv_memory_gb, attention_type="standard"
    )
    requests["kv_memory_gb_mla"] = requests["input_tokens"].apply(
        kv_memory_gb, attention_type="mla"
    )

    summary_rows = []
    for attn in ["standard", "mla"]:
        res = simulate_server(requests, attention_type=attn)
        summary_rows.append(summarize_results(res, attn))

    print(pd.DataFrame(summary_rows).to_string(index=False))

    # Optional: uncomment to inspect KV footprints
    # fig = px.scatter(
    #     requests,
    #     x="arrival_time",
    #     y="kv_memory_gb_mla",
    #     size="output_tokens",
    #     hover_data=["request_id"],
    #     title="KV Memory Usage Over Time (MLA)",
    # )
    # fig.show()
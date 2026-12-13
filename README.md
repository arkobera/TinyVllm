# TinyVllm

TinyVllm is a single-file, from-scratch LLM inference engine in
[`serve.py`](serve.py). It implements:

- a paged KV cache with chained-hash prefix caching, LRU eviction, and
  reference-counted block sharing;
- continuous batching with chunked prefill and preemption;
- FlashAttention (optional) or a pure-PyTorch reference attention path;
- CUDA graph capture for decode;
- a Hugging Face safetensors loader and greedy / temperature / top-k / top-p
  sampling.

It targets dense Llama-style models, and was developed against **Qwen2/2.5 and
Qwen3** (GQA, RMSNorm, SwiGLU, RoPE, Qwen3 Q/K normalization, tied or untied
embeddings).

> The HTTP serving layer is not part of this build. `python serve.py serve`
> exits with a message. The optional Triton kernels, MoE layers, and tensor
> parallelism referenced by some comments are not bundled either; the engine
> falls back to FlashAttention or plain PyTorch on a single GPU.

## Requirements

- An NVIDIA CUDA GPU for model execution (`kv-demo` runs on CPU)
- Python 3.10+
- PyTorch (CUDA build), `transformers`, `safetensors`, `huggingface_hub`,
  `numpy`
- Optional: `flash-attn` for the `flash_attn` attention backend (use a
  prebuilt wheel matching your torch/CUDA versions)
- Benchmarking: `datasets`, `pandas`
- Optional: `modal` for [`bench_modal.py`](bench_modal.py)

Example environment setup:

```bash
conda activate genai
pip install torch transformers safetensors huggingface_hub numpy datasets pandas
# optional, for the fast attention backend and the Modal harness:
pip install flash-attn modal
```

## Quick start

```bash
# Synthetic KV-cache walkthrough (CPU)
python serve.py kv-demo

# Paged-attention comparison, torch vs FlashAttention (CUDA + flash-attn)
python serve.py attn-demo

# One greedy generation
python serve.py generate --model Qwen/Qwen3-0.6B \
    --prompt "The capital of France is" --max-tokens 32

# Full benchmark (HF static batching vs this engine, with/without prefix cache)
python serve.py bench --model Qwen/Qwen3-0.6B
```

Common CLI options: `--model`, `--prompt`, `--max-tokens`, `--temperature`,
`--attention-backend {flash_attn,torch}`, `--max-model-len`, `--max-num-seqs`,
`--max-num-batched-tokens`, `--gpu-memory-utilization`, `--no-cuda-graphs`,
`--no-prefix-caching`, and the `--bench-*` options.

## Benchmarks

**Hardware: Modal NVIDIA A10, 24 GB VRAM.** All numbers below were produced on
that single GPU with `bf16` weights and activations.

Configuration:

| Setting | Value |
|---|---|
| Models | `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-4B`, `Qwen/Qwen3-8B` |
| Prompts | 100 (Alpaca + Dolly), equally split over length bins `1,64,512,2048` |
| Shared prefix | ~1,024-token system prompt on every request |
| Generation | greedy, max 512 new tokens, stop at EOS |
| Engine limits | `max_model_len=8192`, `max_num_seqs=128`, `max_num_batched_tokens=2048`, `gpu_memory_utilization=0.85` |
| CUDA graphs | enabled (decode) |
| Attention | FlashAttention 2.7.4, torch 2.5.1+cu124 |
| HF baseline batch | 16 (0.6B/1.7B/4B), 4 (8B; larger batches OOM on the 24 GB A10) |

Results:

| Model | Engine | Wall (s) | Req/s | Out tok/s | All tok/s | p50 (s) | p90 (s) | Cached % | Speedup vs HF |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | HF static | 93.83 | 1.07 | 57.21 | 1,495.58 | 62.10 | 89.40 | 0.00 | 1.00x |
| Qwen3-0.6B | tinyserve (no prefix cache) | 10.17 | 9.83 | 519.95 | 13,790.58 | 7.56 | 8.77 | 0.00 | 9.23x |
| Qwen3-0.6B | tinyserve (prefix cache) | 4.94 | 20.25 | 1,044.98 | 28,377.38 | 2.63 | 3.45 | 75.11 | 19.00x |
| Qwen3-1.7B | HF static | 188.19 | 0.53 | 47.18 | 764.34 | 132.49 | 182.59 | 0.00 | 1.00x |
| Qwen3-1.7B | tinyserve (no prefix cache) | 20.50 | 4.88 | 427.38 | 7,011.21 | 13.52 | 16.01 | 0.00 | 9.18x |
| Qwen3-1.7B | tinyserve (prefix cache) | 11.43 | 8.75 | 766.09 | 12,570.46 | 4.87 | 7.03 | 75.11 | 16.46x |
| Qwen3-4B | HF static | 323.28 | 0.31 | 29.45 | 446.94 | 207.91 | 308.67 | 0.00 | 1.00x |
| Qwen3-4B | tinyserve (no prefix cache) | 43.92 | 2.28 | 200.08 | 3,272.93 | 30.38 | 35.88 | 0.00 | 7.36x |
| Qwen3-4B | tinyserve (prefix cache) | 23.09 | 4.33 | 407.38 | 6,253.41 | 10.06 | 14.57 | 75.11 | 14.00x |
| Qwen3-8B | HF static | 307.75 | 0.32 | 26.48 | 465.04 | 167.09 | 276.04 | 0.00 | 1.00x |
| Qwen3-8B | tinyserve (no prefix cache) | 78.41 | 1.28 | 103.27 | 1,824.56 | 38.93 | 64.98 | 0.00 | 3.92x |
| Qwen3-8B | tinyserve (prefix cache) | 35.31 | 2.83 | 228.98 | 4,050.86 | 15.54 | 21.93 | 75.11 | 8.71x |

Notes:

- `Cached %` is the fraction of prompt tokens served from the prefix cache.
  Every request shares the same ~1,024-token system prompt, so the prefix-cache
  runs reuse about 75% of all prompt tokens and roughly double throughput over
  the no-prefix-cache runs.
- The 8B model is memory-bound on the 24 GB A10: only ~94 KV pages (about
  24K tokens) fit next to the 15.3 GiB of weights, so concurrency is low and the
  speedup is smaller.
- The HF baseline uses static batches, so a batch only finishes when its
  slowest row does; `p50`/`p90` for HF are batch completion times.
- Throughput depends on the GPU, model, prompt mix, and `max_tokens`; treat
  these as relative comparisons on the same A10.

Reproduce with Modal:

```bash
conda activate genai
modal run bench_modal.py                       # all four models
modal run bench_modal.py --models Qwen/Qwen3-0.6B
modal run bench_modal.py --smoke --models Qwen/Qwen3-0.6B
```

`bench_modal.py` writes `bench_results.json` after every model. The raw runs
behind the table above are in [`bench_results.json`](bench_results.json).

## Implementation overview

- `Config` holds model, attention, KV-cache, batching, and memory settings and
  applies backend fallbacks.
- `SamplingParams` / `Request` hold generation settings and per-request state.
- `KVcacheManager` owns the block pool, reference counts, chained prefix hashes,
  LRU order, and hash-to-block index.
- `Scheduler` turns waiting/running requests into one step's batch, with
  chunked prefill, a token budget, and preemption under KV pressure.
- `AttnMetadata`, `torch_ref_attention`, and `flash_attention` describe and
  execute packed paged attention.
- `RMSNorm`, `Attention`, `MLP`, `DecoderLayer`, and `Model` implement the
  transformer and RoPE.
- `load_model` downloads or opens a checkpoint and copies safetensors weights.
- `ModelRunner` packs a batch into persistent GPU buffers, manages the KV cache
  size, captures decode CUDA graphs, and runs the model.
- `sample` implements greedy plus temperature/top-k/top-p Gumbel-max sampling.
- `Engine`, `Detokenizer`, and `Output` drive requests step by step and stream
  text.
- `benchmark` / `hf_static_generate` / `tinyserve_generate` implement the
  comparison above.

See [the implementation notes](docs/implementation.md) for component-level
details and [the UML document](docs/serve-uml.md) for the relationships between
classes and functions.

## Known limitations

- Single GPU only (`tensor_parallel_size=1`); the tensor-parallel code paths are
  not part of this build.
- No MoE layers.
- No Triton kernels or P2P all-reduce: `tinykernels.py` / `tinycomm.py` are not
  included, so the engine uses FlashAttention or the PyTorch reference path.
- Only plain RoPE (`rope_type=default`).
- Qwen3 is the validated model family. Qwen2/2.5 share the same dense code path
  but were not part of the published benchmark.
- The pure-PyTorch attention reference is correct but slow; use `flash-attn`
  for real workloads.
- Prefix hashes use Python's process-local `hash()`, so the cache is per
  process.
- The HTTP server is not implemented; `serve` is a placeholder command.

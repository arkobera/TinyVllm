# Current implementation documentation

This document describes the implementation currently present in the root
[`serve.py`](../serve.py). It covers the single-GPU dense-model path that is
actually shipped in this repository: paged KV cache, prefix caching,
continuous batching with chunked prefill, FlashAttention or PyTorch reference
attention, decode CUDA graphs, Qwen/Llama-style transformer layers, and the
benchmark harness.

The HTTP server, Triton kernels, MoE layers, and tensor parallelism are not
part of this build. The `serve` command is a placeholder.

## Components

### Configuration

`Config` holds model and runtime settings: model identifier, dtype, maximum
sequence length, attention backend, optional Triton-kernel use, KV block size,
batching limits, GPU memory fraction, prefix caching, CUDA graphs, seed, and
tensor-parallel/expert-parallel fields.

During initialization it:

- normalizes backend names (`flash-attn` becomes `flash_attn`);
- falls back from FlashAttention to the torch backend when FlashAttention is
  not installed;
- warns and falls back when the optional Triton kernels are unavailable;
- chooses a block size of 256 for FlashAttention or 16 for the other backends;
- disables CUDA graphs for the torch reference backend and on machines without
  CUDA;
- checks tensor-parallel size against visible GPUs only when TP > 1.

The optional kernels live in `tinykernels.py` / `tinycomm.py`, which are not in
this repository. `TRITON_KERNELS_AVAILABLE` is therefore `False`, `tk`/`tc` are
`None`, and the engine uses FlashAttention or PyTorch ops.

### Sampling parameters and requests

`SamplingParams` holds temperature, top-p, top-k, maximum output tokens, EOS
behavior, plus two debugging fields used by the engine loop:
`forced_token_ids` (teacher forcing) and `return_logprobs`.

`Request` stores a request ID, prompt and accumulated token IDs, sampling
parameters, computed-token counters, KV block IDs and hashes, cache-hit
information, logprobs, finish state, and preemption/chunked-prefill flags.
`num_tokens` returns prompt-plus-generated length and `output_ids` returns the
generated suffix.

### Paged KV cache and prefix reuse

`KVcacheManager` maintains:

- an ordered free-block pool (block 0 is reserved);
- per-block reference counts and block hashes, sized by `num_blocks`;
- a hash-to-block index.

Complete token blocks are hashed together with the previous block hash, so a
hash identifies a block *and* its prefix context. `find_cached_prefix` returns
the longest leading run of matching full blocks, leaving at least one token to
compute. `allocate(req, num_new_tokens, cached=())` retains cached blocks,
takes new blocks from the free pool, and publishes full blocks.
`free_request` decrements references and returns unreferenced blocks to the
pool.

The `kv_cache_demo()` walkthrough exercises chunked prefill, decoding, shared
prefixes, freeing, eviction, and out-of-memory behavior. It runs on CPU.

### Scheduler

`Scheduler` keeps waiting requests in a deque and active requests in a list.

- `schedule` first advances running requests within `max_num_batched_tokens`.
- If allocation fails, it preempts the last running request, frees its pages,
  resets its computed-token counter and requeues it. Its prefix hashes remain,
  so re-admission can reuse cached pages.
- Waiting requests are then admitted up to `max_num_seqs`, using prefix lookup
  and a token budget.
- The returned `ScheduledRequest` objects record the pre-step computed count
  and the number of new tokens; the scheduler then advances
  `num_computed_tokens`.

`finish(req, reason)` marks the request finished, removes it from either queue,
and releases its blocks.

### Attention metadata and backends

`AttnMetadata` carries packed query boundaries (`query_start_loc`), cumulative
key lengths (`cu_seqlens_k`), the page table, sequence count, maximum query and
sequence lengths, and CPU-side copies used by the reference path.

`torch_ref_attention` loops over sequences, gathers pages from the block table,
expands KV heads for grouped-query attention, builds a causal mask, and calls
`torch.nn.functional.scaled_dot_product_attention`.

`flash_attention` calls `flash_attn_varlen_func` with `cu_seqlens_q`,
`cu_seqlens_k`, `max_seqlen_q`, `max_seqlen_k`, and `block_table`.

`ATTENTION_BACKENDS` maps `flash_attn` and `torch` (and `triton` only when the
optional kernels module provides it). The module globals `ATTN_META` and
`ATTN_FN` hold the active metadata and selected function; `ModelRunner` sets
them per step.

`attention_demo()` builds a synthetic batch, compares both backends, and
requires CUDA plus FlashAttention.

### Transformer model and sampling

- `RMSNorm` normalizes in float32 and casts back.
- `rotary` applies half-rotation RoPE to one tensor at a time.
- `Attention` implements GQA projections, Qwen3 Q/K normalization, RoPE,
  KV-cache writes via `index_copy_`, and backend dispatch. `head_dim` is taken
  from the model config when present (important for Qwen3-4B, where
  `hidden_size / heads` is not the head dimension).
- `MLP` is the gated-SiLU feed-forward block.
- `DecoderLayer` combines pre-norm attention and MLP residuals.
- `Model` adds embeddings, layers, final norm, tied or untied output weights,
  and a RoPE table.
- `load_model` downloads or opens a checkpoint directory, constructs the model
  on CUDA, and copies matching safetensors tensors.
- `sample` implements greedy decoding plus temperature, top-k, top-p, and
  Gumbel-max sampling.

### Runtime: ModelRunner, Engine, Detokenizer

`PackedBatch` documents the host-side shape of one step (token IDs, positions,
KV slots, query starts, sequence lengths, page table, sample rows).

`ModelRunner`:

- loads the model and records memory used by other processes;
- sizes the KV cache from the measured activation high-water mark and
  `gpu_memory_utilization`, allocating one `[2, blocks, block_size, kv_heads,
  head_dim]` tensor per layer;
- creates persistent GPU buffers for inputs, slot mapping, query starts, key
  lengths, and the page table;
- captures decode-only CUDA graphs for batch buckets (1, 2, 4, then every 8);
- `_prepare` packs a scheduler batch into those buffers and builds
  `AttnMetadata`;
- `run` replays a graph for pure decode, or runs eagerly for prefill/mixed
  batches, then samples from the last query row of each request.

`Engine` wires tokenizer, stop IDs, `ModelRunner`, `KVcacheManager`, and
`Scheduler` together. `add_request` tokenizes and queues; `step` runs one
scheduled batch, appends sampled tokens, applies stop/length conditions, and
detokenizes; `generate` is the offline loop; `abort` stops a request and frees
its pages.

`Detokenizer` incrementally converts generated IDs to text, holding back a
trailing replacement character until the multi-byte character is complete.

### Benchmarking

`build_shared_prefix` builds a long common system prompt from Alpaca examples.
`load_benchmark_prompts` samples real Alpaca/Dolly instructions equally across
length bins, optionally wraps them in the model chat template, and prepends the
shared prompt.

- `hf_static_generate`: fixed batches, left padding, Hugging Face
  `model.generate`; a batch waits for its slowest row.
- `tinyserve_generate`: all requests handed to the engine at once, recording
  per-request completion time and prefix-cache hits.
- `benchmark`: runs the HF baseline and then the engine twice (prefix caching
  off/on), prints a DataFrame with wall time, request/token throughput,
  p50/p90 completion time, and cached-token percentage, and returns it.

## Command-line interface

`main()` declares:

- `serve`: placeholder; prints that no HTTP server is included;
- `generate`: one generation request;
- `kv-demo`: synthetic KV-cache walkthrough (CPU);
- `attn-demo`: paged-attention comparison (CUDA + FlashAttention);
- `bench`: the benchmark above.

Options include `--model`, `--prompt`, `--max-tokens`, `--temperature`,
`--attention-backend`, `--max-model-len`, `--max-num-seqs`,
`--max-num-batched-tokens`, `--gpu-memory-utilization`, `--no-cuda-graphs`,
`--no-prefix-caching`, `--seed`, and the benchmark options.

## Validation and remaining limitations

Validated so far:

- `serve.py` parses, imports cleanly, and is pyflakes-clean;
- `kv-demo` completes on CPU;
- on a Modal A10, the torch and FlashAttention backends both load Qwen3
  checkpoints and generate text, with and without CUDA graphs;
- the full benchmark ran for Qwen3-0.6B, 1.7B, 4B, and 8B (see
  [`../README.md`](../README.md)).

Remaining limitations:

- single GPU only; `tensor_parallel_size` is not actually implemented;
- no MoE layers;
- no Triton attention/kernels (optional modules absent);
- plain RoPE only (`rope_type=default`);
- the PyTorch reference attention loop is slow;
- prefix-cache hashes are process-local;
- the HTTP server is not implemented;
- on a 24 GB A10 the 8B model needs a small HF batch (4) and has little KV
  headroom.

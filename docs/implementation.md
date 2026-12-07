# Current implementation documentation

This document records the implementation currently present in the root
[`serve.py`](../serve.py). It distinguishes implemented demos and building
blocks from behavior that is only declared or remains incomplete.

## Components

### Configuration

`Config` holds model and runtime settings: model identifier, dtype, maximum
sequence length, attention backend, Triton-kernel use, KV block size, batching
limits, GPU memory fraction, prefix caching, CUDA graphs, seed, tensor
parallelism, expert parallelism, and P2P all-reduce.

During initialization it:

- falls back from FlashAttention to the torch backend if FlashAttention is
  unavailable;
- warns and falls back if Triton kernels are unavailable;
- chooses a block size of 256 for FlashAttention or 16 for the other
  backends;
- disables CUDA graphs for the torch reference backend;
- asserts that tensor-parallel size does not exceed visible CUDA devices.

The source references `TRITON_KERNELS_AVAILABLE`, but this symbol is not
defined or imported in `serve.py`.

### Sampling parameters and requests

`SamplingParams` holds temperature, top-p, top-k, maximum output tokens, and
EOS behavior. `Request` stores a request ID, prompt and accumulated token IDs,
sampling parameters, computed-token counters, pending decode bookkeeping, KV
block IDs and hashes, cache-hit information, logprobs, finish state, and
preemption/chunked-prefill flags.

`num_tokens` returns prompt-plus-generated token count. `output_ids` returns
the generated-token suffix.

### Paged KV cache and prefix reuse

`KVcacheManager` maintains an ordered free-block pool, per-block reference
counts, block hashes, and a hash-to-block index. Block zero is reserved.

Token sequences are hashed in complete blocks, including the preceding block
hash so that a hash represents a block's prefix context.
`find_cached_prefix` returns the longest matching leading full blocks.
`allocate` retains cached blocks and takes additional blocks from the free
pool. `_register_full_blocks` publishes complete request blocks for future
prefix lookup. `free_request` decrements references and returns unreferenced
blocks to the pool.

The cache demo in `kv_cache_demo()` is intended to exercise synthetic
chunked-prefill, decode, shared-prefix, free, and eviction paths. It currently
fails at `allocate` calls that omit the required `cached` argument.

### Scheduler

`Scheduler` keeps waiting requests in a deque and active requests in a list.
`schedule`:

- uses `max_num_batched_tokens` as a per-step token budget;
- advances active requests;
- preempts a running request under allocation pressure;
- admits waiting requests up to `max_num_seqs`;
- finds cached prefix blocks;
- returns `ScheduledRequest` entries for the batch.

The scheduler advances `num_computed_tokens` for scheduled entries.
`Scheduler.finish` is intended to remove a request and release its blocks, but
its `reson` parameter and undefined `reason` assignment are source defects.

### Attention metadata and backends

`AttnMetadata` describes packed query boundaries, key cumulative lengths,
block tables, sequence counts and lengths, and CPU-side boundaries.

`torch_ref_attention` loops over sequences, gathers key/value blocks, expands
KV heads for grouped-query attention, constructs a causal mask, and calls
`torch.nn.functional.scaled_dot_product_attention`.

`flash_attention` calls `flash_attn_varlen_func` with packed sequence metadata
and the block table. Import failure sets `FLASH_ATTN_AVAILABLE` to false.
`ATTENTION_BACKENDS` maps `flash_attn` and `torch` to these functions. There
is no `triton` attention implementation or mapping entry.

The module globals `ATTN_META` and `ATTN_FN` hold active attention metadata
and the selected function. `ATTN_FN` defaults to `flash_attention`. No startup
path updates these globals or dispatches the model through
`ATTENTION_BACKENDS`.

`attention_demo()` is intended to build a synthetic CUDA batch and compare the
torch and FlashAttention implementations. It assumes CUDA and uses a
FlashAttention block-table shape, but its constructor currently uses mismatched
field names and its attention implementations contain unresolved defects.

### Transformer model and sampling

`RMSNorm` implements root-mean-square normalization. `Attention` implements
grouped-query projections, optional Q/K normalization for Qwen3, RoPE, KV-cache
slot writes, and attention dispatch. `MLP` implements the gated-SiLU MLP.
`DecoderLayer` combines residual attention and MLP blocks, and `Model` adds
embeddings, decoder layers, final normalization, tied or untied output
weights, and a RoPE table.

`load_model` downloads or opens a local Hugging Face model directory, creates
`Model` on CUDA, and copies matching `.safetensors` tensors. It is suitable for
plain Llama-style architectures represented by the implemented class.

`sample` implements greedy decoding plus temperature, top-k, top-p, and
Gumbel-max sampling. It is not called by a serving or generation loop.

## Command-line interface

`main()` declares:

- `serve`: start the server;
- `generate`: run one text-generation request;
- `kv-demo`: run the synthetic KV-cache demonstration;
- `attn-demo`: run the synthetic attention demonstration;
- `bench`: run the benchmark.

At present, `main()` dispatches only `kv-demo` and `attn-demo`. Parsing
`serve`, `generate`, or `bench` returns without starting or running the
associated implementation.

Available options include `--model`, `--port`, `--prompt`, `--max-tokens`,
`--temperature`, `--attention-backend`, `--max-model-len`,
`--max-num-seqs`, `--max-num-batched_tokens`, `--seed`, and benchmark options.

The CLI has several source defects:

- boolean flags use `action='store true'` or `action="store true"` instead of
  `action='store_true'`;
- `-gpu-memory-utilization` uses a single leading hyphen;
- the default attention backend is `flash-attn`, while choices use
  `flash_attn`;
- `main()` never constructs `Config` or dispatches `serve`, `generate`, or
  `bench`.

## Source defects and incomplete paths

- `TRITON_KERNELS_AVAILABLE` is used but never declared.
- `KVcacheManager.ref_cnt` and `block_hash` are sized with `block_size`
  instead of `num_blocks`, even though block IDs can range through
  `num_blocks - 1`.
- `KVcacheManager.allocate` compares `need + reclaim` to `self.free`, an
  `OrderedDict`, instead of `self.free`'s length. It also requires the
  `cached` argument even though the scheduler's running-request call omits it.
- `Scheduler.finish` uses `reson` but assigns `reason`, which is undefined.
- `torch_ref_attention` uses `meta.num_seq` while the dataclass field is
  `num_seqs`, and it assumes `k_cache[1]` is the page block size.
- `flash_attention` uses `cu_seglens_q` as a keyword while the dataclass field
  is `query_start_loc`; this code is not wired into a working model path.
- `Attention.forward` contains an invalid positional/keyword argument call:
  `ATTN_FN(q[:n], k_cache=k_cache, meta, ...)`.
- `attn-demo` constructs `AttnMetadata` with `seq_lens_loc_cpu` and
  `query_start_loc_cpu`, but the constructor fields are named
  `query_start_loc_cpu` and `seq_lens_loc_cpu`; one call in the source uses
  differently named arguments and is not a complete runnable path.
- `sample` uses `logits.device()`; PyTorch tensors expose `.device` as an
  attribute, not a method.
- `attention_backend` is named inconsistently as `triton`, `flash_attn`, and
  `flash-attn`.
- No FastAPI app, OpenAI-compatible routes, request server, text-generation
  loop, or benchmark loop is implemented.

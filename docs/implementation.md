# Current implementation documentation

## Scope

This document records the implementation currently present in the root `serve.py` as of December 4, 2026. The file describes a small vLLM-style inference engine in its module docstring, but the code currently implements only configuration/data structures, KV-cache management, a scheduler draft, attention helper functions, and CLI argument parsing. Model loading, token generation, and the OpenAI-compatible HTTP server are not implemented in the file yet.

## Components

### Configuration

`Config` collects model and runtime settings: model identifier, dtype, maximum sequence length, attention backend, Triton kernel use, KV block size, batching limits, GPU memory fraction, prefix caching, CUDA graphs, seed, tensor parallelism, expert parallelism, and the P2P all-reduce option.

During initialization it attempts to fall back when FlashAttention or Triton kernels are unavailable, sets a backend-dependent default block size, disables CUDA graphs for the torch reference backend, and asserts the tensor-parallel size does not exceed visible CUDA devices. There is an unresolved reference to `TRITON_KERNELS_AVAILABLE`; no declaration or import for it appears in `serve.py`.

### Sampling parameters and requests

`SamplingParams` holds temperature, top-p, top-k, maximum generated tokens, and EOS behavior. `Request` stores an ID, the prompt and accumulated token IDs, sampling parameters, computed-token counters, pending decode bookkeeping, KV block IDs and hashes, cache-hit information, logprobs, finish state, and preemption/chunked-prefill flags. Its `num_tokens` and `output_ids` properties derive the current sequence size and generated-token suffix.

### Paged KV cache and prefix reuse

`KVcacheManager` maintains a free-block ordered dictionary, per-block reference counts, a block-to-hash list, and a hash-to-block index. Block zero is excluded from the initial free pool. Request token sequences are hashed in full-block chunks, with each hash including the preceding block hash so that a block hash represents its prefix context.

When caching is enabled, `find_cached_prefix` returns the matching leading full blocks, excluding the last potentially incomplete block. `allocate` is intended to retain cached blocks and take additional blocks from the free pool. Full blocks can be registered for future lookup. `free_request` decrements block reference counts and returns unreferenced blocks to the pool.

### Scheduler

`Scheduler` keeps waiting requests in a deque and active requests in a list. `schedule` uses `max_num_batched_tokens` as the per-step token budget. It first attempts to advance active requests; on allocation pressure it removes a running request from the end, frees its blocks, resets its computed-token count, and returns it to the waiting queue. If no preemption occurred, the scheduler admits waiting requests up to `max_num_seqs`, looks for cached prefix blocks, and schedules as many tokens as fit the remaining budget. The resulting plan is represented by `ScheduledRequest` objects, and scheduled token counts are added to each request's `num_computed_tokens`.

`finish` is intended to remove a request and release its cache blocks. Its current implementation has a parameter/name mismatch and cannot correctly assign the finish reason as written.

### Attention metadata and backends

`AttnMetadata` describes packed query boundaries, key cumulative lengths, block tables, sequence counts and lengths, and CPU-side sequence boundaries. `torch_ref_attention` loops over sequences, gathers key/value blocks from the cache, expands KV heads to match query heads, creates a causal mask, and invokes `torch.nn.functional.scaled_dot_product_attention`.

`flash_attention` forwards packed query/key metadata and the block table to `flash_attn_varlen_func`. Import failure is handled by setting `FLASH_ATTN_AVAILABLE` to false. `ATTENTION_BACKENDS` maps the names `flash_attn` and `torch` to these functions. The configured `triton` backend has no implementation or entry in that mapping in this file.

Module globals `ATTN_META` and `ATTN_FN` appear intended to hold active attention metadata and a selected function. `ATTN_FN` defaults to `flash_attention`; no code in the file updates either global or dispatches a model layer through the mapping.

### Command-line interface

`main()` declares commands `serve`, `generate`, `kv-demo`, `attn-demo`, and `bench`, along with model, port, prompt, sampling, backend, scheduling, cache, graph, and benchmark options. It only parses the arguments. No command-specific behavior follows argument parsing, so these commands do not yet serve requests, generate text, run demos, or run benchmarks.

## Intended flow represented by the existing pieces

The data structures suggest this lifecycle: a caller creates `Request` objects with `SamplingParams`; `Scheduler.add` places them in the waiting queue; `schedule` checks for cached prefix blocks and obtains KV blocks through `KVcacheManager`; the resulting `ScheduledRequest` batch would be sent to model execution; an attention backend would use `AttnMetadata` to read the paged cache; completed requests would be removed with `Scheduler.finish` and their blocks released. The model execution, token sampling, HTTP endpoint handling, and calls connecting these stages are absent from `serve.py` at present.

## Current implementation gaps and code issues

- `TRITON_KERNELS_AVAILABLE` is used by `Config.__post_init__` but is not defined in this file.
- `KVcacheManager.ref_cnt` and `block_hash` are initialized with `block_size` entries, although the constructor receives `num_blocks`; later accesses use block IDs, so these arrays appear dimensioned by the wrong value.
- `KVcacheManager.allocate` compares `need + reclaim` (an integer) to `self.free` (an `OrderedDict`) instead of the number of free blocks. It also declares `cached` as a required argument, while the scheduler calls `allocate(req, n)` for running requests.
- `KVcacheManager.allocate` computes total token occupancy using `num_computed_tokens + cached block tokens + new tokens`. The relationship between those terms should be reviewed when repairing scheduler allocation, since admission sets the computed count from cached blocks.
- `Scheduler.finish` accepts `reson` but assigns `reason`, which is undefined.
- `torch_ref_attention` uses `meta.num_seq`, while the dataclass field is named `num_seqs`; it also assigns `bs = k_cache[1]`, which is a tensor, where the code appears to need the cache block size dimension.
- `flash_attention` spells the argument `cu_seglens_q`; the FlashAttention API may expect `cu_seqlens_q`. The installed API/version should be checked when this backend is implemented.
- The argparse declarations use malformed values such as `action='store true'` and `action="store true"`; argparse expects `store_true`.
- The parser option `-gpu-memory-utilization` uses a single leading hyphen rather than the other options' double-hyphen style.
- The default CLI attention backend is `flash-attn`, but the choices are `flash_attn` and `torch`, so parsing defaults may conflict with declared choices.
- The `main()` parser currently never constructs `Config` or dispatches any of the declared commands. The advertised serving, generation, demo, and benchmark flows are not yet present.

These are observations of the current source, not claims that the features are complete or operational. The project README currently contains only a one-line description and does not add further implementation details.

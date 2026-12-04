# `serve.py` UML and method relationships

This diagram describes the code currently present in the root `serve.py`. Solid associations show stored references or direct ownership; dashed dependencies show calls or usage. Module-level functions and globals are included because they form part of the script's execution and attention path.

```mermaid
classDiagram
    class Config {
        +model: str
        +dtype: torch.dtype
        +max_model_len: int
        +attention_backend: str
        +use_triton_kernels: bool
        +block_size: int
        +max_num_seqs: int
        +max_num_batched_tokens: int
        +gpu_memory_utilization: float
        +enable_prefix_caching: bool
        +use_cuda_graphs: bool
        +seed: int
        +tensor_parallel_size: int
        +expert_parallel: bool
        +p2p_all_reduce: bool
        +__post_init__()
    }
    class SamplingParams {
        +temperature: float
        +top_p: float
        +top_k: int
        +max_tokens: int
        +ignore_eos: bool
    }
    class Request {
        +request_id: str
        +prompt_len: int
        +token_ids: list[int]
        +params: SamplingParams
        +num_computed_tokens: int
        +pending: int
        +pending_row: int
        +block_ids: list[int]
        +block_hashes: list[int]
        +num_cached_tokens: int
        +logprobs: list[Tensor]
        +finished: bool
        +finish_reason: str | None
        +was_preempted: bool
        +was_chunked_prefill: bool
        +num_tokens: int
        +output_ids: list[int]
    }
    class KVcacheManager {
        +block_size: int
        +enable_caching: bool
        +ref_cnt: list[int]
        +block_hash: list[int | None]
        +free: OrderedDict
        +hash_to_block: dict
        +num_free: int
        +_update_hashes(req)
        +find_cached_prefix(req)
        +allocate(req, num_new_tokens, cached)
        +_register_full_blocks(req, num_tokens)
        +free_request(req)
    }
    class ScheduledRequest {
        +req: Request
        +num_computed: int
        +num_new: int
        +completes_prompt: bool
    }
    class Scheduler {
        +cfg: Config
        +kv: KVcacheManager
        +waiting: deque
        +running: list
        +add(req)
        +has_work()
        +schedule()
        +finish(req, reason)
    }
    class AttnMetadata {
        +slot_mapping: Tensor
        +query_start_loc: Tensor
        +cu_seqlens_k: Tensor
        +block_table: Tensor
        +num_seqs: int
        +max_query_len: int
        +max_seq_lens: int
        +query_start_loc_cpu: list[int]
        +seq_lens_loc_cpu: list[int]
    }
    class main {
        <<function>>
        +parse CLI arguments
    }
    class torch_ref_attention {
        <<function>>
        +compute reference attention
    }
    class flash_attention {
        <<function>>
        +dispatch FlashAttention
    }
    class ATTENTION_BACKENDS {
        <<module mapping>>
    }
    class ATTN_META {
        <<module global>>
    }
    class ATTN_FN {
        <<module global>>
    }

    Request --> SamplingParams : stores generation settings
    Scheduler --> Config : reads scheduling limits
    Scheduler --> KVcacheManager : allocates, reclaims, and frees blocks
    Scheduler ..> Request : queues and updates request state
    Scheduler ..> ScheduledRequest : emits one item per planned request
    ScheduledRequest --> Request : wraps scheduled request
    KVcacheManager ..> Request : reads tokens and mutates block metadata
    torch_ref_attention ..> AttnMetadata : reads sequence lengths and block table
    flash_attention ..> AttnMetadata : forwards packed sequence metadata
    ATTENTION_BACKENDS ..> torch_ref_attention : maps "torch"
    ATTENTION_BACKENDS ..> flash_attention : maps "flash_attn"
    ATTN_META ..> AttnMetadata : optional metadata slot
    ATTN_FN ..> flash_attention : default function value
    main ..> Config : not connected in current code
    main ..> Scheduler : not connected in current code
```

## Method and function connections

| Method or function | Connects to | Role in the current script |
|---|---|---|
| `Config.__post_init__` | `FLASH_ATTN_AVAILABLE`, `TRITON_KERNELS_AVAILABLE`, PyTorch CUDA device count | Applies backend fallbacks, chooses a block size, disables CUDA graphs for the torch reference backend, and checks tensor-parallel size. `TRITON_KERNELS_AVAILABLE` is referenced but not defined in this file. |
| `Request.num_tokens` | `Request.token_ids` | Returns the current prompt-plus-generated token count. Used by KV hashing and scheduler calculations. |
| `Request.output_ids` | `Request.token_ids`, `Request.prompt_len` | Returns generated tokens after the prompt. |
| `KVcacheManager.num_free` | `KVcacheManager.free` | Returns the number of currently free blocks. |
| `KVcacheManager._update_hashes(req)` | `Request.token_ids`, `Request.block_hashes`, `Request.num_tokens` | Adds chained hashes for complete token blocks. Called by prefix lookup and full-block registration. |
| `KVcacheManager.find_cached_prefix(req)` | `_update_hashes`, `hash_to_block`, `Request.block_hashes` | Finds the longest prefix of full blocks already in the cache; returns block IDs. Called on scheduler admission. |
| `KVcacheManager.allocate(req, num_new_tokens, cached)` | `Request` block metadata, `free`, `ref_cnt`, `block_hash`, `hash_to_block`, `_register_full_blocks` | Retains cached blocks and allocates additional blocks; registers hashes for full blocks. Intended to return whether allocation succeeded. |
| `KVcacheManager._register_full_blocks(req, num_tokens)` | `_update_hashes`, `Request.block_ids`, `block_hash`, `hash_to_block` | Associates complete request blocks with their hashes for later prefix reuse. |
| `KVcacheManager.free_request(req)` | `Request.block_ids`, `ref_cnt`, `free` | Decrements references and returns blocks with zero references to the free pool, then clears the request's block table. |
| `ScheduledRequest.completes_prompt` | `num_computed`, `num_new`, `req.num_tokens` | Indicates whether this scheduled chunk reaches the request's current final token. |
| `Scheduler.add(req)` | `waiting`, `Request` | Enqueues a new waiting request. |
| `Scheduler.has_work()` | `waiting`, `running` | Reports whether either queue has pending work. |
| `Scheduler.schedule()` | `Config`, `KVcacheManager`, `Request`, `ScheduledRequest` | Builds a token-budgeted batch, tries to continue running requests, may preempt the last running request when allocation fails, admits waiting requests with prefix-cache lookup, and advances computed-token counters. |
| `Scheduler.finish(req, reason)` | `running`, `waiting`, `KVcacheManager.free_request`, `Request` | Removes a request and releases its KV blocks. As written, it has a misspelled parameter (`reson`) and assigns from an undefined name (`reason`). |
| `torch_ref_attention(q, k_cache, v_cache, meta, scale)` | PyTorch SDPA, `AttnMetadata` | Reference implementation: unpacks block-table KV data, expands KV heads for grouped-query attention, applies a causal mask, and computes scaled dot-product attention. |
| `flash_attention(q, k_cache, v_cache, meta, scale)` | `flash_attn_varlen_func`, `AttnMetadata` | Calls FlashAttention's variable-length function using packed query/key lengths and the page table. |
| `main()` | `argparse` | Declares a command and CLI options and parses them. It does not create a `Config`, load a model, start an HTTP server, or execute the parsed command. |

## Current execution path

Running the file calls `main()` and parses CLI arguments. The scheduling, cache, and attention components are defined but are not wired into an inference or HTTP-serving path in the current file. `ATTENTION_BACKENDS`, `ATTN_META`, and `ATTN_FN` are module-level routing/state placeholders; only the mapping and default function value are assigned here.

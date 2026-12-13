# `serve.py` UML and method relationships

This diagram describes the code currently present in
[`serve.py`](../serve.py). Solid associations show stored references or direct
ownership; dashed dependencies show calls or usage. The HTTP server, Triton
kernels, MoE layers, and tensor parallelism are not part of this build.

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
        +forced_token_ids: list[int] | None
        +return_logprobs: bool
    }
    class Request {
        +request_id: str
        +prompt_len: int
        +token_ids: list[int]
        +params: SamplingParams
        +num_computed_tokens: int
        +block_ids: list[int]
        +block_hashes: list[int]
        +num_cached_tokens: int
        +logprobs: list[Tensor]
        +finished: bool
        +finish_reason: str | None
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
    class RMSNorm {
        +weight: Parameter
        +forward(x)
    }
    class Attention {
        +H: int
        +Hkv: int
        +D: int
        +q_proj: Linear
        +k_proj: Linear
        +v_proj: Linear
        +o_proj: Linear
        +kv_cache: Tensor
        +forward(x, cos, sin)
    }
    class MLP {
        +gate_proj: Linear
        +up_proj: Linear
        +down_proj: Linear
        +forward(x)
    }
    class DecoderLayer {
        +self_attn: Attention
        +mlp: MLP
        +forward(x, cos, sin)
    }
    class Model {
        +embed_tokens: Embedding
        +layers: ModuleList
        +norm: RMSNorm
        +lm_head: Linear
        +forward(input_ids, positions)
        +logits(hidden)
    }
    class PackedBatch {
        +ids: list[int]
        +pos: list[int]
        +slots: list[int]
        +qsl: list[int]
        +seq_lens: list[int]
        +bt: ndarray
        +logit_rows: list[int]
    }
    class ModelRunner {
        +cfg: Config
        +model: Model
        +graphs: dict
        +input_ids: Tensor
        +positions: Tensor
        +slot_mapping: Tensor
        +query_start_loc: Tensor
        +cu_seqlens_k: Tensor
        +block_table: Tensor
        +allocate_kv_cache()
        +autotune_triton()
        +graph_sizes()
        +capture_cuda_graphs()
        +_prepare(batch, pad_to, for_graph)
        +run(batch)
    }
    class Output {
        +request_id: str
        +text: str
        +delta: str
        +token_ids: list[int]
        +finished: bool
        +finish_reason: str | None
        +num_prompt_tokens: int
        +num_cached_tokens: int
        +logprobs: list[Tensor] | None
    }
    class Detokenizer {
        +text: str
        +prefix: int
        +read: int
        +update(ids, final) str
    }
    class Engine {
        +cfg: Config
        +tokenizer
        +stop_ids: set
        +runner: ModelRunner
        +kv: KVcacheManager
        +scheduler: Scheduler
        +detok: dict
        +requests: dict
        +add_request(prompt, params, request_id)
        +abort(request_id)
        +has_work()
        +step()
        +generate(prompts, params)
    }
    class main {
        <<function>>
        +parse CLI arguments and dispatch
    }
    class torch_ref_attention {
        <<function>>
        +paged SDPA reference
    }
    class flash_attention {
        <<function>>
        +paged FlashAttention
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
    class load_model {
        <<function>>
    }
    class sample {
        <<function>>
    }
    class kv_cache_demo {
        <<function>>
    }
    class attention_demo {
        <<function>>
    }
    class build_shared_prefix {
        <<function>>
    }
    class load_benchmark_prompts {
        <<function>>
    }
    class hf_static_generate {
        <<function>>
    }
    class tinyserve_generate {
        <<function>>
    }
    class benchmark {
        <<function>>
    }

    Request --> SamplingParams : stores generation settings
    Scheduler --> Config : reads scheduling limits
    Scheduler --> KVcacheManager : allocates, reclaims, and frees blocks
    Scheduler ..> Request : queues and updates request state
    Scheduler ..> ScheduledRequest : emits one item per planned request
    ScheduledRequest --> Request : wraps scheduled request
    KVcacheManager ..> Request : reads tokens and mutates block metadata
    ModelRunner --> Config : reads runtime limits
    ModelRunner --> Model : owns and executes
    ModelRunner ..> AttnMetadata : builds per step
    ModelRunner ..> PackedBatch : documents packed step shape
    Engine --> ModelRunner : owns
    Engine --> KVcacheManager : owns
    Engine --> Scheduler : owns
    Engine --> Detokenizer : one per active request
    Engine ..> Request : admits and finishes
    Engine ..> Output : emits
    Detokenizer ..> Output : produces text deltas
    torch_ref_attention ..> AttnMetadata : reads sequence lengths and block table
    flash_attention ..> AttnMetadata : forwards packed sequence metadata
    ATTENTION_BACKENDS ..> torch_ref_attention : maps "torch"
    ATTENTION_BACKENDS ..> flash_attention : maps "flash_attn"
    ATTN_META ..> AttnMetadata : active metadata slot
    ATTN_FN ..> flash_attention : default function value
    Attention --> ATTN_META : reads active metadata
    Attention --> ATTN_FN : dispatches attention
    Attention --> ModelRunner : KV cache tensors come from here
    DecoderLayer --> Attention : owns
    DecoderLayer --> MLP : owns
    DecoderLayer --> RMSNorm : uses input and post-attention norms
    Model --> DecoderLayer : owns layers
    Model --> RMSNorm : owns final norm
    load_model ..> Model : constructs and loads
    sample ..> SamplingParams : reads generation settings
    kv_cache_demo ..> KVcacheManager : creates and exercises
    kv_cache_demo ..> Request : creates synthetic requests
    attention_demo ..> AttnMetadata : creates metadata
    attention_demo ..> torch_ref_attention : compares
    attention_demo ..> flash_attention : compares
    benchmark ..> build_shared_prefix : builds common system prompt
    benchmark ..> load_benchmark_prompts : samples real prompts
    benchmark ..> hf_static_generate : baseline
    benchmark ..> tinyserve_generate : engine runs
    benchmark ..> Engine : creates with/without prefix cache
    tinyserve_generate ..> Engine : drives step loop
    main ..> kv_cache_demo : dispatches
    main ..> attention_demo : dispatches
    main ..> benchmark : dispatches
    main ..> Engine : dispatches generate
```

## Method and function connections

| Method or function | Connects to | Role in the current script |
|---|---|---|
| `Config.__post_init__` | `FLASH_ATTN_AVAILABLE`, `TRITON_KERNELS_AVAILABLE`, PyTorch CUDA device count | Normalizes backend names, applies backend/CUDA-graph fallbacks, chooses a block size, and checks TP size only when TP > 1. |
| `Request.num_tokens` | `Request.token_ids` | Prompt-plus-generated token count, used by hashing and scheduling. |
| `Request.output_ids` | `Request.token_ids`, `Request.prompt_len` | Generated-token suffix. |
| `KVcacheManager.num_free` | `KVcacheManager.free` | Number of free blocks. |
| `KVcacheManager._update_hashes(req)` | `Request.token_ids`, `Request.block_hashes` | Adds chained hashes for complete token blocks. |
| `KVcacheManager.find_cached_prefix(req)` | `_update_hashes`, `hash_to_block` | Longest matching leading full-block prefix. |
| `KVcacheManager.allocate(req, num_new_tokens, cached=())` | block metadata, `free`, `ref_cnt`, `block_hash`, `hash_to_block`, `_register_full_blocks` | Retains cached blocks, allocates new ones, and registers full blocks. Returns success. |
| `KVcacheManager._register_full_blocks(req, num_tokens)` | `_update_hashes`, `block_ids`, `block_hash`, `hash_to_block` | Publishes complete blocks for future prefix hits. |
| `KVcacheManager.free_request(req)` | `block_ids`, `ref_cnt`, `free` | Drops references and returns unreferenced blocks to the pool. |
| `ScheduledRequest.completes_prompt` | `num_computed`, `num_new`, `req.num_tokens` | Whether this chunk reaches the request's current final token. |
| `Scheduler.add(req)` | `waiting` | Enqueues a new request. |
| `Scheduler.has_work()` | `waiting`, `running` | Whether any request is pending. |
| `Scheduler.schedule()` | `Config`, `KVcacheManager`, `Request`, `ScheduledRequest` | Builds a token-budgeted batch, preempts under pressure, admits waiting requests, and advances computed counters. |
| `Scheduler.finish(req, reason)` | `running`, `waiting`, `KVcacheManager.free_request` | Marks a request finished and releases its pages. |
| `torch_ref_attention(q, k_cache, v_cache, meta, scale)` | PyTorch SDPA, `AttnMetadata` | Gathers paged KV, expands GQA heads, applies a causal mask, and computes attention. |
| `flash_attention(q, k_cache, v_cache, meta, scale)` | `flash_attn_varlen_func`, `AttnMetadata` | Calls FlashAttention with packed lengths, max lengths, and the page table. |
| `Attention.forward(x, cos, sin)` | `ATTN_META`, `ATTN_FN`, KV cache | Projects Q/K/V, applies Q/K norm and RoPE, writes this step's KV slots, dispatches attention, and projects the output. |
| `Model.forward(input_ids, positions)` | embeddings, decoder layers, RoPE buffers | Runs the transformer and returns the final hidden state. |
| `Model.logits(hidden)` | embedding or LM-head weights | Float logits for the output vocabulary. |
| `ModelRunner.__init__(cfg)` | `load_model`, `Config`, buffers | Loads weights, creates persistent GPU buffers, and records other-process memory. |
| `ModelRunner.allocate_kv_cache()` | `Model`, `Config`, CUDA memory stats | Measures activation peak and sizes one KV tensor per layer. |
| `ModelRunner.capture_cuda_graphs()` | `_prepare`, `Model`, `graphs` | Captures decode-only graphs for each batch bucket in a shared pool. |
| `ModelRunner._prepare(batch, pad_to, for_graph)` | `ScheduledRequest`, buffers, `AttnMetadata` | Packs token IDs, positions, slots, query starts, key lengths, and page-table rows. |
| `ModelRunner.run(batch)` | `_prepare`, `graphs`, `Model.logits`, `sample` | Replays a decode graph or runs eagerly, then samples one token per request. |
| `Engine.__init__(cfg)` | `AutoTokenizer`, `GenerationConfig`, `ModelRunner`, `KVcacheManager`, `Scheduler` | Builds the full runtime. |
| `Engine.add_request(prompt, params, request_id)` | tokenizer, `Request`, `Scheduler`, `Detokenizer` | Tokenizes, queues, and creates request state. |
| `Engine.step()` | `Scheduler.schedule`, `ModelRunner.run`, `Scheduler.finish`, `Detokenizer` | Runs one step, applies stop/length conditions, and emits `Output`s. |
| `Engine.generate(prompts, params)` | `add_request`, `step` | Offline batch loop. |
| `Engine.abort(request_id)` | `Scheduler.finish` | Stops a request and frees pages. |
| `Detokenizer.update(ids, final)` | tokenizer | Emits only the new stable text, holding incomplete UTF-8. |
| `sample(logits, params)` | `SamplingParams` | Greedy, temperature, top-k, top-p, and Gumbel-max sampling. |
| `load_model(name, dtype, max_position)` | `huggingface_hub`, `safetensors`, `AutoConfig`, `Model` | Downloads or opens a checkpoint and copies weights onto CUDA. |
| `kv_cache_demo()` | `KVcacheManager`, `Request` | Synthetic allocation, sharing, eviction, and OOM walkthrough (CPU). |
| `attention_demo()` | CUDA tensors, `AttnMetadata`, both attention backends | Compares the torch and FlashAttention outputs. |
| `build_shared_prefix(tok, alpaca, num_tokens, seed)` | tokenizer, Alpaca rows | Builds the long common system prompt. |
| `load_benchmark_prompts(tok, num_prompts, edges, seed, chat, prefix_tokens)` | `datasets`, tokenizer, `build_shared_prefix` | Samples real instructions per length bin and applies the chat template. |
| `hf_static_generate(model, tok, prompts, max_tokens, batch_size, stop_ids, ignore_eos)` | `AutoModelForCausalLM.generate` | Fixed-batch padded HF baseline. |
| `tinyserve_generate(engine, prompts, max_tokens, ignore_eos)` | `Engine` | Continuous-batching run with per-request finish times and cache hits. |
| `benchmark(a)` | the three generators, `Engine`, `pandas` | Runs all three configurations and prints/returns the results table. |
| `main()` | `argparse`, demo/bench/generate dispatch | Parses options and dispatches commands; `serve` is a placeholder. |

## Current execution path

`kv-demo` and `attn-demo` run standalone. `bench` runs the HF baseline and two
engine configurations. `generate` builds an `Engine` and runs one request.
`serve` prints that no HTTP server is included. The scheduling, cache,
transformer, and attention components are all wired into `ModelRunner` and
`Engine` for the single-GPU dense path.

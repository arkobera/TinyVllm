# TinyVllm

TinyVllm is a single-file, from-scratch LLM inference implementation in
[`serve.py`](serve.py). It contains configuration and request types, a paged KV
cache, chunked-prefill scheduling, attention demos, a plain-PyTorch transformer
model, and a Hugging Face safetensors loader.

> The serving, text-generation, and benchmark commands are declared by the CLI
> but are not implemented in the current `main()` dispatch. Both demo functions
> are dispatched, but their current source paths contain defects that prevent
> them from completing reliably.

## Requirements

The script targets an NVIDIA CUDA environment and uses:

- Python 3
- PyTorch
- NumPy
- Hugging Face `huggingface_hub`
- `safetensors`
- `transformers`
- FastAPI (imported by the server module, but the server is not started)
- FlashAttention, optionally, for the `flash_attn` demo/backend

`serve.py` also defines interfaces for Triton kernels, but that implementation
is not in this repository.

## Run the demos

From the repository root:

```bash
python serve.py kv-demo
python serve.py attn-demo
```

`kv-demo` is intended to work through cache allocation, prefix reuse, decoding,
freeing, and eviction using a synthetic request list. The current
`allocate(..., cached)` call requirement and cache dimensions need correction
before this demo completes.

`attn-demo` is intended to require CUDA and create a three-request
paged-attention example comparing the PyTorch reference implementation with
FlashAttention. Its current metadata constructor names and attention
implementation contain defects that need correction before it completes.

## CLI commands

```text
python serve.py serve
python serve.py generate
python serve.py kv-demo
python serve.py attn-demo
python serve.py bench
```

Common options include `--model`, `--port`, `--prompt`, `--max-tokens`,
`--temperature`, `--attention-backend`, `--max-model-len`,
`--max-num-seqs`, `--max-num-batched_tokens`, `--seed`, and benchmark options.
Only `kv-demo` and `attn-demo` are currently dispatched. Parsing `serve`,
`generate`, or `bench` prints no result because `main()` returns after demo
dispatch with no server or generation loop.

## Implementation overview

- `Config` describes model, attention, KV-cache, batching, and parallelism
  settings.
- `SamplingParams` and `Request` hold generation settings and per-request state.
- `KVcacheManager` provides block allocation, reference counting, LRU eviction,
  and chained prefix hashes.
- `Scheduler` builds chunked-prefill/decode plans and can preempt running
  requests under KV-cache pressure.
- `AttnMetadata`, `torch_ref_attention`, and `flash_attention` describe and
  execute paged variable-length attention.
- `RMSNorm`, `Attention`, `MLP`, `DecoderLayer`, and `Model` implement the
  transformer and RoPE path.
- `load_model` loads a Hugging Face model and safetensors weights.
- `sample` implements greedy, temperature, top-k, and top-p sampling.

See [the implementation notes](docs/implementation.md) for component-level
details and known source limitations, and [the UML document](docs/serve-uml.md)
for relationships between the classes and functions.

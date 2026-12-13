"""
Run tinyserve's benchmarks on Modal.

    conda activate genai
    modal run bench_modal.py                      # all recommended Qwen3 models
    modal run bench_modal.py --models Qwen/Qwen3-0.6B
    modal run bench_modal.py --smoke              # quick correctness check

Results are printed as JSON and written to bench_results.json locally.
"""
import json
import os

import modal

app = modal.App("tinyserve-bench")

# Reuse downloaded weights between runs instead of pulling them every time.
hf_cache = modal.Volume.from_name("tinyserve-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "transformers==4.57.6",
        "datasets==4.3.0",
        "pandas",
        "numpy",
        "accelerate",
        "safetensors",
        "huggingface_hub",
        "fastapi",
        "hf_transfer",
        "einops",
        # prebuilt for torch 2.5.1+cu124 (cxx11 ABI False), python 3.11
        "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/"
        "flash_attn-2.7.4.post1+cu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .add_local_file("serve.py", remote_path="/root/serve.py")
)

MODELS = [
    "Qwen/Qwen3-0.6B",
    "Qwen/Qwen3-1.7B",
    "Qwen/Qwen3-4B",
    "Qwen/Qwen3-8B",
]


def bench_args(model: str, serve_mod, **overrides):
    """The CLI defaults, as a Namespace benchmark() can consume."""
    a = dict(
        model=model,
        attention_backend="flash_attn" if serve_mod.FLASH_ATTN_AVAILABLE else "torch",
        max_model_len=8192,
        max_num_seqs=128,
        max_num_batched_tokens=2048,
        gpu_memory_utilization=0.85,
        no_cuda_graphs=False,
        no_prefix_caching=False,
        bench_num_prompts=100,
        bench_bins="1,64,512,2048",
        bench_max_tokens=512,
        bench_hf_batch_size=16,
        ignore_eos=False,
        bench_prefix_tokens=1024,
        bench_raw=False,
        seed=0,
    )
    a.update(overrides)
    return a


@app.function(image=image, gpu="A10", timeout=60 * 60 * 4,
              volumes={"/root/.cache/huggingface": hf_cache})
def smoke_check(model: str) -> str:
    """Load a model, run a short generation and check it is coherent."""
    import torch
    import serve

    print("gpu:", torch.cuda.get_device_name(0))
    print("torch:", torch.__version__, "cxx11 abi:", torch._C._GLIBCXX_USE_CXX11_ABI)
    print("flash_attn:", serve.FLASH_ATTN_AVAILABLE)
    serve.attention_demo()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    hf = AutoModelForCausalLM.from_pretrained(
        model, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    prompt = "The capital of France is"
    ids = tok(prompt)["input_ids"]
    with torch.inference_mode():
        hf_logits = hf(torch.tensor([ids], device="cuda")).logits[0, -1].float()
        hf_gen = hf.generate(torch.tensor([ids], device="cuda"), do_sample=False,
                             max_new_tokens=8, pad_token_id=tok.eos_token_id)
    forced = hf_gen[0, len(ids):].tolist()
    print("HF generated:", repr(tok.decode(forced, skip_special_tokens=True)), forced)
    with torch.inference_mode():
        hf_all = hf(torch.tensor([ids + forced], device="cuda")).logits[0].float()
    hf_lp = [hf_all[len(ids) - 1 + j].log_softmax(-1).cpu() for j in range(len(forced))]

    texts = []
    runs = [("torch", False)]
    if serve.FLASH_ATTN_AVAILABLE:
        runs += [("flash_attn", False), ("flash_attn", True)]
    for backend, graphs in runs:
        print(f"--- backend={backend} cuda_graphs={graphs}")
        cfg = serve.Config(model=model, attention_backend=backend, max_model_len=2048,
                           max_num_seqs=8, max_num_batched_tokens=512,
                           gpu_memory_utilization=0.8, use_cuda_graphs=graphs)
        engine = serve.Engine(cfg)

        # teacher-free logit check: prefill the prompt and compare the last row
        req = serve.Request("check", list(ids), serve.SamplingParams(max_tokens=1))
        engine.scheduler.add(req)
        batch = engine.scheduler.schedule()
        _, logits = engine.runner.run(batch)
        engine.scheduler.finish(req, "check")
        diff = (logits[0].float() - hf_logits).abs()
        top = logits[0].topk(5)
        hf_top = hf_logits.topk(5)
        print(f"logits max|diff|={diff.max().item():.4f} mean|diff|={diff.mean().item():.4f}")
        print("  ours:", [(int(i), round(float(v), 3)) for v, i in zip(*top)])
        print("  hf:  ", [(int(i), round(float(v), 3)) for v, i in zip(*hf_top)])

        out = engine.generate([prompt], serve.SamplingParams(
            temperature=0.0, max_tokens=8, return_logprobs=True))[0]
        print("generated:", repr(out.text), out.token_ids)
        print("per-step argmax:", [int(lp.argmax()) for lp in out.logprobs])

        forced_out = engine.generate([prompt], serve.SamplingParams(
            temperature=0.0, max_tokens=len(forced), forced_token_ids=forced,
            return_logprobs=True))[0]
        step_diffs = [float((lp - hf).abs().max())
                      for lp, hf in zip(forced_out.logprobs, hf_lp)]
        top1 = [int(lp.argmax()) == int(hf.argmax())
                for lp, hf in zip(forced_out.logprobs, hf_lp)]
        print("per-step max|logprob diff|:", [round(d, 3) for d in step_diffs])
        print("top1 matches:", top1)
        free_vs_forced = [float((a - b).abs().max())
                          for a, b in zip(out.logprobs, forced_out.logprobs)]
        print("free vs forced:", [round(d, 3) for d in free_vs_forced])
        texts.append(out.text)
        del engine
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    return texts[-1]


@app.function(image=image, gpu="A10", timeout=60 * 60 * 6,
              volumes={"/root/.cache/huggingface": hf_cache})
def run_bench(model: str, overrides: dict) -> dict:
    """Run one model through the full HF vs tinyserve benchmark."""
    import argparse
    import serve

    a = argparse.Namespace(**bench_args(model, serve, **overrides))
    print(f"[modal] benchmarking {model} on {__import__('torch').cuda.get_device_name(0)}")
    df = serve.benchmark(a)
    return json.loads(df.to_json(orient="index"))


@app.local_entrypoint()
def main(models: str = ",".join(MODELS), smoke: bool = False,
         max_model_len: int = 8192, hf_batch_size: int = 16,
         num_prompts: int = 100, max_tokens: int = 512,
         bins: str = "1,64,512,2048", max_num_seqs: int = 128,
         graphs: bool = True):
    if smoke:
        for m in models.split(","):
            print(f"\n=== smoke {m} ===")
            print(smoke_check.remote(m))
        return

    path = os.path.join(os.path.dirname(__file__), "bench_results.json")
    out = {}
    if os.path.exists(path):
        with open(path) as f:
            out = json.load(f)
    for m in models.split(","):
        overrides = {
            "max_model_len": max_model_len,
            # the 8B model's KV cache needs a smaller HF static batch on a 24 GB A10
            "bench_hf_batch_size": 4 if "8B" in m else hf_batch_size,
            "bench_num_prompts": num_prompts,
            "bench_max_tokens": max_tokens,
            "bench_bins": bins,
            "max_num_seqs": max_num_seqs,
            "no_cuda_graphs": not graphs,
        }
        print(f"\n=== benchmark {m} ===", flush=True)
        result = run_bench.remote(m, overrides)
        out[m] = result
        with open(path, "w") as f:
            json.dump(out, f, indent=2)
        print(json.dumps({m: result}, indent=2), flush=True)
        print(f"wrote {path}", flush=True)

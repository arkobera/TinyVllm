"""
tinyserve: a small vLLM-style inference engine in one file.

This is a simpler implementation of Paged KV Cache with prefix caching,
continuous batching with chunked prefill, FlashAttention (or a pure torch
reference) and CUDA graphs for decoding.

Current support is for Llama-style dense models such as Qwen2/2.5 and Qwen3.
The HTTP server and the optional Triton/MoE kernels are not part of this build.
"""
import argparse
import gc
import glob
import os
import random
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass
import warnings

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch.nn as nn

from datasets import load_dataset
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoConfig
from transformers import AutoModelForCausalLM
from transformers import AutoTokenizer, GenerationConfig

try:
    from flash_attn import flash_attn_varlen_func
    FLASH_ATTN_AVAILABLE = True
except ImportError:
    FLASH_ATTN_AVAILABLE = False

# The Triton kernels and the P2P all-reduce live in optional sibling modules
# (tinykernels.py / tinycomm.py) that are not part of this repository. When
# they are missing we fall back to plain torch ops and the default backend.
try:
    import tinykernels as tk
    TRITON_KERNELS_AVAILABLE = True
except ImportError:
    tk = None
    TRITON_KERNELS_AVAILABLE = False

try:
    import tinycomm as tc
except ImportError:
    tc = None

# MoE layers only exist when the kernels module provides them.
SparseMoE = getattr(tk, "SparseMoE", None) if tk is not None else None

# Tensor parallel state. The single-process path in this file is TP_SIZE == 1;
# a launcher may export these when running one process per GPU.
TP_SIZE = int(os.environ.get("TP_SIZE", "1"))
TP_RANK = int(os.environ.get("TP_RANK", "0"))
TP_GROUP = None
TP_CPU_GROUP = None
TP_P2P = None
TRITON_KERNELS = False

@dataclass
class Config:

    model: str
    dtype: torch.dtype = torch.bfloat16 # bfloat16 inference by default
    max_model_len: int = 4096 # max prompt + output we accept
    attention_backend: str = "triton" # triton (ours, tinykernels.py) | flash_attn | torch (reference)
    use_triton_kernels: bool = True # fused RMSNorm, RoPE, SiLU, MoE (False: the plain torch ops)
    block_size: int = 0 # 0 is autoselect for backend
    max_num_seqs: int = 128 # max requests we can have in a batch
    max_num_batched_tokens: int = 2048 # token budget per step
    gpu_memory_utilization: float = 0.85 # total gpu memory allocated
    enable_prefix_caching: bool = True # reuse common prefixes
    use_cuda_graphs: bool = True # capture cuda graphs for decode only
    seed: int = 0 # determinism

    tensor_parallel_size: int = 1 # split dense layers like Megatron
    expert_parallel: bool = False # MoE under tp > 1: whole experts per GPU instead of slicing every expert
    p2p_all_reduce: bool = True # tp > 1: our all-reduce over NVLink/P2P (tinycomm.py) instead of NCCL

    def __post_init__(self):
        # accept "flash-attn" as well as "flash_attn"
        self.attention_backend = self.attention_backend.replace("-", "_")

        # if flash_attn not available dont use
        if self.attention_backend == "flash_attn" and not FLASH_ATTN_AVAILABLE:
            warnings.warn("flash attention not available, default to torch")
            self.attention_backend = "torch"

        if (self.attention_backend == "triton" or self.use_triton_kernels) and not TRITON_KERNELS_AVAILABLE:
            warnings.warn("triton kernels not available, falling back to flash_attn (or torch) and torch ops")
            if self.attention_backend == "triton":
                self.attention_backend = "flash_attn" if FLASH_ATTN_AVAILABLE else "torch"
            self.use_triton_kernels = False

        if self.attention_backend == "triton" and not TRITON_KERNELS_AVAILABLE:
            warnings.warn("triton attention not available, falling back to flash_attn (or torch)")
            self.attention_backend = "flash_attn" if FLASH_ATTN_AVAILABLE else "torch"

        # the P2P all-reduce is one of the Triton kernels: --no-triton-kernels means NCCL
        if not self.use_triton_kernels:
            self.p2p_all_reduce = False

        # set page size as small as possible based on backend
        if self.block_size == 0:
            self.block_size = 256 if self.attention_backend == "flash_attn" else 16

        # our manually looped torch implementation cant be cuda graphed
        if self.attention_backend == "torch":
            self.use_cuda_graphs = False  # its Python loop can't be captured
        if not torch.cuda.is_available():
            self.use_cuda_graphs = False

        if self.tensor_parallel_size > 1:
            assert torch.cuda.is_available() and self.tensor_parallel_size <= torch.cuda.device_count(), \
                f"--tensor-parallel-size {self.tensor_parallel_size} but only {torch.cuda.device_count()} GPUs visible"


@dataclass
class SamplingParams:
    temperature: float = 1.0 # 0 means greedy decode
    top_p: float = 1.0
    top_k: int = -1          # -1 means off
    max_tokens: int = 64     # max tokens to gen
    ignore_eos: bool = False # normally we stop gen on eos token
    forced_token_ids: list[int] | None = None # teacher forcing for equivalence tests
    return_logprobs: bool = False             # keep per-token logprobs (debug)


class Request:

    def __init__(self, 
                 request_id: str, 
                 prompt_ids: list[int], 
                 params: SamplingParams):

        self.request_id = request_id
        self.prompt_len = len(prompt_ids)

        # prompt + generated so far
        self.token_ids = list(prompt_ids) 
        self.params = params

        # how many of those tokens already have K/V written
        self.num_computed_tokens = 0

        # async scheduling. We will run the scheduler for step n+1 while the GPU
        # is running step n. This means the new token from step n hasnt arrived yet
        # so we keep a placeholder. the pending_row tells us which row in that
        # steps sampled tokens it is in
        self.pending = 0
        self.pending_row = -1

        # this requests page table (what blocks contain the KV cache
        # for this specific request?)
        self.block_ids: list[int] = []


        # One has per full block, for prefix reuse
        self.block_hashes: list[int] = [] 
        self.num_cached_tokens = 0 # prefix-cache hits at admission
        self.logprobs: list[torch.Tensor] = []
        self.finished = False
        self.finish_reason: str | None = None

        # some metadata about the request if it was preempted or chunk prefilled
        self.was_preempted = False
        self.was_chunked_prefill = False

    @property
    def num_tokens(self):
        return len(self.token_ids)

    @property
    def output_ids(self):
        return self.token_ids[self.prompt_len:]

class KVcacheManager:

    def __init__(self,num_blocks,block_size,enable_caching):
        self.block_size = block_size
        self.enable_caching = enable_caching
        # one entry per block id, not per token slot in a block
        self.ref_cnt = [0]*num_blocks
        self.block_hash: list[int|None] = [None]*num_blocks
        self.free: OrderedDict[int,None] = OrderedDict((i,None) for i in range(1,num_blocks))
        self.hash_to_block: dict[int,int] = {}

    @property
    def num_free(self):
        return len(self.free)

    def _update_hashes(self,req):
        bs = self.block_size
        while len(req.block_hashes) < req.num_tokens//bs:
            i = len(req.block_hashes)
            parent = req.block_hashes[-1] if req.block_hashes else None
            req.block_hashes.append(
                hash(
                    (parent,tuple(req.token_ids[i*bs: (i+1)*bs]))
                )
            )

    def find_cached_prefix(self,req):
        if not self.enable_caching:
            return []
        self._update_hashes(req)
        max_blocks = (req.num_tokens-1)//self.block_size
        hits = []
        for h in req.block_hashes[:max_blocks]:
            b = self.hash_to_block.get(h)
            if b is None:
                break
            hits.append(b)
        return hits

    def allocate(self, req, num_new_tokens, cached=()):

        total = (
            req.num_computed_tokens
            + len(cached)*self.block_size
            + num_new_tokens
        )

        total_needed_blocks = -(-total//self.block_size)
        need = total_needed_blocks - len(req.block_ids) - len(cached)
        reclaim = sum(
            1 for b in cached if self.ref_cnt[b] == 0
        )
        if need + reclaim > self.num_free:
            return False

        for b in cached:
            if self.ref_cnt[b] == 0:
                del self.free[b]
            self.ref_cnt[b] += 1
            req.block_ids.append(b)

        for x in range(max(need,0)):
            b, _ = self.free.popitem(last=False)
            if self.block_hash[b] is not None:
                self.hash_to_block.pop(self.block_hash[b],None) #type: ignore
                self.block_hash[b] = None
            self.ref_cnt[b] = 1
            req.block_ids.append(b)

        self._register_full_blocks(req, total) # type: ignore
        return True


    def _register_full_blocks(self,req,num_tokens):
        if not self.enable_caching:
            return
        self._update_hashes(req)

        n = min(num_tokens//self.block_size, len(req.block_ids), len(req.block_hashes))
        for i in range(n):
            b,h = req.block_ids[i], req.block_hashes[i]
            if self.block_hash[b] is None:
                self.block_hash[b] = h
                self.hash_to_block.setdefault(h,b)

    def free_request(self, req):
        for b in reversed(req.block_ids):
            self.ref_cnt[b] -= 1
            if self.ref_cnt[b] == 0:
                self.free[b] = None
        req.block_ids = []
        
@dataclass
class ScheduledRequest:
    req: Request
    num_computed: int
    num_new: int

    @property
    def completes_prompt(self):
        """
        Returns True if this request reqches the end or last chunk of prefil 
        else false
        """
        return self.num_computed + self.num_new >= self.req.num_tokens


class Scheduler:

    def __init__(self, cfg, kv):
        self.cfg = cfg
        self.kv = kv
        self.waiting = deque()
        self.running = []

    def add(self, req):
        self.waiting.append(req)

    def has_work(self):
        return bool(self.waiting or self.running)

    def schedule(self):
        budget = self.cfg.max_num_batched_tokens
        plan = {} # mapping from req_id to number of tokens computed
        preempted = False
        i = 0
        while i < len(self.running) and budget>0:
            req = self.running[i]
            n = min(req.num_tokens-req.num_computed_tokens, budget)
            if n <= 0:
                i += 1
                continue
            while not self.kv.allocate(req,n):
                if not self.running:
                    break
                victim = self.running.pop()
                self.kv.free_request(victim)
                victim.num_computed_tokens = 0 #If get lucky then reclaim cached tokens
                victim.was_preempted = True
                self.waiting.append(victim)
                budget += plan.pop(victim.request_id,0)
                preempted = True
                if victim is req:
                    break
            if req not in self.running:
                break
            plan[req.request_id] = n
            budget -= n
            i += 1
            
        while (not preempted and self.waiting and budget > 0 and len(self.running) < self.cfg.max_num_seqs):
            req = self.waiting[0]
            cached = self.kv.find_cached_prefix(req)
            n = min(req.num_tokens-len(cached)*self.cfg.block_size,budget)
            if not self.kv.allocate(req,n,cached):
                break
            self.waiting.popleft()
            req.num_computed_tokens = len(cached)*self.cfg.block_size
            req.num_cached_tokens = max(req.num_computed_tokens,req.num_cached_tokens)
            self.running.append(req)
            plan[req.request_id] = n
            budget -= n
        
        batch = []
        for req in self.running:
            if req.request_id in plan:
                batch.append(
                    ScheduledRequest(
                        req,req.num_computed_tokens, plan[req.request_id]
                    )
                )
                req.num_computed_tokens += plan[req.request_id]
        return batch

    def finish(self, req: Request, reason: str):
        req.finished, req.finish_reason = True, reason
        if req in self.running:
            self.running.remove(req)
        elif req in self.waiting:
            self.waiting.remove(req)
        self.kv.free_request(req)


@dataclass
class AttnMetadata:
    slot_mapping: torch.Tensor
    query_start_loc: torch.Tensor
    cu_seqlens_k: torch.Tensor
    block_table: torch.Tensor
    num_seqs: int
    max_query_len: int
    max_seq_lens: int
    query_start_loc_cpu: list[int]
    seq_lens_loc_cpu: list[int]


def torch_ref_attention(
        q,        # Tokens * Num Head * Head Dimension
        k_cache,  # [n_pages * batch_size * num of attention heads * Head Dimension]
        v_cache,  
        meta,     #  query_start_loc, query_end_loc
        scale     # 1/sqrt(D)
):
    out = torch.empty_like(q)
    # H = num query heads
    # Hkv = kv heads
    # bs = batch size
    H, Hkv, bs = q.shape[1], k_cache.shape[2], k_cache.shape[1]
    # qsl[:], qsl[i+1]: query slice
    # seq_lens[i] = full context length
    qsl, seq_lens = meta.query_start_loc_cpu, meta.seq_lens_loc_cpu
    bs = int(bs)

    for i in range(meta.num_seqs):
        s, e, kv_len = int(qsl[i]), int(qsl[i+1]), int(seq_lens[i])
        q_len = e-s
        blocks = meta.block_table[i,:-(-kv_len//bs)].long()
        k = k_cache[blocks].flatten(0,1)[:kv_len]
        v = v_cache[blocks].flatten(0,1)[:kv_len]

        k = k.transpose(0,1).repeat_interleave(H//Hkv,0)
        v = v.transpose(0,1).repeat_interleave(H//Hkv,0)

        q_pos = torch.arange(kv_len-q_len,kv_len,device=q.device)
        mask = torch.arange(kv_len, device=q.device)[None,:] <= q_pos[:,None]

        o = F.scaled_dot_product_attention(
            q[s:e].transpose(0,1),k,v,attn_mask=mask,scale=scale
        )
        out[s:e] = o.transpose(0,1)
    return out


def flash_attention(q,k_cache, v_cache, meta, scale):
    return flash_attn_varlen_func(
        q, k_cache, v_cache,
        cu_seqlens_q=meta.query_start_loc, cu_seqlens_k=meta.cu_seqlens_k,
        max_seqlen_q=meta.max_query_len, max_seqlen_k=meta.max_seq_lens,
        softmax_scale=scale, causal=True, block_table=meta.block_table
    )

def kv_cache_demo():
    B = 4
    mgr = KVcacheManager(num_blocks=8, block_size=B, enable_caching=True)

    def cached_pages():
        return [b for b, h in enumerate(mgr.block_hash) if h is not None]

    def dump(label, *reqs):
        print(f"\n=== {label} ===")
        print(f"  free (LRU front): {list(mgr.free)}")
        print(f"  ref_cnt:          {mgr.ref_cnt}")
        print(f"  hashed pages:     {cached_pages()}")
        for r in reqs:
            print(f"  {r.request_id}: {r.num_tokens} tok, computed={r.num_computed_tokens}, "
                  f"pages={r.block_ids}, hashes={len(r.block_hashes)}")

    dump("fresh (page 0 reserved)")

    # 1. chunked prefill
    a = Request("A", [10, 11, 12, 13, 14, 15], SamplingParams(max_tokens=4))
    print("\nA: 6-token prompt, budget 4. admit -> lookup once.")
    print("  hits", mgr.find_cached_prefix(a), mgr.allocate(a, 4))
    a.num_computed_tokens = 4
    dump("A chunk 1, page 1 full, hashed", a)

    print("\nA still live: rest of prompt. no lookup.")
    print("  allocate +2", mgr.allocate(a, 2))
    a.num_computed_tokens = 6
    dump("A prompt done, page 2 half full, not hashed", a)

    # 2. decode
    print("\nA decodes two tokens into the slots in page 2.")
    for t in (16, 17):
        a.token_ids.append(t)
        mgr.allocate(a, 1)
        a.num_computed_tokens += 1
    dump("A = 8 tokens, page 2 now hashed", a)

    # 3. B shares first block only
    b = Request("B", [10, 11, 12, 13, 77, 88], SamplingParams(max_tokens=4))
    hits = mgr.find_cached_prefix(b)
    print("\nB admit: same first 4 tokens.")
    print("  hits", hits, mgr.allocate(b, 2, cached=hits))
    b.num_computed_tokens = len(hits) * B + 2
    dump("B attached page 1, new page for 77,88", a, b)
    print(f"  page {hits[0]} ref_cnt={mgr.ref_cnt[hits[0]]} (A and B)")

    # 4. why max_blocks uses num_tokens-1
    c = Request("C", a.token_ids[:8], SamplingParams(max_tokens=4))
    print("\nC admit: exactly A's 8 tokens (2 full hashed blocks).")
    print("  hits", mgr.find_cached_prefix(c), ", one block, not two.")
    print("  (num_tokens-1)//B leaves one token to run; cache has K/V, not logits.")

    # 5. free A
    print("\nA finishes. tail page freed first.")
    mgr.free_request(a)
    dump("A gone, page 2 free but still hashed; page 1 held by B", b)

    # 6. eviction
    d = Request("D", list(range(200, 220)), SamplingParams(max_tokens=4))
    h2 = a.block_hashes[1]
    print("\nD needs 5 pages; free =", list(mgr.free))
    print("  A's 2nd block lives on page", mgr.hash_to_block.get(h2), "(front of free)")
    print("  allocate D +20", mgr.allocate(d, 20))
    d.num_computed_tokens = 20
    dump("D took every free page", b, d)
    print("  A's 2nd block now at", mgr.hash_to_block.get(h2), "(evicted with page 2)")
    print("  page 1 lives: B still holds it.")

    # 7. OOM on pages
    e = Request("E", [1, 2, 3, 4], SamplingParams(max_tokens=4))
    print("\nE: no free pages.")
    print("  allocate E +4", mgr.allocate(e, 4), ", no mutation")

def attention_demo():

    if not torch.cuda.is_available():
        print("attn-demo requires CUDA")
        return
    if not FLASH_ATTN_AVAILABLE:
        print("attn-demo compares against FlashAttention, which is not installed")
        return

    torch.manual_seed(0)

    dev, dt = "cuda", torch.bfloat16
    H, Hkv, D = 8, 2, 64 # 8 query heads sharing 2 KV heads (GQA)
    PAGE = 256 # upstream flash-attn: pages of 256 tokens
    scale = D ** -0.5

    # what each request contributes to this step
    spec = [("A  decode", 1, 600), ("B  fresh prompt", 5, 0), ("C  prefill chunk", 4, 300)]

    # set up metadata
    seq_lens = [q + c for _, q, c in spec]
    n_pages = [-(-s // PAGE) for s in seq_lens]
    num_blocks = 1 + sum(n_pages)         # page 0 is the null page, never used

    # randomly scatter the pages and build the block table
    perm = (torch.randperm(num_blocks - 1) + 1).tolist()
    kv = torch.zeros(2, num_blocks, PAGE, Hkv, D, device=dev, dtype=dt)
    k_cache, v_cache = kv[0], kv[1]

    block_table = torch.zeros(len(spec), max(n_pages), dtype=torch.int32)
    q_rows, k_new, v_new, slots, taken = [], [], [], [], 0
    for i, ((_, q_len, ctx), np_) in enumerate(zip(spec, n_pages)):

        # grab the pages for this specific page
        pages = perm[taken:taken + np_]

        # iterate number of pages used up
        taken += np_

        # assign the block table (padded to max blocks)
        block_table[i, :np_] = torch.tensor(pages, dtype=torch.int32)
        slot = lambda t: pages[t // PAGE] * PAGE + t % PAGE

        # Context tokens are already in the cache from earlier steps.
        # lets just fill it with random stuff as an example
        for t in range(ctx):
            k_cache.view(-1, Hkv, D)[slot(t)] = torch.randn(Hkv, D, device=dev, dtype=dt)
            v_cache.view(-1, Hkv, D)[slot(t)] = torch.randn(Hkv, D, device=dev, dtype=dt)

        # This step's tokens: the model would write these, then attend.
        q_rows.append(torch.randn(q_len, H, D, device=dev, dtype=dt))
        k_new.append(torch.randn(q_len, Hkv, D, device=dev, dtype=dt))
        v_new.append(torch.randn(q_len, Hkv, D, device=dev, dtype=dt))
        slots += [slot(t) for t in range(ctx, ctx + q_len)]

    # queries concatenated to [T, H, D]
    q = torch.cat(q_rows)

    # store our slot mapping (which global index does each token go to)
    slot_mapping = torch.tensor(slots, device=dev)

    # build the query starts ([0 1 6 10])
    qsl = [0]
    for _, q_len, _ in spec:
        qsl.append(qsl[-1] + q_len)

    # build our kv lens [0, 601, 606, 910]
    cu_k = [0]
    for s_ in seq_lens:
        cu_k.append(cu_k[-1] + s_)
    
    meta = AttnMetadata(
        slot_mapping=slot_mapping,
        query_start_loc=torch.tensor(qsl, dtype=torch.int32, device=dev),
        cu_seqlens_k=torch.tensor(cu_k, dtype=torch.int32, device=dev),
        block_table=block_table.to(dev),
        num_seqs=len(spec), max_query_len=max(q for _, q, _ in spec),
        max_seq_lens=max(seq_lens), query_start_loc_cpu=qsl, seq_lens_loc_cpu=seq_lens
        )

    print("One step, three requests, one flat batch of", q.shape[0], "tokens\n")
    print(f"  {'request':18} {'q_len':>6} {'ctx':>5} {'seq_len':>8}  pages (scattered)")
    for i, (label, q_len, ctx) in enumerate(spec):
        pages = block_table[i, :n_pages[i]].tolist()
        print(f"  {label:18} {q_len:>6} {ctx:>5} {seq_lens[i]:>8}  {pages}")
    print(f"\n  query_start_loc {qsl}   (request i = rows qsl[i]:qsl[i+1])")
    print(f"  cu_seqlens_k    {cu_k}   (prefix sum of seq_lens)")
    print(f"  slot_mapping    {slots[:6]}{' ...' if len(slots) > 6 else ''}")

    # The layer writes this step's K/V into the pages, then attends.
    k_cache.view(-1, Hkv, D).index_copy_(0, slot_mapping, torch.cat(k_new))
    v_cache.view(-1, Hkv, D).index_copy_(0, slot_mapping, torch.cat(v_new))

    out_ref = torch_ref_attention(q, k_cache, v_cache, meta, scale)
    out_fa = flash_attention(q, k_cache, v_cache, meta, scale)

    same = torch.allclose(out_ref.float(), out_fa.float(), atol=2e-2, rtol=2e-2)
    print("Matches:", same)

ATTENTION_BACKENDS = {"flash_attn": flash_attention, "torch": torch_ref_attention}
if TRITON_KERNELS_AVAILABLE and hasattr(tk, "triton_attention"):
    ATTENTION_BACKENDS["triton"] = tk.triton_attention
ATTN_META: AttnMetadata | None = None
ATTN_FN = flash_attention


class RMSNorm(nn.Module):
    """
    Example = [1,2,3]
    Step 1 : Compute Square = [1,4,9]
    Step 2 : Compute Mean = 4.667
    Step 3 : Compute 1/sqrt(4.667) = 0.463
    Step 4 : Multiply with initial = [1,2,3]*0.463 = [0.463,0.926,1.389]
    Step 5 : Multiply with weights (Parameter) 
    Layer Norm = Center + Scale
    RMSNorm = Scale Only (less operations and works better for Large Language Models)
    """
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        return (xf*torch.rsqrt(xf.pow(2).mean(-1,keepdim=True) + self.eps)*self.weight.float()).to(x.dtype)

def rotary(x,cos,sin):
    x1, x2 = x.float().chunk(2, dim=-1)
    cos, sin = cos[:,None], sin[:,None]
    return torch.cat([x1*cos-x2*sin,x2*cos+x1*sin],-1).to(x.dtype)

class Attention(nn.Module):
    """
    Group Query Attention
    """
    def __init__(self, cfg, layer_idx: int):
        super().__init__()
        self.H = cfg.num_attention_heads
        self.Hkv = cfg.num_key_value_heads
        # Qwen3 stores head_dim explicitly (e.g. 128 while hidden_size/heads = 80)
        self.D = getattr(cfg, "head_dim", None) or cfg.hidden_size//self.H

        qkv_bias = getattr(cfg, "attention_bias", False) or cfg.model_type=="qwen2"
        self.q_proj = nn.Linear(cfg.hidden_size, self.H*self.D,bias = qkv_bias)
        self.k_proj = nn.Linear(cfg.hidden_size,self.Hkv*self.D,bias = qkv_bias)
        self.v_proj = nn.Linear(cfg.hidden_size,self.Hkv*self.D, bias = qkv_bias)
        self.o_proj = nn.Linear(self.H*self.D, cfg.hidden_size,bias=False)

        self.qk_norm = cfg.model_type == "qwen3"
        if self.qk_norm:
            self.q_norm = RMSNorm(self.D, cfg.rms_norm_eps)
            self.k_norm = RMSNorm(self.D, cfg.rms_norm_eps)

        self.layer_idx = layer_idx
        self.kv_cache: torch.Tensor | None = None # [2,num_blocks,block_size,Hkv,D]

    def forward(self, x, cos, sin):
        T = x.shape[0]
        q = self.q_proj(x).view(T,self.H, self.D)
        k = self.k_proj(x).view(T,self.Hkv,self.D)
        v = self.v_proj(x).view(T,self.Hkv,self.D)

        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        q, k = rotary(q, cos=cos, sin=sin), rotary(k, cos=cos, sin=sin)

        meta = ATTN_META
        if meta is None:
            return self.o_proj(q.reshape(T,-1)*0)
        k_cache, v_cache = self.kv_cache[0], self.kv_cache[1] #type: ignore
        n = meta.slot_mapping.shape[0]
        k_cache.view(-1,self.Hkv, self.D).index_copy_(0,meta.slot_mapping,k[:n])
        v_cache.view(-1,self.Hkv,self.D).index_copy_(0,meta.slot_mapping,v[:n])
        out = ATTN_FN(q[:n], k_cache, v_cache, meta, self.D**-0.5)
        return self.o_proj(out.reshape(n,-1))

class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

class DecoderLayer(nn.Module):
    def __init__(self, cfg, i):
        super().__init__()
        self.self_attn = Attention(cfg, i)
        self.mlp = MLP(cfg)
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def forward(self, x, cos, sin):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin)
        return x + self.mlp(self.post_attention_layernorm(x))


class Model(nn.Module):
    def __init__(self, cfg, max_position: int):
        super().__init__()

        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)

        self.layers = nn.ModuleList(DecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.tie = getattr(cfg, "tie_word_embeddings", False)

        if not self.tie:
            self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

        # RoPE table indexed by absolute position
        rope = getattr(cfg, "rope_parameters", None) or getattr(cfg, "rope_scaling", None) or {}
        assert rope.get("rope_type", rope.get("type", "default")) == "default", \
            "only plain RoPE is supported"
        
        theta = getattr(cfg, "rope_theta", None) or rope.get("rope_theta", 10000.0)
        D = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads

        inv_freq = 1.0 / theta ** (torch.arange(0, D, 2, dtype=torch.float64) / D)
        freqs = torch.outer(torch.arange(max_position, dtype=torch.float64), inv_freq)
        self.register_buffer("cos", freqs.cos().float(), persistent=False)
        self.register_buffer("sin", freqs.sin().float(), persistent=False)

    def forward(self, input_ids, positions):
        cos, sin = self.cos[positions], self.sin[positions]
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x, cos, sin)
        return self.norm(x)

    def logits(self, hidden):
        w = self.embed_tokens.weight if self.tie else self.lm_head.weight
        return (hidden @ w.t()).float()


def load_model(name: str, dtype, max_position: int):
    """quick helper method to load weights into our model"""
    path = name if os.path.isdir(name) else snapshot_download(
        name, allow_patterns=["*.json", "*.safetensors", "tokenizer*", "*.txt",
                              "*.jinja", "*.model"])
    cfg = AutoConfig.from_pretrained(path)
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with torch.device("cuda"):
            model = Model(cfg, max_position)
    finally:
        torch.set_default_dtype(prev_dtype)
    params = dict(model.named_parameters())
    with torch.no_grad():
        for f in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
            with safe_open(f, "pt", device="cuda") as fh:
                for key in fh.keys():
                    name_ = key.removeprefix("model.")
                    if name_ in params:
                        params[name_].copy_(fh.get_tensor(key))
    return model.eval()

def sample(logits,params):
    greedy = logits.argmax(dim=-1)
    if all(p.temperature ==0 for p in params):
        return greedy.tolist()
    dev = logits.device
    temp = torch.tensor([p.temperature or 1.0 for p in params], device=dev)
    logits = logits/temp[:,None] # B*V/B*1
    V = logits.shape[-1]
    top_k = torch.tensor([p.top_k if p.top_k>0 else V for p in params],device=dev)
    top_p = torch.tensor([p.top_p for p in params],device=dev)
    sorted_logits, idx = logits.sort(-1,descending=True)
    ranks = torch.arange(V,device=dev)[None,:]
    probs = sorted_logits.softmax(dim=-1)
    drop = (ranks>=top_k[:,None]) | (probs.cumsum(-1)-probs > top_p[:,None])
    sorted_logits = sorted_logits.masked_fill(drop,float("-inf"))
    probs = torch.empty_like(logits).scatter_(-1, idx, sorted_logits).softmax(-1)
    # Gumbel-max: argmax(log p + Gumbel(0,1)) ~ Categorical(p).
    # G = -log Exp(1), so argmax(p / Exp(1)) is the same thing.
    gumbel = -torch.empty_like(probs).exponential_().log()
    sampled = (probs.log() + gumbel).argmax(-1)

    # if we wanted some samples to be greedy decode we replace that here
    is_greedy = torch.tensor([p.temperature == 0 for p in params], device=dev)
    
    return torch.where(is_greedy, greedy, sampled).tolist()


@dataclass
class PackedBatch:
    """One step's inputs as plain host data (see ModelRunner._pack)"""
    ids: list[int]           # [T] token ids, all requests packed
    pos: list[int]           # [T] absolute positions
    slots: list[int]         # [T] KV cache slot each new token is written to
    qsl: list[int]           # [B+1] query start offsets
    seq_lens: list[int]      # [B] kv_len per request after this step
    bt: np.ndarray           # [B, max_blocks] block table
    logit_rows: list[int]    # rows of the output we sample from
    max_query_len: int
    fill_rows: list[int]     # input rows holding a placeholder token (see Request.pending) ...
    fill_src: list[int]      # ... and where its real id sits in prev_tokens


class ModelRunner:
    """
    Make the schedulers decisions into GPU tensors and run the model
    """

    def __init__(self, cfg):

        self.cfg = cfg
        torch.manual_seed(cfg.seed)

        # Memory other processes may hold on this GPU measured before we allocate anything
        # or run any forward pass 
        free, total = torch.cuda.mem_get_info()
        self.used_by_others = total - free

        t = time.time()
        self.model = load_model(cfg.model, cfg.dtype, cfg.max_model_len)
        if TP_RANK == 0:
            print(f"[tinyserve] model weights: {torch.cuda.memory_allocated() / 2**30:.2f} GiB"
                  f"{' per GPU' if TP_SIZE > 1 else ''}, loaded in {time.time() - t:.1f}s")

        # get the model config
        mc = self.model.cfg

        # MoE layers, if any. The reference expert loop syncs with the host for
        # every expert, which a CUDA graph can't record, so it runs eagerly
        self.moe = ([l.mlp for l in self.model.layers if isinstance(l.mlp, SparseMoE)]
                    if SparseMoE is not None else [])
        if self.moe and not cfg.use_triton_kernels and cfg.use_cuda_graphs:
            if TP_RANK == 0:
                warnings.warn("MoE with --no-triton-kernels uses the python expert loop, "
                              "which can't be CUDA graphed: running decode eagerly")
            cfg.use_cuda_graphs = False

        # Get metadata (per GPU: with tensor parallel these are already divided by tp)
        self.H, self.Hkv = mc.num_attention_heads, mc.num_key_value_heads
        self.D = getattr(mc, "head_dim", None) or mc.hidden_size // self.H
        self.num_layers = mc.num_hidden_layers

        global ATTN_FN, TRITON_KERNELS, TP_P2P
        ATTN_FN = ATTENTION_BACKENDS[cfg.attention_backend]
        TRITON_KERNELS = cfg.use_triton_kernels

        if TP_SIZE > 1 and cfg.p2p_all_reduce and tc is not None:
            if tc.P2PAllReduce.supported(TP_SIZE):
                TP_P2P = tc.P2PAllReduce(TP_CPU_GROUP, TP_RANK, TP_SIZE, 
                                         max_elems=cfg.max_num_batched_tokens * mc.hidden_size)
                if TP_RANK == 0:
                    print(f"[tinyserve] P2P all-reduce tuned: {TP_P2P.tuning}")
            elif TP_RANK == 0:
                warnings.warn("GPUs can't access each other's memory (no P2P), or this torch has no "
                              "symmetric memory: using NCCL all-reduce")
                
        # set max blocks per sequence (if our model supports lens upto 1024, and our
        # block size is 256, we can have at most 4 blocks)
        self.max_blocks_per_seq = -(-cfg.max_model_len // cfg.block_size)
        # Build persistent buffers for cuda graphs
        N, S = cfg.max_num_batched_tokens, cfg.max_num_seqs

        # helper method to create an input with a given shape
        z = lambda *shape, dt=torch.int32: torch.zeros(*shape, dtype=dt, device="cuda")

        # create some dummy inputs to act as our buffers
        self.input_ids, self.positions = z(N, dt=torch.int64), z(N, dt=torch.int64)
        self.slot_mapping = z(N, dt=torch.int64)
        self.query_start_loc, self.cu_seqlens_k = z(S + 1), z(S + 1)
        self.block_table = z(S, self.max_blocks_per_seq)

        # Place to store graphs: ("decode", batch size) or ("mixed", token count)
        # -> (graph, its output buffer), see capture_cuda_graphs
        self.graphs: dict[tuple[str, int], tuple[torch.cuda.CUDAGraph, torch.Tensor]] = {}

        # Last step's sampled token ids. They stay on the GPU (the next step's input
        # ids are copied from here, see _upload) and also go to pinned host memory in
        # the background, where Engine.step picks them up once they've arrived
        self.prev_tokens = z(S, dt=torch.int64)
        self.tokens_host = torch.zeros(S, dtype=torch.int64, pin_memory=True)

    @torch.inference_mode()
    def autotune_triton(self):
        """
        Triton's autotuner benchmarks every candidate config the first time a
        kernel sees a new shape key, then caches the winner. Trigger all of it
        here at startup rather than on real requests (where it would stall
        traffic for seconds) or inside a CUDA graph capture (where the graph
        would record the benchmark runs)
        """
        ### if we are using triton kernels ###
        if self.cfg.use_triton_kernels:
            # MoE first, on random routing (every layer has the same shapes, one is enough)
            if self.moe:
                tk.autotune_fused_moe(self.moe[0].w13, self.moe[0].w2, self.moe[0].top_k,
                                      self.cfg.max_num_batched_tokens)

            # run the worst case scenario to trigger autotuning 
            n = self.cfg.max_num_batched_tokens
            self.model(self.input_ids[:n], self.positions[:n])

        ### if we are using attention backend 
        if self.cfg.attention_backend == "triton":

            ### Trigger autotuning for both prefill and decode
            best = tk.autotune_prefill_attention(self.H, self.Hkv, self.D, self.cfg.block_size,
                                                 self.cfg.dtype, self.cfg.max_num_batched_tokens)
            tk.autotune_decode_attention(self.H, self.Hkv, self.D, self.cfg.block_size,
                                         self.cfg.dtype, self.cfg.max_model_len)
            
            if TP_RANK == 0:
                print(f"[tinyserve] triton attention autotuned (prefill: {best})")

        torch.cuda.synchronize()

    @torch.inference_mode()
    def allocate_kv_cache(self):
        """
        Run the largest possible batch without a cache, measure peak memory 
        create by the activations and intermediate computations and give
        the rest to KV (upto the set gpu_memory_utilization)
        """

        # Ensure our ATTN_META is just None for now
        global ATTN_META
        ATTN_META = None

        # Triton kernels autotune on first use, which allocates benchmarking
        # scratch, so get that out of the way before measuring the peak
        self.autotune_triton()

        # reset stats
        torch.cuda.reset_peak_memory_stats()

        # Measure the high-water mark of weights + activations + workspace
        # for the largest packed step we will ever run.
        n = self.cfg.max_num_batched_tokens
        h = self.model(self.input_ids[:n], self.positions[:n])

        # Logits path sized for a full decode batch (one row per seq slot).
        self.model.logits(h[: self.cfg.max_num_seqs]).float().softmax(-1)   # worst case: fp32 copies of all logits

        # drop the tensor, peak already recorded
        del h

        # total = whole GPU
        # free = unused right now
        # reserved = PyTorch caching allocator arena
        # other = bytes held by someone else (or untracked)
        peak = torch.cuda.max_memory_allocated()
        free, total = torch.cuda.mem_get_info()
        reserved = torch.cuda.memory_reserved()
        untracked = max(0, total - free - reserved - self.used_by_others)
        # Our share of the card, minus what we already use
        budget = total * self.cfg.gpu_memory_utilization - untracked - peak

        # Never allocate more than is actually free though
        budget = min(budget, free + reserved - peak)

        # Bytes for one page id across every layer:
        #   2 (K and V) * L * tokens/page * Hkv * D * element size
        elt_bytes = torch.finfo(self.cfg.dtype).bits // 8
        bytes_per_block = 2 * self.num_layers * self.cfg.block_size * self.Hkv * self.D * elt_bytes

        # Fit as many pages as the budget allows, but never more than
        # "every seq slot filled to max_model_len" plus page 0 (the null page).
        num_blocks = min(int(budget // bytes_per_block),
                         self.cfg.max_num_seqs * self.max_blocks_per_seq + 1)

        # Tensor parallel: every rank must use the same page count, since rank 0's
        # one block table addresses all of them. Free memory can differ per GPU
        # so everyone takes the smallest case
        if TP_SIZE > 1 and dist.is_available() and dist.is_initialized():
            t = torch.tensor([num_blocks], device="cuda")
            dist.all_reduce(t, op=dist.ReduceOp.MIN)
            num_blocks = int(t.item())

        # After reserving page 0, the pool must still hold one max-length sequence.
        assert (num_blocks - 1) * self.cfg.block_size >= self.cfg.max_model_len, \
            "not enough GPU memory for even one max_model_len sequence"

        # One tensor per layer: [K|V, page, offset, kv_head, dim].
        # Same page-id space in every layer, so one block_table serves all of them.
        for layer in self.model.layers:
            layer.self_attn.kv_cache = torch.zeros(
                2, num_blocks, self.cfg.block_size, self.Hkv, self.D,
                dtype=self.cfg.dtype, device="cuda")

        if TP_RANK == 0:
            print(f"[tinyserve] KV cache: {num_blocks} blocks x {self.cfg.block_size} tokens = "
                  f"{num_blocks * self.cfg.block_size:,} tokens "
                  f"({num_blocks * bytes_per_block / 2**30:.1f} GB{' per GPU' if TP_SIZE > 1 else ''})")
            # how many requests fit at once if every one used the full context
            print(f"[tinyserve] maximum concurrency for {self.cfg.max_model_len:,} tokens per request: "
                  f"{(num_blocks - 1) * self.cfg.block_size / self.cfg.max_model_len:.2f}x")
        
        return num_blocks
    

    def _prepare(self, batch, pad_to=0, for_graph=False):
        bs = self.cfg.block_size
        ids, pos, slots, logit_rows = [], [], [], []
        qsl, seq_lens = [0], []
        bt = np.zeros((max(len(batch), pad_to), self.max_blocks_per_seq),dtype=np.int32)

        for i, s in enumerate(batch):
            start, n = s.num_computed, s.num_new          # already-have-KV, this-step queries
            p = np.arange(start, start + n)               # absolute positions = q_pos
            blocks = np.asarray(s.req.block_ids)          # what are these requests block_ids

            # pack together each batch into a single stream
            ids.extend(s.req.token_ids[start:start + n])  # packed input ids
            # position embeds restart from 0 for every sample
            pos.extend(p.tolist())                        # RoPE / causal positions

            # slot = page * bs + offset, destination of index_copy_ for each new token
            slots.extend((blocks[p // bs] * bs + p % bs).tolist())

            qsl.append(qsl[-1] + n)                       # request i owns q[qsl[i]:qsl[i+1]]
            seq_lens.append(start + n)                    # kv_len after this step's write
            bt[i, : len(blocks)] = blocks                 # page-table row
            logit_rows.append(qsl[-1] - 1)                # last packed row -> sample logits here

        # Dummy decode reqeuests so T and B match the captured graph, 
        # slot 0 writes into the null page, outputs are never sampled
        # when doing graph capture, we dont pass in data, just padding
        # so all our q_len = 1 for all cases, which is the case of our
        # deocding anyway, so our graph capture will optimize the decoding 
        # cases for us
        for _ in range(len(batch), pad_to):
            ids.append(0), pos.append(0), slots.append(0)
            qsl.append(qsl[-1] + 1), seq_lens.append(1)

        T, B = len(ids), len(seq_lens)

        # persistent buffers: fixed addresses for CUDA graphs
        self.input_ids[:T].copy_(torch.tensor(ids))
        self.positions[:T].copy_(torch.tensor(pos))
        self.slot_mapping[:T].copy_(torch.tensor(slots))
        self.query_start_loc[: B + 1].copy_(torch.tensor(qsl))
        self.cu_seqlens_k[: B + 1].copy_(torch.tensor([0] + np.cumsum(seq_lens).tolist()))
        self.block_table[:B].copy_(torch.from_numpy(bt))

        # build the attn metadata
        max_seq = self.cfg.max_model_len if for_graph else max(seq_lens)

        meta = AttnMetadata(
            self.slot_mapping[:T],
            self.query_start_loc[: B + 1],
            self.cu_seqlens_k[: B + 1],
            self.block_table[:B],
            B,
            max(s.num_new for s in batch) if batch else 1,  # max_query_len
            max_seq,
            qsl, seq_lens,                                  # host copies for torch_ref
        )
        return T, meta, logit_rows

    @torch.inference_mode()
    def graph_sizes(self):
        # decode graph bucket sizes. Finegrained at bottom (1, 2, 4)
        # where small batches are common, then every 8 upto max_num_seqs, 
        # a live batch of N picks the smallest bucket >= N and pads the
        # rest with dummy 1 token requests on the null page
        sizes = [1, 2, 4] + list(range(8, self.cfg.max_num_seqs + 1, 8))
        return [s for s in sizes if s <= self.cfg.max_num_seqs]     


    @torch.inference_mode()
    def capture_cuda_graphs(self):
        """
        A CUDA graph records kernel launches, and the exact buffer
        addresses they use, not the python call. Replay is just to fire 
        that list of kernels on those buffers again. 

        When running an op though, the very first call typically has more 
        overhead (like a cuBLAS workspace for this GEMM, scratch memory
        to store operation outputs, etc...) The second call just reuses those
        though, so we always run a single dummy call for that initial allocation
        followed up by capturing the second call. 
        """
        global ATTN_META
        t = time.time()

        # One workspace pool for every graph. Separate pools would each reserve
        # their own peak activation slab, sharing means we pay about max(peaks) 
        # rather than the sum of all our peaks
        pool = torch.cuda.graph_pool_handle()

        # Largest first, the first capture allocates the worst case scenario pool
        # and smaller graphs attach to that pool instead of growing it
        for bsz in reversed(self.graph_sizes()):

            # No real requests, pad_to=bsz dummy decode rows (q_len=1, slot 0).
            # T = B = bsz is now a compile-time constant for this graph.
            # for_graph=True bakes max_seq_len = max_model_len into metadata.
            T, meta, _ = self._prepare([], pad_to=bsz, for_graph=True)
            ATTN_META = meta

            # Warm-up on the same persistent buffers the graph will use.
            # Pays every lazy workspace alloc for this (T, B, max_seqlen).
            self.model(self.input_ids[:T], self.positions[:T])

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool):
                # Recording: kernels only. input_ids / positions / ATTN_META
                # slices are captured by address. Next step we copy_ new
                # tokens into that same storage and replay.
                out = self.model(self.input_ids[:T], self.positions[:T])

            # output is the captured output buffer, replay overwrites it in place
            self.graphs[bsz] = (g, out)

        print(f"[tinyserve] captured {len(self.graphs)} decode CUDA graphs in {time.time() - t:.1f}s")        


    @torch.inference_mode()
    def run(self, batch: list[ScheduledRequest]) -> tuple[list[int], torch.Tensor]:
        global ATTN_META

        # Graphs are decode-only. q_len is always 1 and T == bucket size.
        # A prefill chunk (num_new > 1) changes T every step. we don't
        # capture a graph per (T, B) pair, so those go eager.
        is_decode = all(s.num_new == 1 for s in batch)

        # Smallest bucket that fits this batch. None if N > every captured size
        # shouldn't happen if graph_sizes covers max_num_seqs.
        size = next((s for s in self.graph_sizes() if s >= len(batch)), None)

        # if we are decode only we can use cuda graph
        if self.graphs and is_decode and size is not None:
            # Pad to the captured shape. Real rows first, dummy decode rows
            # after. Dummies write slot 0 (null page) and are not in rows.
            T, ATTN_META, rows = self._prepare(batch, pad_to=size, for_graph=True)
            graph, out = self.graphs[size]
            graph.replay()                 # one launch, no allocs, same addresses
            hidden = out                   # the buffer captured above
        else:
            T, ATTN_META, rows = self._prepare(batch)   # true T, true max(seq_lens)
            hidden = self.model(self.input_ids[:T], self.positions[:T])

        # hidden is packed [T, ...]. rows indexes the last query of each
        # real request (the token we sample). Graph padding is skipped.
        logits = self.model.logits(hidden[rows])
        return sample(logits, [s.req.params for s in batch]), logits


@dataclass
class Output:
    request_id: str
    text: str                   # full text so far
    delta: str                  # new text since the last output
    token_ids: list[int]
    finished: bool
    finish_reason: str | None
    num_prompt_tokens: int
    num_cached_tokens: int
    logprobs: list[torch.Tensor] | None = None   # [vocab] per generated token, on CPU


class Detokenizer:
    """
    Incrementally convert generated token IDs into text.

    Instead of decoding the entire output on every step (which would be
    O(n^2) over a long generation), we keep track of how much we've already
    decoded and only look at the new portion.

    We also avoid emitting a trailing U+FFFD ("�") because it can mean that
    a multi-byte UTF-8 character is incomplete and needs another token.
    """

    def __init__(self, tok):
        # The tokenizer used to convert token IDs -> text.
        self.tok = tok

        # Complete text that we've already returned to the caller.
        self.text = ""

        # Start of the token region we're currently decoding.
        self.prefix = 0

        # Number of token IDs we've already processed.
        self.read = 0

    def update(self, ids, final) -> str:
        # Decode the tokens we've already seen.
        #
        # Example:
        #   ids = [10, 20, 30, 40]
        #   prefix = 0
        #   read = 2
        #
        #   ids[prefix:read] = [10, 20]
        #
        # This gives us the text that was previously available.
        old = self.tok.decode(
            ids[self.prefix:self.read],
            skip_special_tokens=True,
        )

        # Decode everything from prefix up to the current end.
        # This lets us see what new text has appeared since the last update.
        new = self.tok.decode(
            ids[self.prefix:],
            skip_special_tokens=True,
        )

        # Don't emit anything if:
        # 1. new didn't grow on top of what we already emitted.
        #
        # OR
        #
        # 2. new ends in "�" and this isn't the final update.
        #
        # "�" can indicate an incomplete multi-byte UTF-8 character.
        # We wait for another token before emitting it.
        if not new.startswith(old) or (new.endswith("�") and not final):
            return ""

        # `old` is the text we already know about.
        # Everything after it is newly generated text.
        #
        # Example:
        #   old = "Hello"
        #   new = "Hello world"
        #   delta = " world"
        delta = new[len(old):]
        if not delta:
            return ""

        # Add the newly generated text to our complete output.
        self.text += delta

        # Move our bookkeeping forward:
        #
        # prefix becomes the old read position, and
        # read becomes the current number of tokens.
        #
        # This means the next call only needs to consider the new tokens.
        self.prefix, self.read = self.read, len(ids)

        # Return only the newly generated text.
        return delta


class Engine:
    """
    Put it all together!
    """
    def __init__(self, cfg: Config):

        self.cfg = cfg
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model)
        self.stop_ids = {self.tokenizer.eos_token_id}

        # some model could have multiple stop ids so just incase we make a list
        try:
            eos = GenerationConfig.from_pretrained(cfg.model).eos_token_id
            self.stop_ids |= set(eos if isinstance(eos, list) else [eos])
        except Exception:
            pass

        # If None is in here just remove it
        self.stop_ids.discard(None)

        # Set up the runner
        self.runner = ModelRunner(cfg)
        num_blocks = self.runner.allocate_kv_cache()
        if cfg.use_cuda_graphs:
            self.runner.capture_cuda_graphs()


        # Set up the kv cache and scheduler
        self.kv = KVcacheManager(num_blocks, cfg.block_size, cfg.enable_prefix_caching)
        self.scheduler = Scheduler(cfg, self.kv)

        # set up storage for the rest
        self.detok: dict[str, Detokenizer] = {}
        self.requests: dict[str, Request] = {}

    def add_request(self, 
                    prompt: str | list[int], 
                    params: SamplingParams,
                    request_id: str | None = None):

        # tokenize if we have to
        ids = self.tokenizer.encode(prompt) if isinstance(prompt, str) else list(prompt)

        # assert it fits
        assert 0 < len(ids) < self.cfg.max_model_len, "prompt too long"

        # unique id for request
        rid = request_id or uuid.uuid4().hex

        # save the request
        self.requests[rid] = req = Request(rid, ids, params)

        # Add to scheduler
        self.scheduler.add(req)

        # add to detokenizer
        self.detok[rid] = Detokenizer(self.tokenizer)

        return rid

    def abort(self, request_id: str) -> None:
        """Client went away: stop the request and give its KV blocks back."""
        req = self.requests.pop(request_id, None)
        if req is not None and not req.finished:
            self.scheduler.finish(req, "abort")
            self.detok.pop(request_id, None)

    def has_work(self):
        return self.scheduler.has_work() 

    def step(self):

        # Who runs this forward, and how many tokens each (phase 1+2 of schedule).
        batch = self.scheduler.schedule()

        # if nothing to do return nothing
        if not batch:
            return []

        # packed forward. tokens[i] is a sample from the last query row of batch[i]
        tokens, logits = self.runner.run(batch)

        outputs = []
        for i, (s, tok) in enumerate(zip(batch, tokens)):
            req = s.req

            # chunked prefill that stops mid-prompt, we wrote k/v for those tokens
            # but the last position is not the next output token, so we throw
            # these samples away
            if not s.completes_prompt:
                continue

            # Teacher forcing (equivalence tests). ignore the sample and
            # append a predetermined id so two engines walk the same path.
            # this is just for debugging
            forced = req.params.forced_token_ids
            if forced is not None:
                tok = forced[len(req.output_ids)] # output ids is tokens after prompt

            # get the full next token distribution  (one tensor per generated step)
            # this is also just for debugging
            if req.params.return_logprobs:
                req.logprobs.append(logits[i].log_softmax(-1).cpu())

            req.token_ids.append(tok) # grows output_ids (token_ids[prompt_len:])
            n_out = len(req.output_ids)

            # Stop conditions. finish() drops KV pages onto the free list
            # (hashes kept) and removes the request from running/waiting.
            if tok in self.stop_ids and not req.params.ignore_eos:
                self.scheduler.finish(req, "stop")
            elif n_out >= req.params.max_tokens or req.num_tokens >= self.cfg.max_model_len:
                self.scheduler.finish(req, "length")

            # incremental detokenization
            d = self.detok[req.request_id]
            delta = d.update(req.output_ids, req.finished)
            outputs.append(Output(
                req.request_id, d.text, delta, req.output_ids, req.finished,
                req.finish_reason, req.prompt_len, req.num_cached_tokens,
                req.logprobs if req.params.return_logprobs else None,
            ))
            if req.finished:
                del self.detok[req.request_id]
                del self.requests[req.request_id]

        return outputs

    def generate(self, prompts: list, params: SamplingParams | list[SamplingParams]):
        """Offline batch API, add everything, step until done."""
        params = params if isinstance(params, list) else [params] * len(prompts)
        rids = [self.add_request(p, sp) for p, sp in zip(prompts, params)]
        done: dict[str, Output] = {}
        while self.has_work():
            for o in self.step():
                if o.finished:
                    done[o.request_id] = o
        return [done[r] for r in rids]   

def build_shared_prefix(tok, alpaca, num_tokens: int, seed: int) -> str:
    """
    A long system prompt every request starts with and instruction plus few shot
    examples drawn from alpaca until we hit atleast num_tokens. This is obviously
    a little weird as it will probably mess with the final answers, but we dont
    really care about generation quality, simply throughput and this is an
    easy way to test prefix cache. 
    """
    rng = random.Random(seed + 1)
    text = ("You are a helpful assistant. Answer the user's request directly and "
            "concisely. Here are some examples of good answers:\n")
    while len(tok(text)["input_ids"]) < num_tokens:
        x = alpaca[rng.randrange(len(alpaca))]
        text += (f"\n### Request\n{x['instruction']} {x['input'] or ''}".rstrip()
                 + f"\n### Answer\n{x['output']}\n")
    return text

def load_benchmark_prompts(tok, num_prompts: int, edges: list[int], seed: int, chat: bool,
                           prefix_tokens: int = 0):
    """
    Real instructions from Alpaca + Dolly, sampled equally across length bins.

    With chat=True each instruction is wrapped in the model's chat template, so
    the model answers and stops at its end-of-turn token. Raw text has no
    natural end, the model just keeps writing until max_tokens.

    With prefix_tokens > 0 every prompt also starts with the same system
    prompt of about that many tokens. Bins are still decided by the request's
    own length, without the shared prefix.
    """

    alpaca = load_dataset("tatsu-lab/alpaca", split="train")
    dolly = load_dataset("databricks/databricks-dolly-15k", split="train")
    texts = ([x["instruction"] + (x["input"] or "") for x in alpaca]
             + [x["instruction"] + " " + (x["context"] or "") for x in dolly])
    def encode(texts, system=""):
        # tokenize with the model's own tokenizer, so lengths are in the units
        # the engines actually pay for (template tokens included)
        if chat and tok.chat_template:
            msgs = [([{"role": "system", "content": system}] if system else [])
                    + [{"role": "user", "content": t}] for t in texts]
            try:
                # Qwen3 knows this flag; Qwen2.5's template does not
                texts = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                enable_thinking=False)
            except TypeError:
                texts = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            return tok(texts, add_special_tokens=False)["input_ids"]
        return tok([system + "\n\n" + t if system else t for t in texts],
                   add_special_tokens=True)["input_ids"]

    # bin every request by its own length, then sample equally per bin
    lens = [len(p) for p in encode(texts)]
    names = ["short", "medium", "long"][:len(edges) - 1]
    by_bin = {name: [i for i, n in enumerate(lens) if lo <= n < hi]
              for name, lo, hi in zip(names, edges, edges[1:])}

    rng = random.Random(seed)
    per_bin = [num_prompts // len(names) + (i < num_prompts % len(names)) for i in range(len(names))]
    picked = []
    for name, k in zip(names, per_bin):
        assert len(by_bin[name]) >= k, f"bin {name} only has {len(by_bin[name])} prompts"
        picked += [(name, i) for i in rng.sample(by_bin[name], k)]
    rng.shuffle(picked)  
    # only now prepend the shared system prompt (if any) to the chosen requests
    system = build_shared_prefix(tok, alpaca, prefix_tokens, seed) if prefix_tokens else ""
    prompts = encode([texts[i] for _, i in picked], system)
    return [b for b, _ in picked], prompts, names 


@torch.inference_mode()
def hf_static_generate(model, tok, prompts: list[list[int]], max_tokens: int,
                       batch_size: int, stop_ids: set[int], ignore_eos: bool):
    """
    The standard method: cut the prompts into fixed batches in arrival order,
    left pad each batch to its longest prompt and call model.generate. A batch
    only finishes when its slowest row does, and the next batch cannot start
    until then, so a short request that lands next to a long one waits for it.

    Returns per-request (num_output_tokens, finish_time) plus waste counters:
        pad_prompt:  prompt slots that were padding
        pad_decode:  decode slots spent on rows that had already finished
    """
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    n_out, done_at = [0] * len(prompts), [0.0] * len(prompts)
    pad_prompt = pad_decode = 0
    t0 = time.perf_counter()

    ### loop through the prompts in fixed sized batches
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i:i + batch_size]

        # get the longest sample in this batch
        L = max(len(p) for p in chunk)

        # left pad, generation continues on the right
        ids = torch.full((len(chunk), L), pad_id, dtype=torch.long)
        mask = torch.zeros((len(chunk), L), dtype=torch.long)
        for j, p in enumerate(chunk):
            ids[j, L - len(p):] = torch.tensor(p)
            mask[j, L - len(p):] = 1

        # built in generate
        gen = model.generate(input_ids=ids.cuda(), attention_mask=mask.cuda(), do_sample=False,
                             max_new_tokens=max_tokens,
                             min_new_tokens=max_tokens if ignore_eos else 0,
                             eos_token_id=list(stop_ids), pad_token_id=pad_id)
        torch.cuda.synchronize()
        t = time.perf_counter() - t0

        # count each row's real output, up to and including its first stop
        # token (the same way the engine counts it)
        out = gen[:, L:].tolist()
        steps = len(out[0]) # total generations
        for j, row in enumerate(out):
            k = len(row) if ignore_eos else next(
                (s + 1 for s, tok_id in enumerate(row) if tok_id in stop_ids), len(row))
            n_out[i + j], done_at[i + j] = k, t
            pad_decode += steps - k
        pad_prompt += L * len(chunk) - sum(len(p) for p in chunk)

    return n_out, done_at, pad_prompt, pad_decode

def tinyserve_generate(engine: Engine, prompts: list[list[int]], max_tokens: int, ignore_eos: bool):
    """
    Same prompts, all handed to the engine up front. This is Engine.generate
    but it also records when each request finished: continuous batching lets
    a short request leave the batch (and free its pages) as soon as it is
    done, and a waiting request takes its place on the very next step.

    Also returns how many prompt tokens of each request came from the prefix
    cache instead of being computed.
    """
    params = SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=ignore_eos)
    rids = [engine.add_request(p, params) for p in prompts]
    done: dict[str, tuple[int, float, int]] = {}
    t0 = time.perf_counter()
    while engine.has_work():
        for o in engine.step():
            if o.finished:
                done[o.request_id] = (len(o.token_ids), time.perf_counter() - t0,
                                      o.num_cached_tokens)
    return ([done[r][0] for r in rids], [done[r][1] for r in rids],
            [done[r][2] for r in rids])

def benchmark(a):
    """
    Real prompts (equal per length bin), chat formatted, all starting with
    the same long system prompt, all available at t=0, greedy, stop at EOS or
    max_tokens. Every run uses the same weights, dtype, GPU, prompts and stop
    tokens. Three runs:

        HF static:                   fixed batches, padded, each batch waits
                                     for its slowest row
        tinyserve (no prefix cache): continuous batching over a paged KV
                                     cache, chunked prefill, CUDA graphs for
                                     decode; every prompt is fully computed
        tinyserve (prefix cache):    the same, but the shared system prompt is
                                     computed once and its KV pages are reused

    Each run is freed before the next one starts, so each gets the whole card.
    """
    tok = AutoTokenizer.from_pretrained(a.model)
    stop_ids = {tok.eos_token_id}

    # grab eos token (GenerationConfig is optional for some checkpoints)
    try:
        eos = GenerationConfig.from_pretrained(a.model).eos_token_id
        stop_ids |= set(eos if isinstance(eos, list) else [eos])
    except Exception:
        pass

    # dont need none its sometimes there
    stop_ids.discard(None)
    print(f"\n[bench] model: {a.model}")

    # get benchmark prompts
    edges = [int(x) for x in a.bench_bins.split(",")]
    bins, prompts, names = load_benchmark_prompts(tok, a.bench_num_prompts, edges, a.seed,
                                                  chat=not a.bench_raw,
                                                  prefix_tokens=a.bench_prefix_tokens)

    n = len(prompts)
    total_in = sum(map(len, prompts))
    print(f"[bench] {n} prompts, {total_in:,} prompt tokens, max_tokens={a.bench_max_tokens}, "
          f"{'ignore_eos' if a.ignore_eos else 'stop at EOS'}, "
          f"shared system prompt of ~{a.bench_prefix_tokens} tokens")
    for name, lo, hi in zip(names, edges, edges[1:]):
        lens = [len(p) for b, p in zip(bins, prompts) if b == name]
        print(f"  {name:6} [{lo:>4}, {hi:>4}) tokens: {len(lens):3d} prompts, "
              f"mean {sum(lens) / len(lens):6.1f} tokens (with system prompt)")

    results = {}

    # 1. the standard way
    print(f"\n[bench] HF generate, static batches of {a.bench_hf_batch_size} ...", flush=True)
    attn = "flash_attention_2" if FLASH_ATTN_AVAILABLE else "sdpa"
    try:
        hf = AutoModelForCausalLM.from_pretrained(
            a.model, dtype=torch.bfloat16, attn_implementation=attn)
    except TypeError:  # transformers < 4.56 calls it torch_dtype
        hf = AutoModelForCausalLM.from_pretrained(
            a.model, torch_dtype=torch.bfloat16, attn_implementation=attn)
    hf = hf.cuda().eval()
    hf_static_generate(hf, tok, prompts[:2], 4, 2, stop_ids, a.ignore_eos)   # warm up
    t = time.perf_counter()
    n_out, done_at, _, _ = hf_static_generate(
        hf, tok, prompts, a.bench_max_tokens, a.bench_hf_batch_size, stop_ids, a.ignore_eos)
    results["HF static"] = (time.perf_counter() - t, n_out, done_at, [0] * n)
    del hf
    gc.collect(); torch.cuda.empty_cache()

    # 2. our way, without and then with prefix caching
    for caching in (False, True):
        name = f"tinyserve ({'prefix cache' if caching else 'no prefix cache'})"
        print(f"[bench] {name} ...", flush=True)
        cfg = Config(model=a.model, attention_backend=a.attention_backend,
                     max_model_len=a.max_model_len, max_num_seqs=a.max_num_seqs,
                     max_num_batched_tokens=a.max_num_batched_tokens,
                     gpu_memory_utilization=a.gpu_memory_utilization,
                     use_cuda_graphs=not a.no_cuda_graphs,
                     enable_prefix_caching=caching)
        engine = Engine(cfg)

        # warm up on an unrelated prompt, so the shared system prompt is not
        # already sitting in the cache when the clock starts
        engine.generate([tok.encode("Warm up.")] * 2, SamplingParams(temperature=0.0, max_tokens=4))
        t = time.perf_counter()
        n_out, done_at, cached = tinyserve_generate(engine, prompts, a.bench_max_tokens,
                                                    a.ignore_eos)
        results[name] = (time.perf_counter() - t, n_out, done_at, cached)
        del engine
        gc.collect(); torch.cuda.empty_cache()
    # 3. report
    df = pd.DataFrame({
        name: {
            "wall s": wall,
            "req/s": n / wall,
            "out tok/s": sum(n_out) / wall,
            "all tok/s": (total_in + sum(n_out)) / wall,
            "p50 done s": np.percentile(done_at, 50),
            "p90 done s": np.percentile(done_at, 90),
            "cached %": 100 * sum(cached) / total_in,
        }
        for name, (wall, n_out, done_at, cached) in results.items()
    }).T
    print()
    print(df.round(2).to_string())
    return df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['serve', 'generate', 'kv-demo', 'attn-demo', 'bench'])
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--attention-backend", default="flash_attn", choices=['flash_attn', 'torch'])
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--max-num-seqs", type=int, default=128)
    ap.add_argument("--max-num-batched-tokens", type=int, default=2048)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--no-cuda-graphs", action='store_true')
    ap.add_argument("--no-prefix-caching", action='store_true')
    ap.add_argument("--bench-num-prompts", type=int, default=100)
    ap.add_argument("--bench-bins", default="1,64,512,2048",
                    help="prompt length bin edges in tokens, prompts are split equally across bins")
    ap.add_argument("--bench-max-tokens", type=int, default=512)
    ap.add_argument("--bench-hf-batch-size", type=int, default=16)
    ap.add_argument("--ignore-eos", action="store_true", help="bench every request")
    ap.add_argument("--bench-prefix-tokens", type=int, default=1024,
                    help="bench length of the system prompt")
    ap.add_argument("--bench-raw", action="store_true", help="bench use the raw instruction")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    if a.command == 'kv-demo':
        kv_cache_demo()
        return
    if a.command == 'attn-demo':
        attention_demo()
        return
    if a.command == 'bench':
        benchmark(a)
        return
    if a.command == 'serve':
        # The HTTP layer is not part of this single-file build.
        print("serve: no HTTP server in this build; use 'generate' or 'bench'")
        return

    cfg = Config(model=a.model, attention_backend=a.attention_backend,
                 max_model_len=a.max_model_len, max_num_seqs=a.max_num_seqs,
                 max_num_batched_tokens=a.max_num_batched_tokens,
                 gpu_memory_utilization=a.gpu_memory_utilization,
                 use_cuda_graphs=not a.no_cuda_graphs,
                 enable_prefix_caching=not a.no_prefix_caching)
    engine = Engine(cfg)
    out = engine.generate([a.prompt], SamplingParams(temperature=a.temperature,
                                                     max_tokens=a.max_tokens))[0]
    print(a.prompt + out.text)


if __name__ == '__main__':
    main()
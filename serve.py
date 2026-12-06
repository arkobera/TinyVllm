"""
tinyserve: a small vLLM-style inference engine in one file.

This is a simpler implementation of Paged KV Cache with prefix caching, 
continuous batching with chunked prefill, FlashAttention (or a pure torch reference), 
CUDA graphs for decoding and an OpenAI-compatible HTTP Server

Current support for Llama class models like Llama3, Qwen2/3 and Qwen3MoE
"""
import argparse
import asyncio
import atexit
import copy
import datetime
import faulthandler
import glob
import json
import os
import queue
import re
import signal
import socket
import threading
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass
import traceback
import warnings

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
import torch.nn as nn

from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoConfig
from transformers import AutoTokenizer, GenerationConfig

from fastapi import Request as HTTPRequest
from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse

try:
    from flash_attn import flash_attn_varlen_func
    FLASH_ATTN_AVAILABLE = True
except:
    FLASH_ATTN_AVAILABLE = False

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
        # if flash_attn not available dont use
        if self.attention_backend == "flash_attn" and not FLASH_ATTN_AVAILABLE:
            warnings.warn("flash attention not available, default to torch")
            self.attention_backend = "torch"

        if (self.attention_backend == "triton" or self.use_triton_kernels) and not TRITON_KERNELS_AVAILABLE:
            warnings.warn("triton kernels not available, falling back to flash_attn (or torch) and torch ops")
            if self.attention_backend == "triton":
                self.attention_backend = "flash_attn" if FLASH_ATTN_AVAILABLE else "torch"
            self.use_triton_kernels = False

        # the P2P all-reduce is one of the Triton kernels: --no-triton-kernels means NCCL
        if not self.use_triton_kernels:
            self.p2p_all_reduce = False

        # set page size as small as possible based on backend
        if self.block_size == 0:
            self.block_size = 256 if self.attention_backend == "flash_attn" else 16

        # our manually looped torch implementation cant be cuda graphed
        if self.attention_backend == "torch":
            self.use_cuda_graphs = False  # its Python loop can't be captured

        assert self.tensor_parallel_size <= torch.cuda.device_count(), \
            f"--tensor-parallel-size {self.tensor_parallel_size} but only {torch.cuda.device_count()} GPUs visible"


@dataclass
class SamplingParams:
    temperature: float = 1.0 # 0 means greedy decode
    top_p: float = 1.0
    top_k: int = -1          # -1 means off
    max_tokens: int = 64     # max tokens to gen
    ignore_eos: bool = False # normally we stop gen on eos token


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
        self.ref_cnt = [0]*block_size
        self.block_hash: list[int|None] = [None]*block_size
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

    def allocate(self, req, num_new_tokens, cached):

        total = (
            req.num_computed_tokens
            + len(cached)*self.block_size
            + num_new_tokens
        )

        toal_needed_blocks = -(-total//self.block_size)
        need = toal_needed_blocks - len(req.block_ids) - len(cached)
        reclaim = sum(
            1 for b in cached if self.ref_cnt[b] == 0
        )
        if need + reclaim > self.free:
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

        for i in range(num_tokens//self.block_size):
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
            while not self.kv.allocate(req,n):
                victim = self.running.pop()
                self.kv.free_request(victim)
                victim.num_computed_tokens = 0 #If get lucky then reclaim cached tokens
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

    def finish(self, req: Request, reson: str):
        req.finished, req.finish_reason = True, reason #type: ignore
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
    H, Hkv, bs = q.shape[1], k_cache.shape[2], k_cache[1]
    # qsl[:], qsl[i+1]: query slice
    # seq_lens[i] = full context length
    qsl, seq_lens = meta.query_start_loc_cpu, meta.seq_lens_loc_cpu

    for i in range(meta.num_seq):
        s, e, kv_len = qsl[i], qsl[i+1], seq_lens[i]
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
        q,k_cache,v_cache,
        cu_seglens_q = meta.query_start_loc, cu_seqlens_k=meta.cu_seglens_k,
        softmax_scale=scale,causal=True, block_table=meta.block_table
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
        max_seq_len=max(seq_lens), query_start_loc_cpu=qsl, seq_lens_cpu=seq_lens)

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
    x1, x2 = x.float().chunk(2, dum=-1)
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
        self.D = getattr(cfg,"heads_dim",None) or cfg.hidden_size//self.H

        qkv_bias = getattr(cfg, "attention_bias", False) or cfg.model_type=="qwen2"
        self.q_proj = nn.Linear(cfg.hidden_size, self.H*self.D,bias = qkv_bias)
        self.k_proj = nn.Linear(cfg.hidden_size,self.Hkv*self.D,bias = qkv_bias)
        self.v_proj = nn.Linear(cfg.hidden_size,self.Hkv*self.D, bias = qkv_bias)
        self.o_proj = nn.Linear(self.H*self.D, cfg.hidden_size,bias=False)

        self.qk_norm = cfg.model_type == "qwen3"
        if self.qk_norm:
            self.q_norm = RMSNorm(self.D, cfg.rms_norm_eps)
            self.k_norm = RMSNorm(self.D,cfg.res_norm_eps)

        self.layer_idx = layer_idx
        self.kv_cache: torch.Tensor | None = None # [2,num_blocks,block_size,Hkv,D]

    def forward(self, x, cos, sin):
        T = x.shape[0]
        q = self.q_proj(x).view(T,self.H, self.D)
        k = self.k_proj(x).view(T,self.Hkv,self.D)
        v = self.v_proj(x).view(T,self.Hkv,self.D)

        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        q,k = rotary(q,cos=cos,sin=sin)

        meta = ATTN_META
        if meta is None:
            return self.o_proj(q.reshape(T,-1)*0)
        k_cache, v_cache = self.kv_cache[0], self.kv_cache[1] #type: ignore
        n = meta.slot_mapping.shape[0]
        k_cache.view(-1,self.Hkv, self.D).index_copy_(0,meta.slot_mapping,k[:n])
        v_cache.view(-1,self.Hkv,self.D).index_copy_(0,meta.slot_mapping,v[:n])
        out = ATTN_FN(q[:n],k_cache=k_cache,meta,self.D**-0.5) #type: ignore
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
        assert rope.get("rope_type", "default") == "default", "only plain RoPE in this tutorial"
        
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
        name, allow_patterns=["*.json", "*.safetensors", "tokenizer*", "*.txt"])
    cfg = AutoConfig.from_pretrained(path)
    torch.set_default_dtype(dtype)
    with torch.device("cuda"):
        model = Model(cfg, max_position)
    torch.set_default_dtype(torch.float32)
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
    greedy = logits.argmax(axis=-1)
    if all(p.temperature ==0 for p in params):
        return greedy.tolist()
    dev = logits.device()
    temp = torch.tensor([p.temperature or 1.0 for p in params], device=dev)
    logits = logits/temp[:,None] # B*V/B*1
    V = logits.shape[-1]
    top_k = torch.tensor([p.top_k if p.top_k>0 else V for p in params],device=dev)
    top_p = torch.tensor([p.top_p for p in params],device=dev)
    sorted_logits, idx = logits.sort(-1,descending=True)
    ranks = torch.arange(V,device=dev)[None,:]
    probs = sorted_logits.softmax(axis=-1)
    drop = (ranks>=top_k[:,None]) | (probs.cumsum(-1)-probs > top_p[:,None])
    sorted_logits = sorted_logits.masked_fill(drop,float("inf"))
    probs = torch.empty_like(logits).scatter_(-1, idx, sorted_logits).softmax(-1)
    # Gumbel-max: argmax(log p + Gumbel(0,1)) ~ Categorical(p).
    # G = -log Exp(1), so argmax(p / Exp(1)) is the same thing.
    gumbel = -torch.empty_like(probs).exponential_().log()
    sampled = (probs.log() + gumbel).argmax(-1)

    # if we wanted some samples to be greedy decode we replace that here
    is_greedy = torch.tensor([p.temperature == 0 for p in params], device=dev)
    
    return torch.where(is_greedy, greedy, sampled).tolist()
    
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('command',choices=['serve','generate','kv-demo','attn-demo','bench'])
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--port",type=int,default=8000)
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--max-tokens",type=int,default=64)
    ap.add_argument("--temperature",type=float,default=0.0)
    ap.add_argument("--attention-backend",default="flash-attn",choices=['flash_attn','torch'])
    ap.add_argument("--max-model-len",type=int,default=8192)
    ap.add_argument("--max-num-seqs",type=int,default=128)
    ap.add_argument("--max-num-batched_tokens",type=int,default=2048)
    ap.add_argument("-gpu-memory-utilization",type=float,default=0.85)
    ap.add_argument("--no-cuda-graphs",action='store true')
    ap.add_argument("--no-prefix-caching",action='store true')
    ap.add_argument("--bench-num-prompts",type=int,default=100)
    ap.add_argument("--bench-bins",default="1,64,512,2048",help="prompt length bin edges in tokens, prompts are split equally across bins")
    ap.add_argument("--bench-max-tokens",type=int,default=512)
    ap.add_argument("--bench-hf-batch-size",type=int,default=16)
    ap.add_argument("--ignore-eos",action="store true",help="bench every request")
    ap.add_argument("--bench-prefix-tokens",type=int,default=1024,help="bench length of the system prompt")
    ap.add_argument("--bench-raw",action="store true",help="bench use the raw instruction")
    ap.add_argument("--seed",type=int,default=0)
    a = ap.parse_args()
    if a.command == 'kv-demo':
        kv_cache_demo()
        return
    if a.command == 'attn-demo':
        attention_demo()
        return

if __name__ == '__main__':
    main()
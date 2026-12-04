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


ATTENTION_BACKENDS = {"flash_attn": flash_attention, "torch": torch_ref_attention}
ATTN_META: AttnMetadata | None = None
ATTN_FN = flash_attention
    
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

if __name__ == '__main__':
    main()
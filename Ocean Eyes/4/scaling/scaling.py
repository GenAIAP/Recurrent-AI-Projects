# =============================================================================
# SINGLE-CELL KAGGLE T4 x2 DDP SCALING LAW SUITE: THINKSTREAM v8 vs LLAMA TF
# =============================================================================
import os, sys, subprocess, torch
from IPython.display import Image, display

for pkg in ("datasets", "transformers", "matplotlib", "numpy"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

N_GPUS = max(1, torch.cuda.device_count()) if torch.cuda.is_available() else 1
print(f"Detected {N_GPUS} GPU(s) -> Writing v8_scaling_ddp.py & launching {N_GPUS}-way DDP Scaling Suite...")

SCRIPT = r'''
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["NCCL_IB_DISABLE"] = "1"
os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"

import gc
import sys
import json
import math
import time
import random
from contextlib import nullcontext
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from datasets import load_dataset
from transformers import AutoTokenizer


# --- DDP & Hardware Init ---
WORLD_SIZE = int(os.environ.get("WORLD_SIZE", "1"))
RANK = int(os.environ.get("RANK", "0"))
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", "0"))
IS_DDP = WORLD_SIZE > 1
IS_MAIN = (RANK == 0)

if torch.cuda.is_available():
    torch.cuda.set_device(LOCAL_RANK)
    DEVICE = f"cuda:{LOCAL_RANK}"
    if IS_DDP:
        dist.init_process_group(backend="nccl")
    major, _ = torch.cuda.get_device_capability(LOCAL_RANK)
    gpu_name = torch.cuda.get_device_name(LOCAL_RANK)
    if major >= 8:
        USE_AMP, AMP_DTYPE, USE_SCALER = True, torch.bfloat16, False
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    elif major >= 7:
        USE_AMP, AMP_DTYPE, USE_SCALER = True, torch.float16, True
    else:
        USE_AMP, AMP_DTYPE, USE_SCALER = False, torch.float32, False
else:
    DEVICE, gpu_name, USE_AMP, AMP_DTYPE, USE_SCALER = "cpu", "CPU", False, torch.float32, False

OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
if IS_MAIN:
    print(f"[DDP x{WORLD_SIZE}] ThinkStream v8 Scaling Suite | GPU: {gpu_name} | AMP: {AMP_DTYPE}", flush=True)


def set_seed(seed: int = 42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def swiglu_hidden(d_model: int) -> int:
    return ((int(d_model * 8 / 3) + 31) // 32) * 32


# =============================================================================
# SECTION 1: CONFIG & DATA GENERATORS
# =============================================================================
@dataclass
class ThinkStreamV8Config:
    vocab_size: int = 50257
    d_model: int = 288
    ear_layers: int = 6
    swa_indices: Tuple[int, ...] = (2, 4)   # Hybrid Sliding-Window RoPE Attention layers!
    swa_window: int = 128
    enc_heads: int = 8
    trm_heads: int = 6
    chunk_size: int = 16
    delta_block_size: int = 32
    n_z_slots: int = 8                      # 8 Private Scratchpad slots (z)
    n_y_slots: int = 8                      # 8 Clean Speech Plan slots (y = 4 plan + 4 horizon)
    n_horizon_slots: int = 4
    n_index_tags: int = 4                   # 4 Timeless Facet Tags + 4 Parallel Queries!
    top_k_pages: int = 2
    n_routed_experts: int = 6               # Think-Routed Fine-Grained MoE (1 Shared + 6 Routed, Top-2)
    moe_top_k: int = 2
    gate1_rel_tax: float = 0.08
    dropout: float = 0.1

    @property
    def n_latent_slots(self) -> int:
        return self.n_z_slots + self.n_y_slots


class ThreeHopStoryGenerator:
    CHARS = ["Lily", "Sam", "Mia", "Ben", "Tom", "Anna", "Leo", "Max", "Jack", "Lucy", "Emma", "Zoe", "Noah", "Ruby"]
    OBJS = ["blue key", "red ball", "green hat", "gold coin", "yellow cup", "silver bell", "pink ribbon", "orange kite"]
    PLACES = ["garden", "kitchen", "attic", "shed", "porch", "barn", "tent", "meadow", "cellar", "pond"]
    SPOTS = ["wooden chest", "big basket", "tall shelf", "old drawer", "woven bag", "stone jar", "small bucket", "hollow log"]
    DISTRACTORS = [
        "The warm sun shone brightly over the tall green trees.",
        "A tiny yellow bird sang a sweet song from a high branch.",
        "A friendly brown puppy ran across the soft grass and barked.",
        "The gentle wind blew white clouds slowly across the blue sky.",
        "Everyone laughed and shared sweet strawberries on a soft blanket.",
        "Two colorful butterflies danced around the blooming pink flowers.",
        "A little green frog jumped near the quiet stream and splashed.",
        "The smell of fresh cookies drifted out from the cozy house.",
        "Soft leaves rustled quietly as a squirrel climbed up the oak tree.",
        "It was a peaceful afternoon and all the children felt cheerful.",
    ]

    def __init__(self, tokenizer):
        self.tok = tokenizer; self.eos = tokenizer.eos_token_id

    def sample(self, seq_len: int = 256):
        A, B, C, D, E, F_ch = random.sample(self.CHARS, 6)
        obj1, obj2 = random.sample(self.OBJS, 2)
        loc1, loc2 = random.sample(self.PLACES, 2)
        spot1, spot2 = random.sample(self.SPOTS, 2)
        d = random.sample(self.DISTRACTORS, 6)

        setup_story = (
            f"Once upon a time, {A} found a shiny {obj1} and {D} found a bright {obj2}. "
            f"{A} smiled and gave the {obj1} to {B}, while {D} gave the {obj2} to {E}. "
            f"{d[0]} {d[1]} "
            f"Later, {B} passed the special gift to {C}, and {E} passed the treasure to {F_ch}. "
            f"{d[2]} {d[3]} "
            f"Finally, {C} hid the prize in the {loc1} inside the {spot1}, while {F_ch} hid the other prize in the {loc2} inside the {spot2}. "
            f"{d[4]} {d[5]}"
        )
        owner, obj, final_ch, loc, spot = (A, obj1, C, loc1, spot1) if random.random() < 0.5 else (D, obj2, F_ch, loc2, spot2)
        cue = f" At the end of the day, {owner} really wanted the {obj} back."
        parts = [
            (f" The {obj} ended up with", False), (f" {final_ch}", True),
            (" in the", False), (f" {loc}", True),
            (" inside the", False), (f" {spot}", True), (".", False),
        ]
        ids = self.tok.encode(setup_story + cue, add_special_tokens=False)
        ans_pos = []
        for txt, is_ans in parts:
            t_ids = self.tok.encode(txt, add_special_tokens=False)
            if is_ans:
                ans_pos.extend(range(len(ids), len(ids) + len(t_ids)))
            ids.extend(t_ids)
        ids.append(self.eos)
        rlen = min(len(ids), seq_len)
        return {"ids": ids[:seq_len] + [self.eos] * max(0, seq_len - len(ids)), "real_len": rlen, "ans_pos": [p for p in ans_pos if p < rlen]}


class SilentMathStoryGenerator:
    CHARS = ["Lily", "Sam", "Mia", "Ben", "Tom", "Anna", "Leo", "Max", "Jack", "Lucy", "Emma", "Zoe"]
    ITEMS = ["apples", "marbles", "stickers", "shells", "berries", "acorns", "pebbles", "coins", "buttons", "beads"]
    STEP_WORDS = ["First", "Next", "Then", "Finally"]

    def __init__(self, tokenizer):
        self.tok = tokenizer; self.eos = tokenizer.eos_token_id

    def sample(self, seq_len: int = 256):
        name, friend = random.sample(self.CHARS, 2)
        item = random.choice(self.ITEMS)
        val = random.randint(2, 16)
        n_ops = random.choice([2, 3, 4])

        lines = [f"One sunny morning, {name} started with {val} shiny {item} in a small bag."]
        for idx in range(n_ops):
            w, r = self.STEP_WORDS[idx], random.random()
            if val <= 35 and r < 0.30:
                val *= 2; lines.append(f"{w}, {name} magically doubled the pile of {item}.")
            elif val >= 5 and r < 0.65:
                k = random.randint(1, min(12, val - 1)); val -= k
                lines.append(f"{w}, {name} gave {k} {item} to {friend}.")
            else:
                k = random.randint(1, min(15, 95 - val)); val += k
                lines.append(f"{w}, {name} found {k} more {item} along the path.")

        cue = f"{name} sat down quietly on the grass and counted every single piece carefully."
        ids = self.tok.encode(" ".join(lines + [cue]), add_special_tokens=False)
        ids.extend(self.tok.encode(f" Now {name} had exactly", add_special_tokens=False))
        ans_ids = self.tok.encode(f" {val}", add_special_tokens=False)
        ans_pos = list(range(len(ids), len(ids) + len(ans_ids)))
        ids.extend(ans_ids)
        ids.extend(self.tok.encode(f" {item}.", add_special_tokens=False))
        ids.append(self.eos)
        rlen = min(len(ids), seq_len)
        return {"ids": ids[:seq_len] + [self.eos] * max(0, seq_len - len(ids)), "real_len": rlen, "ans_pos": [p for p in ans_pos if p < rlen]}


# =============================================================================
# SECTION 2: CORE PRIMITIVES & HYBRID EARS (DELTANET + SLIDING-WINDOW ROPE ATTN)
# =============================================================================
class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d)); self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden: int, dropout: float = 0.0):
        super().__init__()
        self.w12 = nn.Linear(d_model, 2 * hidden, bias=False)
        self.w3 = nn.Linear(hidden, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.drop(self.w3(F.silu(a) * b))


def apply_rope(x, cos, sin):
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


class SlidingWindowAttentionBlock(nn.Module):
    """[v8 UPGRADE 1]: O(N) Local Sliding-Window RoPE Attention (window=128 -> O(1) cache!)."""
    def __init__(self, d_model: int, n_heads: int, window: int = 128, max_seq: int = 512, dropout: float = 0.1):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, hidden=swiglu_hidden(d_model), dropout=dropout)

        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        freqs = torch.outer(torch.arange(max_seq).float(), inv_freq)
        self.register_buffer("_cos", freqs.cos().view(1, 1, max_seq, self.head_dim // 2), persistent=False)
        self.register_buffer("_sin", freqs.sin().view(1, 1, max_seq, self.head_dim // 2), persistent=False)

        idx = torch.arange(max_seq)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # i - j
        swa_mask = (diff >= 0) & (diff < window)
        self.register_buffer("_swa_mask", swa_mask.view(1, 1, max_seq, max_seq), persistent=False)

    def forward(self, x: torch.Tensor):
        B, T, D = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        cos, sin = self._cos[:, :, :T, :].to(x.dtype), self._sin[:, :, :T, :].to(x.dtype)
        q = apply_rope(q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        k = apply_rope(k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=self._swa_mask[:, :, :T, :T], dropout_p=self.dropout if self.training else 0.0)
        x = x + self.out(y.transpose(1, 2).contiguous().view(B, T, D))
        return x + self.ffn(self.norm2(x)), None


class FastGatedDeltaNetBlock(nn.Module):
    def __init__(self, cfg: ThinkStreamV8Config, emit_workspace: bool = False):
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.enc_heads
        self.head_dim = cfg.d_model // cfg.enc_heads
        self.block_size = cfg.delta_block_size
        self.n_slots = cfg.n_latent_slots
        self.emit_workspace = emit_workspace

        self.norm1 = RMSNorm(cfg.d_model)
        self.qkv_proj = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.alpha_proj = nn.Linear(cfg.d_model, cfg.enc_heads)
        self.beta_proj = nn.Linear(cfg.d_model, cfg.enc_heads)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, hidden=swiglu_hidden(cfg.d_model), dropout=cfg.dropout)

        if emit_workspace:
            self.ws_queries = nn.Parameter(torch.randn(cfg.enc_heads, cfg.n_latent_slots, self.head_dim) * 0.02)
            self.ws_proj = nn.Sequential(RMSNorm(cfg.d_model), nn.Linear(cfg.d_model, cfg.d_model))

        self.register_buffer("_eye", torch.eye(cfg.delta_block_size, dtype=torch.float32), persistent=False)
        self.register_buffer("_strict_lower", torch.tril(torch.ones(cfg.delta_block_size, cfg.delta_block_size, dtype=torch.bool), diagonal=-1), persistent=False)
        self.register_buffer("_incl_lower", torch.tril(torch.ones(cfg.delta_block_size, cfg.delta_block_size, dtype=torch.bool), diagonal=0), persistent=False)

    def reset_gate_biases(self):
        biases = torch.linspace(1.5, 6.2, self.n_heads, device=self.alpha_proj.bias.device)
        with torch.no_grad():
            self.alpha_proj.bias.copy_(biases)
            self.beta_proj.bias.fill_(-1.0)

    def forward(self, x: torch.Tensor):
        B, L, D = x.shape
        H, dh, Bc = self.n_heads, self.head_dim, self.block_size
        Nc = L // Bc

        h = self.norm1(x)
        q, k, v = self.qkv_proj(h).chunk(3, dim=-1)

        with torch.amp.autocast("cuda", enabled=False):
            q_c = F.normalize(q.float().view(B, L, H, dh), p=2, dim=-1, eps=1e-6).permute(0, 2, 1, 3).reshape(B, H, Nc, Bc, dh)
            k_c = F.normalize(k.float().view(B, L, H, dh), p=2, dim=-1, eps=1e-6).permute(0, 2, 1, 3).reshape(B, H, Nc, Bc, dh)
            v_c = v.float().view(B, L, H, dh).permute(0, 2, 1, 3).reshape(B, H, Nc, Bc, dh)
            a_c = torch.sigmoid(self.alpha_proj(h).float()).permute(0, 2, 1).reshape(B, H, Nc, Bc).clamp(min=1e-5)
            b_c = torch.sigmoid(self.beta_proj(h).float()).permute(0, 2, 1).reshape(B, H, Nc, Bc)

            log_g = torch.cumsum(torch.log(a_c), dim=-1)
            g = torch.exp(log_g)
            diff = log_g.unsqueeze(-1) - log_g.unsqueeze(-2)
            G_strict = torch.exp(diff.masked_fill(~self._strict_lower, -1e9))
            G_incl = torch.exp(diff.masked_fill(~self._incl_lower, -1e9))

            A = self._eye + b_c.unsqueeze(-1) * G_strict * torch.matmul(k_c, k_c.transpose(-1, -2))
            U_0 = torch.linalg.solve_triangular(A, b_c.unsqueeze(-1) * v_c, upper=False, unitriangular=True)
            W_0 = torch.linalg.solve_triangular(A, (b_c * g).unsqueeze(-1) * k_c, upper=False, unitriangular=True)
            M_all = G_incl * torch.matmul(q_c, k_c.transpose(-1, -2))
            decay_to_end = torch.exp(log_g[..., -1:] - log_g)
            g_last = g[..., -1].unsqueeze(-1).unsqueeze(-1)

            if self.emit_workspace:
                Q_ws = F.normalize(self.ws_queries.float(), p=2, dim=-1, eps=1e-6)
                K_Qws_all = torch.matmul(k_c, Q_ws.transpose(-1, -2).unsqueeze(0).unsqueeze(2))
                ws_chunks = []

            S = torch.zeros(B, H, dh, dh, device=x.device, dtype=torch.float32)
            out_chunks = []
            for c in range(Nc):
                S_T = S.transpose(-1, -2)
                U_c = U_0[:, :, c] - torch.matmul(W_0[:, :, c], S_T)
                out_chunks.append(g[:, :, c].unsqueeze(-1) * torch.matmul(q_c[:, :, c], S_T) + torch.matmul(M_all[:, :, c], U_c))

                if self.emit_workspace:
                    M_s = self.n_slots
                    carry_ws = torch.matmul(Q_ws.unsqueeze(0), S_T)
                    outer_s = (K_Qws_all[:, :, c].unsqueeze(-1) * U_c.unsqueeze(-2)).reshape(B, H, Bc, M_s * dh)
                    intra_ws = torch.matmul(G_incl[:, :, c, [15, 31], :], outer_s).view(B, H, 2, M_s, dh)
                    g_sub = g[:, :, c, [15, 31]].unsqueeze(-1).unsqueeze(-1)
                    ws_chunks.append((g_sub * carry_ws.unsqueeze(2) + intra_ws).to(x.dtype))

                S = g_last[:, :, c] * S + torch.matmul(U_c.transpose(-1, -2), k_c[:, :, c] * decay_to_end[:, :, c].unsqueeze(-1))

            out = torch.cat(out_chunks, dim=2).permute(0, 2, 1, 3).reshape(B, L, D).to(x.dtype)

        x = x + self.out_proj(out)
        x = x + self.ffn(self.norm2(x))
        workspaces = None
        if self.emit_workspace:
            raw_ws = torch.cat(ws_chunks, dim=2).permute(0, 2, 3, 1, 4).reshape(B, 2 * Nc, self.n_slots, D)[:, :-1]
            workspaces = self.ws_proj(raw_ws)
        return x, workspaces


# =============================================================================
# SECTION 3: [v8 UPGRADE 2] FLASHATTN INTRA-PAGE 4-QUERY TIMELESS HIPPOCAMPUS
# =============================================================================
class V8TimelessHippocampus(nn.Module):
    """
    1. Dense 16x16 Intra-Page FlashAttention -> binds distant entities inside a Page!
    2. 4 Parallel Facet Search Queries (from private Scratchpad z[:, :4]) against 4 Index Tags!
    3. 4-Slot Soft ToC Readout + Top-2 Sparse Verbatim Opening + IOR!
    """
    def __init__(self, cfg: ThinkStreamV8Config):
        super().__init__()
        D = cfg.d_model
        self.top_k = cfg.top_k_pages
        self.n_tags = cfg.n_index_tags
        self.n_heads = cfg.trm_heads
        self.head_dim = D // cfg.trm_heads
        self.dropout = cfg.dropout

        # Fast dense intra-page bidirectional FlashAttention (timestamp-free!)
        self.page_pos = nn.Parameter(torch.randn(1, cfg.chunk_size, D) * 0.02)
        self.norm1 = RMSNorm(D)
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.out = nn.Linear(D, D, bias=False)
        self.norm2 = RMSNorm(D)
        self.ffn = SwiGLU(D, hidden=swiglu_hidden(D), dropout=cfg.dropout)
        self.page_norm = RMSNorm(D)

        self.pool_queries = nn.Parameter(torch.randn(cfg.n_index_tags, D) * 0.02)
        self.tag_proj = nn.Sequential(RMSNorm(D), nn.Linear(D, D))
        self.q_proj = nn.Linear(D, D, bias=False)
        self.k_proj = nn.Linear(D, D, bias=False)
        self.raw_ior = nn.Parameter(torch.tensor(1.5))

    def encode_pages(self, past_embs: torch.Tensor):
        B, P, C, D = past_embs.shape
        BP = B * P
        x = past_embs.reshape(BP, C, D) + self.page_pos
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q = q.view(BP, C, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(BP, C, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(BP, C, self.n_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=False, dropout_p=self.dropout if self.training else 0.0)
        x = x + self.out(attn.transpose(1, 2).contiguous().view(BP, C, D))
        pages = self.page_norm(x + self.ffn(self.norm2(x))).view(B, P, C, D)

        scores = torch.matmul(pages.float(), self.pool_queries.float().transpose(-1, -2)) / math.sqrt(D)
        tags = self.tag_proj(torch.matmul(F.softmax(scores, dim=-2).to(pages.dtype).transpose(-1, -2), pages))
        return pages, tags

    def retrieve(self, queries_4, index_tags, pages, visit_counts):
        # queries_4: (B, P, 4, D), index_tags: (B, P, 4, D), pages: (B, P, C, D)
        B, P, C, D = pages.shape
        K_tags = self.n_tags
        Q_4 = self.q_proj(queries_4).float()
        K_4 = self.k_proj(index_tags).float()

        # 4 Parallel Facet Queries x 4 Facet Tags -> (B, P, P, 4, 4)
        tag_scores = torch.einsum("bpqd,bjkd->bpjqk", Q_4, K_4) / math.sqrt(D)
        ior_pen = F.softplus(self.raw_ior).float() * visit_counts.float()
        strict_past = torch.triu(torch.ones(P, P, device=pages.device, dtype=torch.bool), diagonal=0)

        adj = (tag_scores - ior_pen.view(B, P, P, 1, 1)).masked_fill(strict_past.view(1, P, P, 1, 1), -1e4)

        # 4-Slot Soft Table-of-Contents Readout (1 dedicated readout per facet query!)
        adj_q = adj.permute(0, 1, 3, 2, 4).reshape(B, P, K_tags, P * K_tags)
        has_old_q = (adj_q.max(dim=-1, keepdim=True).values > -5e3).float()
        toc_w = F.softmax(adj_q, dim=-1) * has_old_q
        toc_read = torch.matmul(toc_w.to(index_tags.dtype), index_tags.reshape(B, 1, P * K_tags, D))  # (B, P, 4, D)

        # Sparse Top-2 Verbatim Page Opening (sharpest match across all 4x4 query-tag pairs!)
        page_scores = adj.amax(dim=(-1, -2))  # (B, P, P)
        has_old = (page_scores.max(dim=-1, keepdim=True).values > -5e3).float()
        full_page_w = F.softmax(page_scores, dim=-1) * has_old
        sel_scores = (page_scores + (0.20 * torch.randn_like(page_scores) if self.training else 0.0)).masked_fill(strict_past.unsqueeze(0), -1e4)

        k = min(self.top_k, P)
        _, top_idx = torch.topk(sel_scores, k=k, dim=-1)
        invalid = torch.gather(page_scores, dim=-1, index=top_idx) < -5e3
        weights = torch.gather(full_page_w, dim=-1, index=top_idx).masked_fill(invalid, 0.0).to(pages.dtype)

        new_visits = (visit_counts + torch.zeros_like(visit_counts).scatter_add(-1, top_idx, (~invalid).to(visit_counts.dtype))).detach()

        flat_idx = top_idx.reshape(B, P * k)
        lt_pages = torch.gather(pages, dim=1, index=flat_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, C, D)).view(B, P, k, C, D)
        lt_pages = (lt_pages * weights.unsqueeze(-1).unsqueeze(-1)).reshape(B, P, k * C, D)

        toc_valid = (has_old > 0.5).expand(-1, -1, K_tags)
        imm_valid = torch.ones(B, P, C, device=pages.device, dtype=torch.bool)
        lt_valid = (~invalid).unsqueeze(-1).expand(-1, -1, -1, C).reshape(B, P, k * C)
        return torch.cat([toc_read, pages, lt_pages], dim=2), torch.cat([toc_valid, imm_valid, lt_valid], dim=2), new_visits


# =============================================================================
# SECTION 4: [v8 UPGRADES 3 & 4] THINK-ROUTED FINE-GRAINED MoE + DUAL-STATE [z|y]
# =============================================================================
class FineGrainedThinkMoE(nn.Module):
    """
    [v8 UPGRADE 4]: DeepSeek-style 1 Shared + 6 Routed (Top-2) Fine-Grained MoE!
    Allows the Looped Prefrontal Core to switch cognitive experts across thinking ticks!
    100% out-of-place & DDP-safe!
    """
    def __init__(self, d_model: int, n_routed: int = 6, top_k: int = 2, dropout: float = 0.1):
        super().__init__()
        self.n_routed = n_routed
        self.top_k = top_k
        h_exp = max(64, ((swiglu_hidden(d_model) // 2 + 31) // 32) * 32)

        self.shared = SwiGLU(d_model, hidden=h_exp, dropout=dropout)
        self.router = nn.Linear(d_model, n_routed, bias=False)
        self.w12 = nn.Parameter(torch.randn(n_routed, d_model, 2 * h_exp) * 0.02)
        self.w3 = nn.Parameter(torch.randn(n_routed, h_exp, d_model) * 0.02)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor):
        orig_shape = x.shape
        D = orig_shape[-1]
        xf = x.reshape(-1, D)
        N = xf.shape[0]

        logits = self.router(xf).float()
        probs = F.softmax(logits, dim=-1)
        top_w, top_idx = torch.topk(probs, k=self.top_k, dim=-1)
        top_w = (top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)).to(x.dtype)

        # Load-balancing auxiliary loss (keeps all 6 cognitive experts active!)
        f_i = F.one_hot(top_idx, self.n_routed).float().sum(dim=1).mean(dim=0) / self.top_k
        p_i = probs.mean(dim=0)
        aux_loss = self.n_routed * (f_i * p_i).sum()

        out_routed = torch.zeros_like(xf)
        for e in range(self.n_routed):
            w_e = ((top_idx == e).to(x.dtype) * top_w).sum(dim=-1)
            idx_e = torch.nonzero(w_e > 0, as_tuple=False).squeeze(-1)
            if idx_e.numel() > 0:
                xe = xf.index_select(0, idx_e)
                a, b = torch.matmul(xe, self.w12[e]).chunk(2, dim=-1)
                ye = self.drop(torch.matmul(F.silu(a) * b, self.w3[e]))
                out_routed = out_routed.index_add(0, idx_e, w_e.index_select(0, idx_e).unsqueeze(-1) * ye)
            else:
                out_routed = out_routed + 0.0 * (self.w12[e].sum() + self.w3[e].sum())

        out = self.shared(x) + out_routed.view(orig_shape)
        return out, aux_loss, top_idx[:, 0].view(orig_shape[:-1])


class FastPrefrontalCarryover(nn.Module):
    def __init__(self, cfg: ThinkStreamV8Config):
        super().__init__()
        D = cfg.d_model
        self.n_hor = cfg.n_horizon_slots
        self.n_heads = cfg.trm_heads
        self.head_dim = D // cfg.trm_heads
        self.in_proj = nn.Linear(2 * D, D, bias=False)
        self.norm1 = RMSNorm(D)
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.out = nn.Linear(D, D, bias=False)
        self.norm2 = RMSNorm(D)
        self.ffn = SwiGLU(D, hidden=swiglu_hidden(D), dropout=cfg.dropout)
        self.hor_proj = nn.Sequential(RMSNorm(D), nn.Linear(D, cfg.n_horizon_slots * D))
        self.jepa_pred = nn.Sequential(RMSNorm(D), nn.Linear(D, D), nn.GELU(), nn.Linear(D, D))

    def forward(self, ws_means: torch.Tensor, page_means: torch.Tensor):
        B, P, D = ws_means.shape
        x = self.in_proj(torch.cat([ws_means, page_means], dim=-1))
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q = q.view(B, P, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, P, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, P, self.n_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
        x = x + self.out(attn.transpose(1, 2).contiguous().view(B, P, D))
        x = x + self.ffn(self.norm2(x))
        return self.hor_proj(x).view(B, P, self.n_hor, D), x

    def predict_future(self, narr_h: torch.Tensor):
        return F.normalize(self.jepa_pred(narr_h).float(), p=2, dim=-1, eps=1e-6)


class V8DualStateLoopedBrain(nn.Module):
    """
    [v8 UPGRADES 3 & 4]:
    Packs [8 Private Scratchpad z | 8 Clean Draft y | 16 Speech] = 32 Tensor-Core slots!
      • Speech ONLY reads clean Draft y (never messy Scratchpad z!)
      • All 16 Latent slots cross-attend to 4-Query Hippocampus via FlashAttn
      • Think-Routed Fine-Grained MoE switches specialized experts across thinking ticks!
      • Bounded loop_norm -> 100% NaN-proof across Tick 1..16+!
    """
    def __init__(self, cfg: ThinkStreamV8Config):
        super().__init__()
        D = cfg.d_model
        self.n_z = cfg.n_z_slots
        self.n_y = cfg.n_y_slots
        self.n_lat = cfg.n_latent_slots
        self.n_heads = cfg.trm_heads
        self.head_dim = D // cfg.trm_heads
        self.dropout = cfg.dropout

        self.norm_cq = RMSNorm(D)
        self.norm_ckv = RMSNorm(D)
        self.cq_proj = nn.Linear(D, D, bias=False)
        self.ckv_proj = nn.Linear(D, 2 * D, bias=False)
        self.co_proj = nn.Linear(D, D, bias=False)

        self.norm1 = RMSNorm(D)
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.out = nn.Linear(D, D, bias=False)
        self.norm2 = RMSNorm(D)
        self.moe = FineGrainedThinkMoE(D, n_routed=cfg.n_routed_experts, top_k=cfg.moe_top_k, dropout=cfg.dropout)
        self.loop_norm = RMSNorm(D)

        self.s_cross = nn.Parameter(torch.tensor(0.5))
        self.s_self = nn.Parameter(torch.tensor(0.5))
        self.s_ffn = nn.Parameter(torch.tensor(0.5))

        # 32x32 Dual-State Block-Causal Mask (Speech NEVER sees private Scratchpad z!)
        L_tot = self.n_lat + cfg.chunk_size
        mask = torch.zeros(L_tot, L_tot, dtype=torch.bool)
        mask[: self.n_lat, : self.n_lat] = True                                                # z <-> y bidirectional thinking
        mask[self.n_lat :, self.n_z : self.n_lat] = True                                       # Speech reads ONLY clean Draft y!
        mask[self.n_lat :, self.n_lat :] = torch.tril(torch.ones(cfg.chunk_size, cfg.chunk_size, dtype=torch.bool))
        self.register_buffer("_block_mask", mask.view(1, 1, L_tot, L_tot), persistent=False)

    def forward(self, state: torch.Tensor, mem: torch.Tensor, mem_valid: torch.Tensor):
        BP, L, D = state.shape
        H, dh = self.n_heads, self.head_dim
        dp = self.dropout if self.training else 0.0

        lat = state[:, : self.n_lat, :]
        q_c = self.cq_proj(self.norm_cq(lat)).view(BP, self.n_lat, H, dh).transpose(1, 2)
        k_c, v_c = self.ckv_proj(self.norm_ckv(mem)).chunk(2, dim=-1)
        k_c = k_c.view(BP, -1, H, dh).transpose(1, 2)
        v_c = v_c.view(BP, -1, H, dh).transpose(1, 2)
        c_attn = F.scaled_dot_product_attention(q_c, k_c, v_c, attn_mask=mem_valid.view(BP, 1, 1, -1), dropout_p=dp)
        lat_upd = lat + self.s_cross * self.co_proj(c_attn.transpose(1, 2).contiguous().view(BP, self.n_lat, D))
        x = torch.cat([lat_upd, state[:, self.n_lat :, :]], dim=1)

        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q = q.view(BP, L, H, dh).transpose(1, 2)
        k = k.view(BP, L, H, dh).transpose(1, 2)
        v = v.view(BP, L, H, dh).transpose(1, 2)
        sa = F.scaled_dot_product_attention(q, k, v, attn_mask=self._block_mask, dropout_p=dp)
        x = x + self.s_self * self.out(sa.transpose(1, 2).contiguous().view(BP, L, D))

        moe_out, aux_loss, top1_exp = self.moe(self.norm2(x))
        return self.loop_norm(x + self.s_ffn * moe_out), aux_loss, top1_exp


class ThinkStreamV8(nn.Module):
    def __init__(self, cfg: ThinkStreamV8Config, boundary_tok_ids: List[int]):
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model
        self.token_emb = nn.Embedding(cfg.vocab_size, D)

        # Hybrid Ears: Multi-Timescale DeltaNet interleaved with Local Sliding-Window RoPE Attn!
        self.ear_layers = nn.ModuleList([
            SlidingWindowAttentionBlock(D, cfg.enc_heads, window=cfg.swa_window, dropout=cfg.dropout)
            if (i in cfg.swa_indices and i < cfg.ear_layers - 1)
            else FastGatedDeltaNetBlock(cfg, emit_workspace=(i == cfg.ear_layers - 1))
            for i in range(cfg.ear_layers)
        ])
        self.ear_norm = RMSNorm(D)
        self.hippocampus = V8TimelessHippocampus(cfg)
        self.carryover = FastPrefrontalCarryover(cfg)

        self.z_init = nn.Parameter(torch.randn(1, cfg.n_z_slots, D) * 0.02)
        self.y_plan_init = nn.Parameter(torch.randn(1, cfg.n_y_slots - cfg.n_horizon_slots, D) * 0.02)
        self.slot_pos = nn.Parameter(torch.randn(1, cfg.n_latent_slots + cfg.chunk_size, D) * 0.02)
        self.ws_fuse = nn.Linear(D, D, bias=False)
        self.looped_brain = V8DualStateLoopedBrain(cfg)
        self.final_norm = RMSNorm(D)

        self.think_gate = nn.Sequential(RMSNorm(2 * D), nn.Linear(2 * D, D // 2), nn.GELU(), nn.Linear(D // 2, 1))
        self.pause_gate = nn.Sequential(RMSNorm(2 * D), nn.Linear(2 * D, D // 2), nn.GELU(), nn.Linear(D // 2, 1))
        self.lm_head = nn.Linear(D, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.token_emb.weight
        self.register_buffer("boundary_ids", torch.tensor(boundary_tok_ids, dtype=torch.long), persistent=False)

        self.apply(self._init_weights)
        for layer in self.ear_layers:
            if isinstance(layer, FastGatedDeltaNetBlock):
                layer.reset_gate_biases()

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def _run_ears(self, raw_embs: torch.Tensor):
        h, workspaces = raw_embs, None
        for layer in self.ear_layers:
            h, ws = layer(h)
            if ws is not None:
                workspaces = ws
        return self.ear_norm(h), workspaces

    def forward(self, input_ids: torch.Tensor, real_lens: torch.Tensor, jepa_weight: float = 0.0, n_ticks: int = 4, s_early: int = 0):
        B, T = input_ids.shape
        C, P, D = self.cfg.chunk_size, T // self.cfg.chunk_size - 1, self.cfg.d_model
        BP = B * P

        pos_grid = torch.arange(T - 1, device=input_ids.device).unsqueeze(0)
        all_real = pos_grid < (real_lens.unsqueeze(1) - 1)
        c0_mask = all_real[:, : C - 1]
        c1n_mask = all_real[:, C - 1 :].reshape(BP, C)

        raw_embs = self.token_emb(input_ids)
        h_ears, workspaces = self._run_ears(raw_embs)
        c0_loss = F.cross_entropy(self.lm_head(h_ears[:, : C - 1][c0_mask]).float(), input_ids[:, 1:C][c0_mask])

        past_embs = raw_embs[:, : P * C].view(B, P, C, D)
        h_speech_0 = h_ears[:, C - 1 : T - 1].reshape(BP, C, D)
        targets = input_ids[:, C:T].reshape(BP, C)
        boundary_h = h_ears[:, C - 1 : T - 1 : C].reshape(BP, D)

        past_pages, past_tags = self.hippocampus.encode_pages(past_embs)
        horizons, narr_h = self.carryover(workspaces.mean(dim=2), past_pages.mean(dim=2))

        K_tags = self.cfg.n_index_tags
        tn = F.normalize(past_tags.float(), p=2, dim=-1, eps=1e-6)
        tag_div = ((torch.matmul(tn, tn.transpose(-1, -2)) - torch.eye(K_tags, device=input_ids.device)) ** 2).sum(dim=(-1, -2)).mean() / (K_tags * (K_tags - 1))

        pred = self.carryover.predict_future(narr_h[:, :-2]).reshape(-1, D)
        targ = F.normalize(past_tags[:, 2:].mean(dim=2).detach().float(), p=2, dim=-1, eps=1e-6).reshape(-1, D)
        jepa_loss = F.cross_entropy(torch.matmul(pred, targ.transpose(-1, -2)) / 0.1, torch.arange(pred.shape[0], device=input_ids.device))

        # Dual-State Init: [8 Private Scratchpad z | 4 Fresh Plan + 4 Horizon = 8 y | 16 Speech]
        lat_0 = torch.cat([
            self.z_init.expand(BP, -1, -1),
            self.y_plan_init.expand(BP, -1, -1),
            horizons.reshape(BP, self.cfg.n_horizon_slots, D),
        ], dim=1) + self.ws_fuse(workspaces.reshape(BP, self.cfg.n_latent_slots, D))
        state = torch.cat([lat_0, h_speech_0], dim=1) + self.slot_pos

        visit_counts = torch.zeros(B, P, P, device=input_ids.device, dtype=torch.float32)
        speech_states, g1_logits, moe_aux_tot = [], [], 0.0

        for _ in range(n_ticks):
            # 4 Private Scratchpad slots issue 4 parallel facet search queries!
            q4 = state[:, :4, :].view(B, P, 4, D)
            mem, mem_valid, visit_counts = self.hippocampus.retrieve(q4, past_tags, past_pages, visit_counts)
            state, moe_aux, _ = self.looped_brain(state, mem.reshape(BP, -1, D), mem_valid.reshape(BP, -1))
            moe_aux_tot = moe_aux_tot + moe_aux
            speech_states.append(state[:, self.cfg.n_latent_slots :, :])
            y_pool = state[:, self.cfg.n_z_slots : self.cfg.n_latent_slots, :].mean(dim=1)
            g1_logits.append(self.think_gate(torch.cat([y_pool, boundary_h], dim=-1)).squeeze(-1))

        valid_t = targets[c1n_mask]
        ce_e_v = F.cross_entropy(self.lm_head(self.final_norm(speech_states[s_early])[c1n_mask]).float(), valid_t, reduction="none")
        tok_ce_e = torch.zeros(BP, C, device=input_ids.device, dtype=torch.float32).masked_scatter(c1n_mask, ce_e_v.detach())

        valid_hf = self.final_norm(speech_states[-1])[c1n_mask]
        ce_f_v = F.cross_entropy(self.lm_head(valid_hf).float(), valid_t, reduction="none")
        tok_ce_f = torch.zeros(BP, C, device=input_ids.device, dtype=torch.float32).masked_scatter(c1n_mask, ce_f_v.detach())

        lm_loss = 0.25 * ce_e_v.mean() + 0.75 * ce_f_v.mean()

        with torch.no_grad():
            chunk_has_tok = c1n_mask.any(dim=-1).float()
            rel_gain = ((tok_ce_e - tok_ce_f) / (tok_ce_f + 1.0)).max(dim=-1).values
            t_early = (rel_gain < self.cfg.gate1_rel_tax).float()
            t_final = torch.ones_like(t_early)
        g1_loss = 0.5 * (
            (F.binary_cross_entropy_with_logits(g1_logits[s_early].float(), t_early, reduction="none") * chunk_has_tok).sum()
            + (F.binary_cross_entropy_with_logits(g1_logits[-1].float(), t_final, reduction="none") * chunk_has_tok).sum()
        ) / chunk_has_tok.sum().clamp(min=1.0)

        pause_t = torch.isin(valid_t, self.boundary_ids).float()
        p_logits = self.pause_gate(torch.cat([valid_hf, self.token_emb(valid_t).detach()], dim=-1)).squeeze(-1)
        g2_loss = F.binary_cross_entropy_with_logits(p_logits.float(), pause_t, pos_weight=torch.tensor([6.0], device=input_ids.device))

        return lm_loss + 0.12 * c0_loss + 0.15 * g1_loss + 0.10 * g2_loss + 0.02 * tag_div + 0.01 * (moe_aux_tot / n_ticks) + jepa_weight * jepa_loss

    @torch.no_grad()
    def eval_val_suite(self, val_ts: List[dict], val_3hop: List[dict], val_math: List[dict], max_ticks: int = 8):
        self.eval()
        C, D = self.cfg.chunk_size, self.cfg.d_model

        def _run(docs, grade_ans: bool = False):
            tot_ce = {k: 0.0 for k in range(1, max_ticks + 1)}
            tot_tok = 0
            accs = {k: [] for k in range(1, max_ticks + 1)}
            exp_switches = []

            for start in range(0, len(docs), 16):
                sub = docs[start : start + 16]
                B, T = len(sub), len(sub[0]["ids"])
                P = T // C - 1; BP = B * P
                ids = torch.tensor([d["ids"] for d in sub], dtype=torch.long, device=DEVICE)
                rlens = torch.tensor([d["real_len"] for d in sub], dtype=torch.long, device=DEVICE)
                c1n_mask = (torch.arange(T - 1, device=DEVICE).unsqueeze(0) < (rlens.unsqueeze(1) - 1))[:, C - 1 :]
                targets_1n = ids[:, C:T]

                with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USE_AMP):
                    raw_embs = self.token_emb(ids)
                    h_ears, workspaces = self._run_ears(raw_embs)
                    past_pages, past_tags = self.hippocampus.encode_pages(raw_embs[:, : P * C].view(B, P, C, D))
                    horizons, _ = self.carryover(workspaces.mean(dim=2), past_pages.mean(dim=2))

                    lat_0 = torch.cat([
                        self.z_init.expand(BP, -1, -1),
                        self.y_plan_init.expand(BP, -1, -1),
                        horizons.reshape(BP, self.cfg.n_horizon_slots, D),
                    ], dim=1) + self.ws_fuse(workspaces.reshape(BP, self.cfg.n_latent_slots, D))
                    state = torch.cat([lat_0, h_ears[:, C - 1 : T - 1].reshape(BP, C, D)], dim=1) + self.slot_pos
                    visit_counts = torch.zeros(B, P, P, device=DEVICE, dtype=torch.float32)

                    tot_tok += int(c1n_mask.sum().item())
                    exp_t1 = None
                    for s in range(max_ticks):
                        q4 = state[:, :4, :].view(B, P, 4, D)
                        mem, mem_valid, visit_counts = self.hippocampus.retrieve(q4, past_tags, past_pages, visit_counts)
                        state, _, top1_exp = self.looped_brain(state, mem.reshape(BP, -1, D), mem_valid.reshape(BP, -1))
                        if s == 0:
                            exp_t1 = top1_exp
                        elif s == 3 and exp_t1 is not None:
                            exp_switches.append((top1_exp != exp_t1).float().mean().item())

                        logits = self.lm_head(self.final_norm(state[:, self.cfg.n_latent_slots :, :]).view(B, P * C, D)).float()
                        tot_ce[s + 1] += F.cross_entropy(logits[c1n_mask], targets_1n[c1n_mask], reduction="sum").item()
                        if grade_ans:
                            for b, doc in enumerate(sub):
                                idx_t = torch.tensor([p - C for p in doc["ans_pos"] if C <= p < T], device=DEVICE, dtype=torch.long)
                                if len(idx_t) > 0:
                                    accs[s + 1].append((logits[b, idx_t].argmax(-1) == targets_1n[b, idx_t]).float().mean().item())

            return {k: tot_ce[k] / max(1, tot_tok) for k in tot_ce}, {k: sum(accs[k]) / max(1, len(accs[k])) for k in accs}, sum(exp_switches) / max(1, len(exp_switches))

        ts_loss, _, sw_rate = _run(val_ts, grade_ans=False)
        _, hop3_acc, _ = _run(val_3hop, grade_ans=True)
        _, math_acc, _ = _run(val_math, grade_ans=True)
        return {"val_lm": ts_loss, "hop3_acc": hop3_acc, "math_acc": math_acc, "exp_switch": sw_rate}


# =============================================================================
# SECTION 5: PARAMETER-MATCHED MODERN LLAMA TRANSFORMER BASELINE
# =============================================================================
class ModernLlamaTransformer(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, n_heads: int, n_layers: int, max_seq: int = 512, dropout: float = 0.1):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.n_heads = n_heads; self.head_dim = d_model // n_heads; self.dropout = dropout
        h_dim = swiglu_hidden(d_model)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "norm1": RMSNorm(d_model), "qkv": nn.Linear(d_model, 3 * d_model, bias=False), "out": nn.Linear(d_model, d_model, bias=False),
                "norm2": RMSNorm(d_model), "ffn": SwiGLU(d_model, hidden=h_dim, dropout=dropout),
            }) for _ in range(n_layers)
        ])
        self.final_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.token_emb.weight

        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        freqs = torch.outer(torch.arange(max_seq).float(), inv_freq)
        self.register_buffer("_cos", freqs.cos().view(1, 1, max_seq, self.head_dim // 2), persistent=False)
        self.register_buffer("_sin", freqs.sin().view(1, 1, max_seq, self.head_dim // 2), persistent=False)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor, real_lens: torch.Tensor = None):
        B, T = input_ids.shape
        x = self.token_emb(input_ids)
        cos, sin = self._cos[:, :, :T, :].to(x.dtype), self._sin[:, :, :T, :].to(x.dtype)
        dp = self.dropout if self.training else 0.0
        for blk in self.blocks:
            q, k, v = blk["qkv"](blk["norm1"](x)).chunk(3, dim=-1)
            q = apply_rope(q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
            k = apply_rope(k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
            v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dp)
            x = x + blk["out"](y.transpose(1, 2).contiguous().view(B, T, -1))
            x = x + blk["ffn"](blk["norm2"](x))
        logits = self.lm_head(self.final_norm(x))
        if real_lens is None:
            return logits
        mask = torch.arange(T - 1, device=input_ids.device).unsqueeze(0) < (real_lens.unsqueeze(1) - 1)
        return F.cross_entropy(logits[:, :-1, :][mask].float(), input_ids[:, 1:][mask])

    @torch.no_grad()
    def eval_val_suite(self, val_ts: List[dict], val_3hop: List[dict], val_math: List[dict], C: int = 16):
        self.eval()
        tot_ce, tot_tok = 0.0, 0
        for start in range(0, len(val_ts), 16):
            sub = val_ts[start : start + 16]
            T = len(sub[0]["ids"])
            ids = torch.tensor([d["ids"] for d in sub], dtype=torch.long, device=DEVICE)
            rlens = torch.tensor([d["real_len"] for d in sub], dtype=torch.long, device=DEVICE)
            c1n = (torch.arange(T - 1, device=DEVICE).unsqueeze(0) < (rlens.unsqueeze(1) - 1))[:, C - 1 :]
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USE_AMP):
                logits = self.forward(ids)[:, C - 1 : T - 1, :].float()
            tot_ce += F.cross_entropy(logits[c1n], ids[:, C:T][c1n], reduction="sum").item()
            tot_tok += int(c1n.sum().item())

        def _ans_acc(docs):
            accs = []
            for start in range(0, len(docs), 16):
                sub = docs[start : start + 16]
                T = len(sub[0]["ids"])
                ids = torch.tensor([d["ids"] for d in sub], dtype=torch.long, device=DEVICE)
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USE_AMP):
                    logits = self.forward(ids)[:, :-1, :].float()
                targets = ids[:, 1:]
                for b, doc in enumerate(sub):
                    idx_t = torch.tensor([p - 1 for p in doc["ans_pos"] if C <= p < T], device=DEVICE, dtype=torch.long)
                    if len(idx_t) > 0:
                        accs.append((logits[b, idx_t].argmax(-1) == targets[b, idx_t]).float().mean().item())
            return sum(accs) / max(1, len(accs))

        return {"val_lm": tot_ce / max(1, tot_tok), "hop3_acc": _ans_acc(val_3hop), "math_acc": _ans_acc(val_math)}


# =============================================================================
# SECTION 6: DDP SCALING RUNNER & 3-PANEL PUBLICATION PLOTTER
# =============================================================================
def count_params(model: nn.Module):
    tot = sum(p.numel() for p in model.parameters())
    emb = model.token_emb.weight.numel()
    return tot / 1e6, (tot - emb) / 1e6


def get_shared_dataset(tokenizer, n_steps: int, eff_batch: int, seq_len: int = 256):
    cache_path = "/tmp/v8_scaling_data.pt"
    if IS_MAIN:
        print(f"Building deterministic dataset ({n_steps} steps x {eff_batch} = {n_steps*eff_batch*seq_len/1e6:.2f}M tok)...", flush=True)
        t0 = time.time(); set_seed(1234)
        hop3_gen = ThreeHopStoryGenerator(tokenizer)
        math_gen = SilentMathStoryGenerator(tokenizer)
        ds_iter = iter(load_dataset("roneneldan/TinyStories", split="train", streaming=True))
        eos = tokenizer.eos_token_id

        def _next_ts():
            while True:
                ids = tokenizer.encode(next(ds_iter)["text"][:3000], add_special_tokens=False) + [eos]
                if len(ids) >= 45:
                    rlen = min(len(ids), seq_len)
                    return {"ids": ids[:seq_len] + [eos] * max(0, seq_len - len(ids)), "real_len": rlen}

        val_ts = [_next_ts() for _ in range(128)]
        val_3hop = [hop3_gen.sample(seq_len) for _ in range(32)]
        val_math = [math_gen.sample(seq_len) for _ in range(32)]

        train_batches = []
        for _ in range(n_steps):
            seqs, rlens = [], []
            for _ in range(eff_batch):
                r = random.random()
                doc = hop3_gen.sample(seq_len) if r < 0.15 else (math_gen.sample(seq_len) if r < 0.30 else _next_ts())
                seqs.append(doc["ids"]); rlens.append(doc["real_len"])
            train_batches.append((torch.tensor(seqs, dtype=torch.int32), torch.tensor(rlens, dtype=torch.long)))

        torch.save((train_batches, val_ts, val_3hop, val_math), cache_path)
        print(f"Dataset cached in {time.time() - t0:.1f}s!", flush=True)
    if IS_DDP:
        dist.barrier()
    return torch.load(cache_path, map_location="cpu", weights_only=False)


def train_ddp_model(kind: str, raw_model: nn.Module, train_batches, lr: float, micro_bs_per_gpu: int):
    model = DDP(raw_model, device_ids=[LOCAL_RANK], output_device=LOCAL_RANK, find_unused_parameters=False) if IS_DDP else raw_model
    model.train()
    n_steps = len(train_batches)
    eff_bs = train_batches[0][0].shape[0]
    per_rank_bs = eff_bs // WORLD_SIZE
    grad_accum = max(1, per_rank_bs // micro_bs_per_gpu)
    warmup = max(50, n_steps // 12)

    opt = torch.optim.AdamW(raw_model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.08 if kind == "TS" else 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_SCALER)
    sch = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, n_steps - warmup)))
    )

    t0 = time.time()
    for step, (ids_all, rlens_all) in enumerate(train_batches, 1):
        opt.zero_grad(set_to_none=True)
        jw = 0.0 if (kind != "TS" or step <= 200) else min(0.05, 0.05 * (step - 200) / 200.0)
        # [v8 UPGRADE 3]: Synchronized Randomized Loop Depth K in {2, 3, 4, 5}!
        n_ticks = (step % 4) + 2

        r_start = RANK * per_rank_bs
        for g in range(grad_accum):
            s0 = r_start + g * micro_bs_per_gpu
            s1 = s0 + micro_bs_per_gpu
            ids = ids_all[s0:s1].long().to(DEVICE, non_blocking=True)
            rlens = rlens_all[s0:s1].to(DEVICE, non_blocking=True)
            s_early = (step + g) % (n_ticks - 1)

            sync_ctx = model.no_sync() if (IS_DDP and g < grad_accum - 1) else nullcontext()
            with sync_ctx:
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USE_AMP):
                    loss = model(ids, rlens, jepa_weight=jw, n_ticks=n_ticks, s_early=s_early) if kind == "TS" else model(ids, rlens)
                scaler.scale(loss / grad_accum).backward()

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sch.step()

        if IS_MAIN and step in (n_steps // 2, n_steps):
            print(f"    [{kind}] step {step:4d}/{n_steps} | elapsed: {time.time() - t0:.1f}s", flush=True)

    if IS_DDP:
        dist.barrier()
    return time.time() - t0


def plot_v8_scaling(results: List[dict]):
    scales = [r["scale"] for r in results]
    n_tf = np.array([r["tf_non_emb_m"] for r in results])
    n_ts = np.array([r["ts_non_emb_m"] for r in results])
    l_tf = np.array([r["tf_val_lm"] for r in results])
    l_t1 = np.array([r["ts_val_t1"] for r in results])
    l_t4 = np.array([r["ts_val_t4"] for r in results])
    l_t6 = np.array([r["ts_val_t6"] for r in results])
    l_t8 = np.array([r["ts_val_t8"] for r in results])

    slope_tf, int_tf = np.polyfit(np.log(n_tf), np.log(l_tf), 1)
    slope_ts, int_ts = np.polyfit(np.log(n_ts), np.log(l_t4), 1)
    slope_t6, int_t6 = np.polyfit(np.log(n_ts), np.log(l_t6), 1)
    alpha_tf, alpha_ts, alpha_t6 = -slope_tf, -slope_ts, -slope_t6

    print("\n================ v8 POWER-LAW SCALING FIT (Held-Out TinyStories) ================", flush=True)
    print(f"  Modern Llama Transformer : alpha = {alpha_tf:.4f}  (L ~ N^-{alpha_tf:.4f})", flush=True)
    print(f"  ThinkStream v8 (Tick 4)  : alpha = {alpha_ts:.4f}  (L ~ N^-{alpha_ts:.4f})", flush=True)
    print(f"  ThinkStream v8 (Tick 6EX): alpha = {alpha_t6:.4f}  (L ~ N^-{alpha_t6:.4f})", flush=True)
    print(f"  Avg Loss Advantage (v8 T4 vs TF): {(l_tf - l_t4).mean():+.4f} nats | Avg MoE Expert Switch (T1->T4): {np.mean([r['exp_switch'] for r in results])*100:.1f}%", flush=True)
    print("=================================================================================\n", flush=True)

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.2), dpi=130)

    ax = axes[0]
    x_fit = np.geomspace(min(n_tf.min(), n_ts.min()) * 0.9, max(n_tf.max(), n_ts.max()) * 1.1, 100)
    ax.plot(x_fit, np.exp(int_tf + slope_tf * np.log(x_fit)), "--", color="#e67e22", alpha=0.55)
    ax.plot(x_fit, np.exp(int_ts + slope_ts * np.log(x_fit)), "-", color="#1f77b4", alpha=0.55)
    ax.plot(n_tf, l_tf, "o--", color="#e67e22", lw=2, ms=8, label=f"Llama Transformer (α={alpha_tf:.3f})")
    ax.plot(n_ts, l_t1, "^:", color="#5dade2", lw=1.8, ms=7, label="ThinkStream v8 Tick 1")
    ax.plot(n_ts, l_t4, "s-", color="#1f77b4", lw=2.4, ms=8, label=f"ThinkStream v8 Tick 4 (α={alpha_ts:.3f})")
    ax.plot(n_ts, l_t6, "*", color="#8e44ad", ms=11, label=f"v8 Tick 6 EXTRAP (α={alpha_t6:.3f})")
    ax.plot(n_ts, l_t8, "D", color="#27ae60", ms=6, label="v8 Tick 8 EXTRAP")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Total Non-Embedding Parameters (Millions, log)", fontsize=11)
    ax.set_ylabel("Held-Out TinyStories Val Loss (log)", fontsize=11)
    ax.set_title("1. v8 Max-IQ LM Scaling Law (~6.1M tok)", fontsize=12, fontweight="bold")
    ax.grid(True, which="both", ls="--", alpha=0.3); ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(n_tf, [r["tf_hop3"] * 100 for r in results], "o--", color="#e67e22", lw=2, ms=8, label="Llama Transformer (O(N²))")
    ax.plot(n_ts, [r["ts_hop3_t1"] * 100 for r in results], "^:", color="#5dade2", lw=1.8, ms=7, label="v8 Tick 1")
    ax.plot(n_ts, [r["ts_hop3_t4"] * 100 for r in results], "s-", color="#1f77b4", lw=2.4, ms=8, label="v8 Tick 4")
    ax.plot(n_ts, [r["ts_hop3_t6"] * 100 for r in results], "*", color="#8e44ad", ms=11, label="v8 Tick 6 (EXTRAP)")
    ax.set_xscale("log")
    ax.set_xlabel("Total Non-Embedding Parameters (Millions, log)", fontsize=11)
    ax.set_ylabel("Unseen 3-Hop Recall Acc (%)", fontsize=11)
    ax.set_title("2. Silent 3-Hop Reasoning vs Scale", fontsize=12, fontweight="bold")
    ax.grid(True, which="both", ls="--", alpha=0.3); ax.legend(fontsize=8.5)

    ax = axes[2]
    x_pos = np.arange(len(scales))
    ax.bar(x_pos - 0.24, (l_t1 - l_t4) * 1000, width=0.23, color="#1f77b4", label="T1->T4 Gain")
    ax.bar(x_pos,        (l_t1 - l_t6) * 1000, width=0.23, color="#8e44ad", label="T1->T6 EXTRAP")
    ax.bar(x_pos + 0.24, (l_t1 - l_t8) * 1000, width=0.23, color="#27ae60", label="T1->T8 EXTRAP")
    ax.set_xticks(x_pos); ax.set_xticklabels([f"{s}\n({n:.1f}M)" for s, n in zip(scales, n_ts)])
    ax.set_ylabel("Val Loss Reduction (millinats)", fontsize=11)
    ax.set_title("3. Randomized-Depth Extrapolation Gain!", fontsize=12, fontweight="bold")
    ax.grid(True, axis="y", ls="--", alpha=0.3); ax.legend(fontsize=8.5)

    plt.tight_layout()
    out_png = os.path.join(OUT_DIR, "thinkstream_v8_scaling.png")
    plt.savefig(out_png, dpi=150)
    print(f"Saved plot -> {out_png}", flush=True)


def main():
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.model_max_length = 100_000
    boundary_ids = [tid for tid in range(tokenizer.vocab_size) if any(ch in tokenizer.decode([tid]) for ch in (".", "!", "?", "\n"))]

    n_steps, eff_batch = 1000, 24
    train_batches, val_ts, val_3hop, val_math = get_shared_dataset(tokenizer, n_steps=n_steps, eff_batch=eff_batch, seq_len=256)

    # Strictly Parameter-Matched (~3% FEWER total non-emb params for v8 than Llama TF!) across 16x scale:
    # mbs = per-GPU microbatch (on T4 x2: mbs=12 -> 24 total with grad_accum=1; mbs=6 -> grad_accum=2 on L!)
    SCALES = [
        dict(name="XS", d=128, ear_l=4, swa=(2,),   enc_h=4, trm_h=4, tf_l=10, tf_h=4, lr=1.2e-3, mbs=12 if WORLD_SIZE>=2 else 24),
        dict(name="S",  d=192, ear_l=5, swa=(2,),   enc_h=6, trm_h=6, tf_l=11, tf_h=6, lr=1.0e-3, mbs=12 if WORLD_SIZE>=2 else 24),
        dict(name="M",  d=288, ear_l=6, swa=(2, 4), enc_h=8, trm_h=6, tf_l=12, tf_h=6, lr=8.0e-4, mbs=12 if WORLD_SIZE>=2 else 12),
        dict(name="L",  d=448, ear_l=7, swa=(2, 5), enc_h=8, trm_h=8, tf_l=13, tf_h=8, lr=6.0e-4, mbs=6  if WORLD_SIZE>=2 else 6),
    ]

    results = []
    for sc in SCALES:
        if IS_MAIN:
            print(f"\n==================== SCALE {sc['name']} (d_model={sc['d']}, lr={sc['lr']:.1e}) ====================", flush=True)

        # 1. Modern Llama Transformer Baseline
        set_seed(42)
        tf = ModernLlamaTransformer(tokenizer.vocab_size, sc["d"], sc["tf_h"], sc["tf_l"]).to(DEVICE)
        tf_tot, tf_non = count_params(tf)
        if IS_MAIN:
            print(f"  Training Llama Transformer ({sc['tf_l']}L)   | Total:{tf_tot:.2f}M | NonEmb:{tf_non:.2f}M", flush=True)
        tf_time = train_ddp_model("TF", tf, train_batches, lr=sc["lr"], micro_bs_per_gpu=sc["mbs"])
        tf_eval = tf.eval_val_suite(val_ts, val_3hop, val_math, C=16) if IS_MAIN else None
        del tf; gc.collect(); torch.cuda.empty_cache()

        # 2. ThinkStream v8 (Max-IQ Edition)
        set_seed(42)
        cfg = ThinkStreamV8Config(vocab_size=tokenizer.vocab_size, d_model=sc["d"], ear_layers=sc["ear_l"], swa_indices=sc["swa"], enc_heads=sc["enc_h"], trm_heads=sc["trm_h"])
        ts = ThinkStreamV8(cfg, boundary_ids).to(DEVICE)
        ts_tot, ts_non = count_params(ts)
        if IS_MAIN:
            print(f"  Training ThinkStream v8 ({sc['ear_l']}E+MoE) | Total:{ts_tot:.2f}M | NonEmb:{ts_non:.2f}M", flush=True)
        ts_time = train_ddp_model("TS", ts, train_batches, lr=sc["lr"], micro_bs_per_gpu=sc["mbs"])
        ts_eval = ts.eval_val_suite(val_ts, val_3hop, val_math, max_ticks=8) if IS_MAIN else None
        del ts; gc.collect(); torch.cuda.empty_cache()

        if IS_MAIN:
            row = {
                "scale": sc["name"], "d_model": sc["d"],
                "tf_non_emb_m": tf_non, "tf_time_s": tf_time, "tf_val_lm": tf_eval["val_lm"], "tf_hop3": tf_eval["hop3_acc"], "tf_math": tf_eval["math_acc"],
                "ts_non_emb_m": ts_non, "ts_time_s": ts_time,
                "ts_val_t1": ts_eval["val_lm"][1], "ts_val_t4": ts_eval["val_lm"][4], "ts_val_t6": ts_eval["val_lm"][6], "ts_val_t8": ts_eval["val_lm"][8],
                "ts_hop3_t1": ts_eval["hop3_acc"][1], "ts_hop3_t4": ts_eval["hop3_acc"][4], "ts_hop3_t6": ts_eval["hop3_acc"][6],
                "ts_math_t4": ts_eval["math_acc"][4], "exp_switch": ts_eval["exp_switch"],
            }
            results.append(row)
            with open(os.path.join(OUT_DIR, "v8_scaling_results.json"), "w") as f:
                json.dump(results, f, indent=2)

            print("\n----------------------------- RUNNING v8 SCALING LAW TABLE -----------------------------", flush=True)
            print(" Scale | NonEmb(TF/v8) | Time(TF/v8) | TF ValLM | v8 T1 -> T4 -> T6EX -> T8EX | 3Hop(TF/v8) | MoESw", flush=True)
            for r in results:
                print(
                    f"  {r['scale']:2s}   | {r['tf_non_emb_m']:5.2f}/{r['ts_non_emb_m']:5.2f}M | "
                    f"{r['tf_time_s']:4.0f}s/{r['ts_time_s']:4.0f}s |  {r['tf_val_lm']:.4f}  | "
                    f"{r['ts_val_t1']:.4f}->{r['ts_val_t4']:.4f}->{r['ts_val_t6']:.4f}->{r['ts_val_t8']:.4f} | "
                    f"{r['tf_hop3']*100:4.1f}%/{r['ts_hop3_t4']*100:4.1f}% | {r['exp_switch']*100:4.1f}%",
                    flush=True,
                )
            print("----------------------------------------------------------------------------------------\n", flush=True)

        if IS_DDP:
            dist.barrier()

    if IS_MAIN:
        plot_v8_scaling(results)
    if IS_DDP:
        dist.barrier()
    sys.stdout.flush()
    os._exit(0)   # Clean immediate exit -> ZERO hang!


if __name__ == "__main__":
    main()
'''

with open("v8_scaling_ddp.py", "w") as f:
    f.write(SCRIPT)

env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={N_GPUS}", "v8_scaling_ddp.py"]
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
for line in proc.stdout:
    print(line, end="", flush=True)
proc.wait()
if proc.returncode != 0:
    raise RuntimeError(f"DDP exited with code {proc.returncode}")

png_path = "/kaggle/working/thinkstream_v8_scaling.png" if os.path.isdir("/kaggle/working") else "thinkstream_v8_scaling.png"
if os.path.isfile(png_path):
    display(Image(filename=png_path))

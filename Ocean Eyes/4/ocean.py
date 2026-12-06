# =============================================================================
# SECTION 1: KAGGLE SETUP (v7.1 GROKKING PUSH + TICK 1->8 EXTRAPOLATION PROBE)
# =============================================================================
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import sys
import subprocess

for pkg in ("datasets", "transformers"):
    try:
        __import__(pkg)
    except ImportError:
        print(f"Installing {pkg}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import gc
import math
import time
import random
from dataclasses import dataclass
from typing import Optional, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from datasets import load_dataset
from transformers import AutoTokenizer

gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

torch.manual_seed(42)
random.seed(42)

N_GPUS = torch.cuda.device_count() if torch.cuda.is_available() else 0
if N_GPUS >= 2:
    DEV_V7 = "cuda:0"
    DEV_TF = "cuda:1"
elif N_GPUS == 1:
    DEV_V7 = "cuda:0"
    DEV_TF = "cuda:0"
else:
    DEV_V7 = "cpu"
    DEV_TF = "cpu"

if N_GPUS >= 1:
    major, _ = torch.cuda.get_device_capability(0)
    gpu_name = torch.cuda.get_device_name(0)
    if major >= 8:
        USE_AMP, AMP_DTYPE, USE_SCALER = True, torch.bfloat16, False
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    elif major >= 7:
        USE_AMP, AMP_DTYPE, USE_SCALER = True, torch.float16, True
    else:
        USE_AMP, AMP_DTYPE, USE_SCALER = False, torch.float32, False
else:
    gpu_name = "CPU"
    USE_AMP, AMP_DTYPE, USE_SCALER = False, torch.float32, False

print(f"Kaggle GPUs: {N_GPUS}x {gpu_name} | v7.1->{DEV_V7}, TF->{DEV_TF} | AMP:{USE_AMP} ({AMP_DTYPE}) | Scaler:{USE_SCALER}")


# =============================================================================
# SECTION 2: CONFIG, 3-HOP & SILENT-MATH GENERATORS, THOUGHT SEGMENTER
# =============================================================================
@dataclass
class ThinkStreamV7Config:
    vocab_size: int = 50257
    d_model: int = 384
    min_chunk_size: int = 6
    max_chunk_size: int = 32

    ear_layers: int = 3
    enc_heads: int = 8
    delta_block_size: int = 32

    n_steer_slots: int = 24
    n_horizon_slots: int = 8

    n_index_tags: int = 4
    top_k_pages: int = 2

    trm_heads: int = 6
    n_outer_steps: int = 4        # Trained on 4 ticks -> Extrapolated up to 8 ticks!
    n_inner_steps: int = 1
    think_tax: float = 0.05       # (Kept for checkpoint compatibility)
    max_tok_gain_tax: float = 0.15  # [v7.1 FIX]: Max-token gain threshold for Gate 1!

    use_jepa: bool = True
    jepa_max_weight: float = 0.05
    jepa_warmup_start: int = 250
    jepa_warmup_end: int = 500

    pause_pos_weight: float = 6.0
    dropout: float = 0.1

    @property
    def n_workspace_slots(self) -> int:
        return self.n_steer_slots + self.n_horizon_slots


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
        self.tok = tokenizer
        self.eos = tokenizer.eos_token_id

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
        if random.random() < 0.5:
            owner, obj, final_ch, loc, spot = A, obj1, C, loc1, spot1
        else:
            owner, obj, final_ch, loc, spot = D, obj2, F_ch, loc2, spot2

        cue = f" At the end of the day, {owner} really wanted the {obj} back."
        parts = [
            (f" The {obj} ended up with", False),
            (f" {final_ch}", True),
            (" in the", False),
            (f" {loc}", True),
            (" inside the", False),
            (f" {spot}", True),
            (".", False),
        ]

        ids = self.tok.encode(setup_story + cue, add_special_tokens=False)
        payoff_start = len(ids)
        ans_pos = []
        for txt, is_ans in parts:
            t_ids = self.tok.encode(txt, add_special_tokens=False)
            if is_ans:
                ans_pos.extend(range(len(ids), len(ids) + len(t_ids)))
            ids.extend(t_ids)
        payoff_end = len(ids)
        ids.append(self.eos)

        real_len = min(len(ids), seq_len)
        padded = ids[:seq_len] + [self.eos] * max(0, seq_len - len(ids))
        return {
            "ids": padded,
            "real_len": real_len,
            "payoff_span": (payoff_start, min(payoff_end, real_len)),
            "ans_pos": [p for p in ans_pos if p < real_len],
        }


class SilentMathStoryGenerator:
    CHARS = ["Lily", "Sam", "Mia", "Ben", "Tom", "Anna", "Leo", "Max", "Jack", "Lucy", "Emma", "Zoe"]
    ITEMS = ["apples", "marbles", "stickers", "shells", "berries", "acorns", "pebbles", "coins", "buttons", "beads"]
    STEP_WORDS = ["First", "Next", "Then", "Finally"]

    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.eos = tokenizer.eos_token_id

    def sample(self, seq_len: int = 256):
        name, friend = random.sample(self.CHARS, 2)
        item = random.choice(self.ITEMS)
        val = random.randint(2, 16)
        n_ops = random.choice([2, 3, 4])

        lines = [f"One sunny morning, {name} started with {val} shiny {item} in a small bag."]
        for idx in range(n_ops):
            w = self.STEP_WORDS[idx]
            r = random.random()
            if val <= 35 and r < 0.30:
                val *= 2
                lines.append(f"{w}, {name} magically doubled the pile of {item}.")
            elif val >= 5 and r < 0.65:
                k = random.randint(1, min(12, val - 1))
                val -= k
                lines.append(f"{w}, {name} gave {k} {item} to {friend}.")
            else:
                k = random.randint(1, min(15, 95 - val))
                val += k
                lines.append(f"{w}, {name} found {k} more {item} along the path.")

        cue = f"{name} sat down quietly on the grass and counted every single piece carefully."
        story_prefix = " ".join(lines + [cue])

        ids = self.tok.encode(story_prefix, add_special_tokens=False)
        payoff_start = len(ids)
        ids.extend(self.tok.encode(f" Now {name} had exactly", add_special_tokens=False))
        ans_ids = self.tok.encode(f" {val}", add_special_tokens=False)
        ans_pos = list(range(len(ids), len(ids) + len(ans_ids)))
        ids.extend(ans_ids)
        ids.extend(self.tok.encode(f" {item}.", add_special_tokens=False))
        payoff_end = len(ids)
        ids.append(self.eos)

        real_len = min(len(ids), seq_len)
        padded = ids[:seq_len] + [self.eos] * max(0, seq_len - len(ids))
        return {
            "ids": padded,
            "real_len": real_len,
            "payoff_span": (payoff_start, min(payoff_end, real_len)),
            "ans_pos": [p for p in ans_pos if p < real_len],
        }


class ThoughtSegmenter:
    def __init__(self, tokenizer, min_len: int = 6, max_len: int = 32):
        self.min_len = min_len
        self.max_len = max_len
        self.eos_id = tokenizer.eos_token_id
        self.sent_end_ids, self.clause_ids = set(), set()

        clause_words = {" and", " but", " because", " so", " when", " while", " then"}
        for tid in range(tokenizer.vocab_size):
            txt = tokenizer.decode([tid])
            if any(ch in txt for ch in (".", "!", "?", "\n")):
                self.sent_end_ids.add(tid)
            elif any(ch in txt for ch in (",", ";", ":", '"', "—")) or txt.lower() in clause_words:
                self.clause_ids.add(tid)

    def segment_sequence(self, seq: List[int], real_len: int, deterministic: bool = False) -> List[Tuple[int, int]]:
        spans, start = [], 0
        for pos in range(real_len):
            tok = seq[pos]
            cur_len = pos - start + 1
            must_split = (pos == real_len - 1) or (cur_len >= self.max_len) or (tok == self.eos_id)
            should_split = False
            if must_split:
                should_split = True
            elif cur_len >= self.min_len:
                if tok in self.sent_end_ids:
                    should_split = True if deterministic else (random.random() < 0.88)
                elif not deterministic and tok in self.clause_ids and cur_len >= 9:
                    should_split = (random.random() < 0.25)
                elif not deterministic:
                    should_split = (random.random() < 0.015)
            if should_split:
                spans.append((start, pos + 1))
                start = pos + 1
        if len(spans) < 2:
            mid = max(1, real_len // 2)
            spans = [(0, mid), (mid, real_len)]
        return spans

    def pack_batch(self, input_ids: torch.Tensor, real_lens: List[int], deterministic: bool = False) -> dict:
        B, T = input_ids.shape
        C_max = self.max_len
        ids_cpu = input_ids.cpu()
        all_spans = [self.segment_sequence(ids_cpu[b].tolist(), real_lens[b], deterministic=deterministic) for b in range(B)]
        P_max = max(len(sp) for sp in all_spans) - 1

        past_page_idx = torch.zeros(B, P_max, C_max, dtype=torch.long)
        past_page_pad = torch.ones(B, P_max, C_max, dtype=torch.bool)
        boundary_idx = torch.zeros(B, P_max, dtype=torch.long)

        dec_in_pos = torch.zeros(B, P_max, C_max, dtype=torch.long)
        target_ids = torch.full((B, P_max, C_max), -100, dtype=torch.long)
        pause_targets = torch.zeros(B, P_max, C_max, dtype=torch.float32)
        target_valid_mask = torch.zeros(B, P_max, C_max, dtype=torch.bool)
        chunk_valid_mask = torch.zeros(B, P_max, dtype=torch.bool)
        chunk0_mask = torch.zeros(B, T - 1, dtype=torch.bool)
        chunks_1n_mask = torch.zeros(B, T - 1, dtype=torch.bool)
        all_real_mask = torch.zeros(B, T - 1, dtype=torch.bool)

        for b, spans in enumerate(all_spans):
            all_real_mask[b, : max(0, real_lens[b] - 1)] = True
            c0_end = spans[0][1]
            if c0_end > 1:
                chunk0_mask[b, : c0_end - 1] = True
            if real_lens[b] - 1 > c0_end - 1:
                chunks_1n_mask[b, c0_end - 1 : real_lens[b] - 1] = True

            n_pred = len(spans) - 1
            for p in range(P_max):
                if p < n_pred:
                    ps, pe = spans[p]
                    pl = pe - ps
                    past_page_idx[b, p, :pl] = torch.arange(ps, pe)
                    past_page_pad[b, p, :pl] = False
                    boundary_idx[b, p] = pe - 1

                    ts, te = spans[p + 1]
                    tl = te - ts
                    dec_in_pos[b, p, :tl] = torch.arange(ts - 1, te - 1)
                    target_ids[b, p, :tl] = ids_cpu[b, ts:te]
                    pause_targets[b, p, tl - 1] = 1.0
                    target_valid_mask[b, p, :tl] = True
                    chunk_valid_mask[b, p] = True
                else:
                    past_page_pad[b, p, 0] = False

        dev = input_ids.device
        return {
            "past_page_idx": past_page_idx.to(dev),
            "past_page_pad": past_page_pad.to(dev),
            "boundary_idx": boundary_idx.to(dev),
            "dec_in_pos": dec_in_pos.to(dev),
            "target_ids": target_ids.to(dev),
            "pause_targets": pause_targets.to(dev),
            "target_valid_mask": target_valid_mask.to(dev),
            "chunk_valid_mask": chunk_valid_mask.to(dev),
            "chunk0_mask": chunk0_mask.to(dev),
            "chunks_1n_mask": chunks_1n_mask.to(dev),
            "all_real_mask": all_real_mask.to(dev),
            "all_spans": all_spans,
        }


# =============================================================================
# SECTION 3: STAGE 1A & 1B — 3-LAYER DELTANET EARS + TIMELESS HIPPOCAMPUS
# =============================================================================
class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        return (x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden: int, dropout: float = 0.0):
        super().__init__()
        self.w12 = nn.Linear(d_model, 2 * hidden, bias=False)
        self.w3 = nn.Linear(hidden, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.drop(self.w3(F.silu(a) * b))


class GatedDeltaNetBlock(nn.Module):
    def __init__(self, cfg: ThinkStreamV7Config, emit_workspace: bool = False):
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.enc_heads
        self.head_dim = cfg.d_model // cfg.enc_heads
        self.block_size = cfg.delta_block_size
        self.n_slots = cfg.n_workspace_slots
        self.emit_workspace = emit_workspace

        self.norm1 = RMSNorm(cfg.d_model)
        self.qkv_proj = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.alpha_proj = nn.Linear(cfg.d_model, cfg.enc_heads)
        self.beta_proj = nn.Linear(cfg.d_model, cfg.enc_heads)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, hidden=int(cfg.d_model * 8 / 3), dropout=cfg.dropout)

        if emit_workspace:
            self.ws_queries = nn.Parameter(
                torch.randn(cfg.enc_heads, cfg.n_workspace_slots, self.head_dim) * 0.02
            )
            self.ws_proj = nn.Sequential(RMSNorm(cfg.d_model), nn.Linear(cfg.d_model, cfg.d_model))

    def reset_gate_biases(self):
        biases = torch.linspace(1.5, 6.2, self.n_heads, device=self.alpha_proj.bias.device)
        with torch.no_grad():
            self.alpha_proj.bias.copy_(biases)
            self.beta_proj.bias.fill_(-1.0)

    def read_workspace(self, state: torch.Tensor) -> torch.Tensor:
        q_ws = F.normalize(self.ws_queries.float(), p=2, dim=-1, eps=1e-6)
        ws = torch.matmul(q_ws.unsqueeze(0), state.float().transpose(-1, -2))
        B = ws.shape[0]
        raw = ws.permute(0, 2, 1, 3).reshape(B, self.n_slots, self.d_model).to(self.ws_queries.dtype)
        return self.ws_proj(raw)

    def _chunk_parallel_scan(self, q, k, v, alpha, beta, S, need_all_ws: bool, out_dtype):
        B, L, H, dh = q.shape
        Bc = self.block_size
        Nc = L // Bc

        q_c = q.permute(0, 2, 1, 3).reshape(B, H, Nc, Bc, dh)
        k_c = k.permute(0, 2, 1, 3).reshape(B, H, Nc, Bc, dh)
        v_c = v.permute(0, 2, 1, 3).reshape(B, H, Nc, Bc, dh)
        a_c = alpha.permute(0, 2, 1).reshape(B, H, Nc, Bc).clamp(min=1e-5)
        b_c = beta.permute(0, 2, 1).reshape(B, H, Nc, Bc)

        log_g = torch.cumsum(torch.log(a_c), dim=-1)
        g = torch.exp(log_g)
        diff = log_g.unsqueeze(-1) - log_g.unsqueeze(-2)
        strict_lower = torch.tril(torch.ones(Bc, Bc, device=q.device, dtype=torch.bool), diagonal=-1)
        incl_lower = torch.tril(torch.ones(Bc, Bc, device=q.device, dtype=torch.bool), diagonal=0)
        G_strict = torch.exp(diff.masked_fill(~strict_lower, -1e9))
        G_incl = torch.exp(diff.masked_fill(~incl_lower, -1e9))

        KK = torch.matmul(k_c, k_c.transpose(-1, -2))
        eye = torch.eye(Bc, device=q.device, dtype=torch.float32)
        A = eye + b_c.unsqueeze(-1) * G_strict * KK

        U_0 = torch.linalg.solve_triangular(A, b_c.unsqueeze(-1) * v_c, upper=False, unitriangular=True)
        W_0 = torch.linalg.solve_triangular(A, (b_c * g).unsqueeze(-1) * k_c, upper=False, unitriangular=True)
        M_all = G_incl * torch.matmul(q_c, k_c.transpose(-1, -2))
        decay_to_end = torch.exp(log_g[..., -1:] - log_g)
        g_last = g[..., -1].unsqueeze(-1).unsqueeze(-1)

        if need_all_ws:
            Q_ws = F.normalize(self.ws_queries.float(), p=2, dim=-1, eps=1e-6)
            K_Qws_all = torch.matmul(k_c, Q_ws.transpose(-1, -2).unsqueeze(0).unsqueeze(2))
            ws_chunks = []

        out_chunks = []
        for c in range(Nc):
            S_T = S.transpose(-1, -2)
            U_c = U_0[:, :, c] - torch.matmul(W_0[:, :, c], S_T)
            O_c = g[:, :, c].unsqueeze(-1) * torch.matmul(q_c[:, :, c], S_T) + torch.matmul(M_all[:, :, c], U_c)
            out_chunks.append(O_c)

            if need_all_ws:
                M_slots = self.n_slots
                carry_ws = torch.matmul(Q_ws.unsqueeze(0), S_T)
                outer_s = K_Qws_all[:, :, c].unsqueeze(-1) * U_c.unsqueeze(-2)
                intra_ws = torch.matmul(
                    G_incl[:, :, c], outer_s.reshape(B, H, Bc, M_slots * dh)
                ).view(B, H, Bc, M_slots, dh)
                ws_c = g[:, :, c].unsqueeze(-1).unsqueeze(-1) * carry_ws.unsqueeze(2) + intra_ws
                ws_chunks.append(ws_c.to(out_dtype))

            K_scaled = k_c[:, :, c] * decay_to_end[:, :, c].unsqueeze(-1)
            S = g_last[:, :, c] * S + torch.matmul(U_c.transpose(-1, -2), K_scaled)

        out = torch.cat(out_chunks, dim=2).permute(0, 2, 1, 3).reshape(B, L, self.d_model).to(out_dtype)
        raw_ws_all = None
        if need_all_ws:
            raw_ws_all = torch.cat(ws_chunks, dim=2).permute(0, 2, 3, 1, 4).reshape(B, L, self.n_slots, self.d_model)
        return out, S, raw_ws_all

    def _sequential_scan(self, q, k, v, alpha, beta, S, out_dtype):
        B, L, H, dh = q.shape
        outputs = []
        a = alpha.view(B, L, H, 1, 1)
        b = beta.view(B, L, H, 1, 1)
        for t in range(L):
            S_dec = a[:, t] * S
            v_old = torch.matmul(S_dec, k[:, t].unsqueeze(-1)).squeeze(-1)
            delta = v[:, t] - v_old
            S = S_dec + b[:, t] * torch.matmul(delta.unsqueeze(-1), k[:, t].unsqueeze(-2))
            outputs.append(torch.matmul(S, q[:, t].unsqueeze(-1)).squeeze(-1))
        return torch.stack(outputs, dim=1).reshape(B, L, self.d_model).to(out_dtype), S

    def forward(self, x: torch.Tensor, state=None, boundary_idx=None):
        B, L, D = x.shape
        H, dh = self.n_heads, self.head_dim

        h = self.norm1(x)
        q, k, v = self.qkv_proj(h).chunk(3, dim=-1)

        with torch.amp.autocast("cuda", enabled=False):
            q = F.normalize(q.float().view(B, L, H, dh), p=2, dim=-1, eps=1e-6)
            k = F.normalize(k.float().view(B, L, H, dh), p=2, dim=-1, eps=1e-6)
            v = v.float().view(B, L, H, dh)
            alpha = torch.sigmoid(self.alpha_proj(h).float())
            beta = torch.sigmoid(self.beta_proj(h).float())
            S = torch.zeros(B, H, dh, dh, device=x.device, dtype=torch.float32) if state is None else state.float()

            need_all_ws = self.emit_workspace and (boundary_idx is not None)
            if L >= self.block_size and (L % self.block_size == 0):
                out, S, raw_ws_all = self._chunk_parallel_scan(q, k, v, alpha, beta, S, need_all_ws, x.dtype)
            else:
                out, S = self._sequential_scan(q, k, v, alpha, beta, S, x.dtype)
                raw_ws_all = None

        x = x + self.out_proj(out)
        x = x + self.ffn(self.norm2(x))

        workspaces = None
        if need_all_ws and raw_ws_all is not None:
            idx_exp = boundary_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, self.n_slots, D)
            workspaces = self.ws_proj(torch.gather(raw_ws_all, dim=1, index=idx_exp))
        return x, S, workspaces


class FastDeltaNetEars(nn.Module):
    def __init__(self, cfg: ThinkStreamV7Config):
        super().__init__()
        self.layers = nn.ModuleList([
            GatedDeltaNetBlock(cfg, emit_workspace=(i == cfg.ear_layers - 1))
            for i in range(cfg.ear_layers)
        ])
        self.final_norm = RMSNorm(cfg.d_model)

    def forward(self, x: torch.Tensor, states=None, boundary_idx=None):
        new_states, workspaces, h = [], None, x
        for i, layer in enumerate(self.layers):
            st = None if states is None else states[i]
            h, new_st, ws = layer(h, state=st, boundary_idx=boundary_idx)
            new_states.append(new_st)
            if ws is not None:
                workspaces = ws
        h = self.final_norm(h)
        live_ws = self.layers[-1].read_workspace(new_states[-1])
        return h, new_states, workspaces, live_ws


class ContentPurePageEncoder(nn.Module):
    def __init__(self, cfg: ThinkStreamV7Config):
        super().__init__()
        self.pos_emb = nn.Embedding(cfg.max_chunk_size, cfg.d_model)
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = nn.MultiheadAttention(cfg.d_model, cfg.trm_heads, dropout=cfg.dropout, batch_first=True)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, hidden=int(cfg.d_model * 8 / 3), dropout=cfg.dropout)
        self.final_norm = RMSNorm(cfg.d_model)

    def forward(self, page_embs: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        orig_shape = page_embs.shape
        C, D = orig_shape[-2], orig_shape[-1]
        x = page_embs.reshape(-1, C, D)
        pm = pad_mask.reshape(-1, C)

        x = x + self.pos_emb(torch.arange(C, device=x.device)).unsqueeze(0)
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, key_padding_mask=pm, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        x = self.final_norm(x).masked_fill(pm.unsqueeze(-1), 0.0)
        return x.view(orig_shape)


class MultiTagContentPooler(nn.Module):
    def __init__(self, d_model: int, n_tags: int = 4):
        super().__init__()
        self.pool_queries = nn.Parameter(torch.randn(n_tags, d_model) * 0.02)
        self.out_proj = nn.Sequential(RMSNorm(d_model), nn.Linear(d_model, d_model))

    def forward(self, page_content: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(page_content.float(), self.pool_queries.float().transpose(-1, -2)) / math.sqrt(page_content.shape[-1])
        scores = scores.masked_fill(pad_mask.unsqueeze(-1), -1e4)
        weights = F.softmax(scores, dim=-2).to(page_content.dtype)
        return self.out_proj(torch.matmul(weights.transpose(-1, -2), page_content))


class DeadlockFreeHippocampalRetriever(nn.Module):
    def __init__(self, cfg: ThinkStreamV7Config):
        super().__init__()
        self.top_k = cfg.top_k_pages
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.raw_ior = nn.Parameter(torch.tensor(1.5))

    def ior_strength(self) -> torch.Tensor:
        return F.softplus(self.raw_ior)

    def retrieve_causal_batch(self, query, index_tags, pages, page_pad_mask, visit_counts):
        B, P, C, D = pages.shape
        K_tags = index_tags.shape[2]
        imm_pages, imm_pads = pages, page_pad_mask

        tag_scores = torch.einsum("bpd,bjkd->bpjk", self.q_proj(query).float(), self.k_proj(index_tags).float()) / math.sqrt(D)
        ior_pen = self.ior_strength().float() * visit_counts.float()
        strict_past = torch.triu(torch.ones(P, P, device=query.device, dtype=torch.bool), diagonal=0)

        adj_tag_scores = (tag_scores - ior_pen.unsqueeze(-1)).masked_fill(strict_past.view(1, P, P, 1), -1e4)
        flat_tag_scores = adj_tag_scores.reshape(B, P, P * K_tags)
        has_old = (flat_tag_scores.max(dim=-1, keepdim=True).values > -5e3).float()

        toc_w = F.softmax(flat_tag_scores, dim=-1) * has_old
        toc_read = torch.matmul(toc_w.to(index_tags.dtype), index_tags.reshape(B, P * K_tags, D)).unsqueeze(2)
        toc_pad = (has_old < 0.5)

        page_scores = adj_tag_scores.max(dim=-1).values
        full_page_w = F.softmax(page_scores, dim=-1) * has_old

        sel_scores = page_scores + (0.20 * torch.randn_like(page_scores) if self.training else 0.0)
        sel_scores = sel_scores.masked_fill(strict_past.unsqueeze(0), -1e4)

        k = min(self.top_k, P)
        _, top_idx = torch.topk(sel_scores, k=k, dim=-1)
        top_raw = torch.gather(page_scores, dim=-1, index=top_idx)
        invalid_pages = top_raw < -5e3
        weights = torch.gather(full_page_w, dim=-1, index=top_idx).masked_fill(invalid_pages, 0.0).to(pages.dtype)

        inc = torch.zeros_like(visit_counts).scatter_add(-1, top_idx, (~invalid_pages).to(visit_counts.dtype))
        new_visits = (visit_counts + inc).detach()

        flat_idx = top_idx.reshape(B, P * k)
        lt_pages = torch.gather(pages, dim=1, index=flat_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, C, D)).view(B, P, k, C, D)
        lt_pads = torch.gather(page_pad_mask, dim=1, index=flat_idx.unsqueeze(-1).expand(-1, -1, C)).view(B, P, k, C)
        lt_final_pad = lt_pads | invalid_pages.unsqueeze(-1)
        lt_pages = (lt_pages * weights.unsqueeze(-1).unsqueeze(-1)).masked_fill(lt_final_pad.unsqueeze(-1), 0.0)

        return torch.cat([toc_read, imm_pages, lt_pages.reshape(B, P, k * C, D)], dim=2), torch.cat([toc_pad, imm_pads, lt_final_pad.reshape(B, P, k * C)], dim=2), new_visits, top_idx

    def retrieve_single(self, query, index_tags, pages, page_pad_mask, visit_counts):
        B, N_avail, C, D = pages.shape
        K_tags = index_tags.shape[2]
        imm_page, imm_pad = pages[:, -1], page_pad_mask[:, -1]
        if N_avail == 1:
            return imm_page, imm_pad, [], visit_counts

        old_tags, old_pages, old_pads = index_tags[:, :-1], pages[:, :-1], page_pad_mask[:, :-1]
        N_old = N_avail - 1
        tag_scores = torch.einsum("bd,bnkd->bnk", self.q_proj(query).float(), self.k_proj(old_tags).float()) / math.sqrt(D)
        adj_tag_scores = tag_scores - (self.ior_strength().float() * visit_counts.float()).unsqueeze(-1)

        toc_w = F.softmax(adj_tag_scores.reshape(B, N_old * K_tags), dim=-1)
        toc_read = torch.matmul(toc_w.unsqueeze(1).to(old_tags.dtype), old_tags.reshape(B, N_old * K_tags, D))
        toc_pad = torch.zeros(B, 1, device=query.device, dtype=torch.bool)

        page_scores = adj_tag_scores.max(dim=-1).values
        full_page_w = F.softmax(page_scores, dim=-1)
        k = min(self.top_k, N_old)
        _, top_idx = torch.topk(page_scores, k=k, dim=-1)
        weights = torch.gather(full_page_w, dim=-1, index=top_idx).to(pages.dtype)

        inc = torch.zeros_like(visit_counts).scatter_add(-1, top_idx, torch.ones_like(top_idx, dtype=visit_counts.dtype))
        new_visits = visit_counts + inc

        lt_pages = torch.gather(old_pages, dim=1, index=top_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, C, D))
        lt_pads = torch.gather(old_pads, dim=1, index=top_idx.unsqueeze(-1).expand(-1, -1, C))
        lt_pages = (lt_pages * weights.unsqueeze(-1).unsqueeze(-1)).masked_fill(lt_pads.unsqueeze(-1), 0.0)
        return torch.cat([toc_read, imm_page, lt_pages.reshape(B, k * C, D)], dim=1), torch.cat([toc_pad, imm_pad, lt_pads.reshape(B, k * C)], dim=1), top_idx[0].tolist(), new_visits


# =============================================================================
# SECTION 4: STAGE 2 — LOOPED PREFRONTAL CORE & FULL THINKSTREAM v7.1 MODEL
# =============================================================================
class PrefrontalCarryover(nn.Module):
    def __init__(self, cfg: ThinkStreamV7Config):
        super().__init__()
        self.n_hor = cfg.n_horizon_slots
        self.h_init = nn.Parameter(torch.randn(1, cfg.n_horizon_slots, cfg.d_model) * 0.02)
        self.in_proj = nn.Sequential(RMSNorm(2 * cfg.d_model), nn.Linear(2 * cfg.d_model, cfg.d_model))
        self.gate_proj = nn.Linear(2 * cfg.d_model, cfg.d_model)
        self.cand_proj = nn.Linear(2 * cfg.d_model, cfg.d_model)
        self.norm = RMSNorm(cfg.d_model)

        self.jepa_predictor = nn.Sequential(
            RMSNorm(2 * cfg.d_model),
            nn.Linear(2 * cfg.d_model, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )

    def reset_gate_bias(self):
        with torch.no_grad():
            self.gate_proj.bias.fill_(-1.0)

    def step(self, h_prev: torch.Tensor, ws_summary: torch.Tensor, page_summary: torch.Tensor) -> torch.Tensor:
        inp = self.in_proj(torch.cat([ws_summary, page_summary], dim=-1)).unsqueeze(1).expand(-1, self.n_hor, -1)
        cat = torch.cat([h_prev, inp], dim=-1)
        g = torch.sigmoid(self.gate_proj(cat))
        cand = torch.tanh(self.cand_proj(cat))
        return self.norm((1.0 - g) * h_prev + g * cand)

    def scan_sequence(self, ws_summaries: torch.Tensor, page_summaries: torch.Tensor):
        B, P, _ = ws_summaries.shape
        h = self.h_init.expand(B, -1, -1)
        horizons = []
        for p in range(P):
            h = self.step(h, ws_summaries[:, p], page_summaries[:, p])
            horizons.append(h)
        return torch.stack(horizons, dim=1)

    def predict_future(self, h_narr_all: torch.Tensor, page_means: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([h_narr_all.mean(dim=2), page_means.detach()], dim=-1)
        return F.normalize(self.jepa_predictor(inp).float(), p=2, dim=-1, eps=1e-6)


class TRMFactBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_cross = RMSNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, hidden=int(d_model * 8 / 3), dropout=dropout)

    def forward(self, x, mem=None, mem_pad=None):
        h = self.norm1(x)
        attn_out, _ = self.self_attn(h, h, h, need_weights=False)
        x = x + attn_out
        if mem is not None:
            hc = self.norm_cross(x)
            c_out, _ = self.cross_attn(hc, mem, mem, key_padding_mask=mem_pad, need_weights=False)
            x = x + c_out
        return x + self.ffn(self.norm2(x))


class TRMPlannerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, hidden=int(d_model * 8 / 3), dropout=dropout)

    def forward(self, x):
        h = self.norm1(x)
        attn_out, _ = self.self_attn(h, h, h, need_weights=False)
        x = x + attn_out
        return x + self.ffn(self.norm2(x))


class System2TRMCore(nn.Module):
    def __init__(self, cfg: ThinkStreamV7Config):
        super().__init__()
        self.cfg = cfg
        self.fact_layer = TRMFactBlock(cfg.d_model, cfg.trm_heads, cfg.dropout)
        self.planner_layer = TRMPlannerBlock(cfg.d_model, cfg.trm_heads, cfg.dropout)
        self.final_norm = RMSNorm(cfg.d_model)

        self.y_steer_init = nn.Parameter(torch.randn(1, cfg.n_steer_slots, cfg.d_model) * 0.02)
        self.z_init = nn.Parameter(torch.randn(1, cfg.n_workspace_slots, cfg.d_model) * 0.02)
        self.slot_emb = nn.Parameter(torch.randn(1, cfg.n_workspace_slots, cfg.d_model) * 0.02)
        self.mode_z = nn.Parameter(torch.randn(1, 1, cfg.d_model) * 0.02)
        self.mode_y = nn.Parameter(torch.randn(1, 1, cfg.d_model) * 0.02)

        self.z_scale = nn.Parameter(torch.tensor(0.5))
        self.y_scale = nn.Parameter(torch.tensor(0.5))

        self.think_gate = nn.Sequential(
            RMSNorm(3 * cfg.d_model),
            nn.Linear(3 * cfg.d_model, cfg.d_model // 2),
            nn.GELU(),
            nn.Linear(cfg.d_model // 2, 1),
        )

    def _run_core(self, h, mem=None, mem_pad=None):
        h = self.fact_layer(h + self.slot_emb, mem=mem, mem_pad=mem_pad)
        h = self.planner_layer(h)
        return self.final_norm(h)

    def step_scratchpad(self, x, y, z):
        for _ in range(self.cfg.n_inner_steps):
            z = z + self.z_scale * self._run_core(x + y + z + self.mode_z, mem=None)
        return z

    def step_draft_and_gate(self, y, z, x, boundary_h, mem, mem_pad):
        y_new = y + self.y_scale * self._run_core(y + z + self.mode_y, mem=mem, mem_pad=mem_pad)
        g_logit = self.think_gate(torch.cat([y_new.mean(dim=1), x.mean(dim=1), boundary_h], dim=-1)).squeeze(-1)
        return y_new, g_logit


class LoopedMouthBlock(nn.Module):
    def __init__(self, cfg: ThinkStreamV7Config):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.self_attn = nn.MultiheadAttention(cfg.d_model, cfg.trm_heads, dropout=cfg.dropout, batch_first=True)
        self.norm_cross = RMSNorm(cfg.d_model)
        self.norm_kv = RMSNorm(cfg.d_model)
        self.cross_attn = nn.MultiheadAttention(cfg.d_model, cfg.trm_heads, dropout=cfg.dropout, batch_first=True)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, hidden=int(cfg.d_model * 8 / 3), dropout=cfg.dropout)

        self.s_self = nn.Parameter(torch.tensor(0.5))
        self.s_cross = nn.Parameter(torch.tensor(0.5))
        self.s_ffn = nn.Parameter(torch.tensor(0.5))

    def forward(self, h: torch.Tensor, y_steer: torch.Tensor) -> torch.Tensor:
        L = h.shape[1]
        causal_mask = torch.triu(torch.ones(L, L, device=h.device, dtype=torch.bool), diagonal=1)

        hn = self.norm1(h)
        sa, _ = self.self_attn(hn, hn, hn, attn_mask=causal_mask, need_weights=False)
        h = h + self.s_self * sa

        hc = self.norm_cross(h)
        kv = self.norm_kv(y_steer)
        ca, _ = self.cross_attn(hc, kv, kv, need_weights=False)
        h = h + self.s_cross * ca

        return h + self.s_ffn * self.ffn(self.norm2(h))


class ThinkStreamV7(nn.Module):
    """Exact state_dict compatibility with thinkstream_v7_s3000.pt + v7.1 Max-Token Gate 1 & T1->T8 Probe!"""
    def __init__(self, cfg: ThinkStreamV7Config):
        super().__init__()
        self.cfg = cfg
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)

        self.ear_stream = FastDeltaNetEars(cfg)
        self.page_encoder = ContentPurePageEncoder(cfg)
        self.index_pooler = MultiTagContentPooler(cfg.d_model, n_tags=cfg.n_index_tags)
        self.prefrontal = PrefrontalCarryover(cfg)
        self.retriever = DeadlockFreeHippocampalRetriever(cfg)
        self.system2 = System2TRMCore(cfg)

        self.mouth_pos_emb = nn.Embedding(cfg.max_chunk_size, cfg.d_model)
        self.looped_mouth = LoopedMouthBlock(cfg)
        self.final_norm = RMSNorm(cfg.d_model)

        self.pause_gate = nn.Sequential(
            RMSNorm(2 * cfg.d_model),
            nn.Linear(2 * cfg.d_model, cfg.d_model // 2),
            nn.GELU(),
            nn.Linear(cfg.d_model // 2, 1),
        )

        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.token_emb.weight
        self.register_buffer("pause_pos_weight", torch.tensor([cfg.pause_pos_weight]))

        self.apply(self._init_weights)
        for layer in self.ear_stream.layers:
            layer.reset_gate_biases()
        self.prefrontal.reset_gate_bias()

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    @staticmethod
    def _masked_page_mean(pages: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        valid = (~pad_mask).to(pages.dtype)
        return (pages * valid.unsqueeze(-1)).sum(dim=-2) / valid.sum(dim=-1, keepdim=True).clamp(min=1.0)

    def _c0_aux_loss(self, h_ears, chunk0_mask, input_ids):
        if not chunk0_mask.any():
            return torch.tensor(0.0, device=h_ears.device, dtype=torch.float32)
        return F.cross_entropy(self.lm_head(h_ears[:, :-1][chunk0_mask]).float(), input_ids[:, 1:][chunk0_mask])

    def _head_and_loss(
        self, h_loop, target_valid_flat, valid_targets, valid_next_embs, valid_pause_targets, valid_tok_counts
    ):
        h_out = self.final_norm(h_loop)
        valid_h = h_out[target_valid_flat]
        valid_ce = F.cross_entropy(self.lm_head(valid_h).float(), valid_targets, reduction="none")

        BP, C_max = target_valid_flat.shape
        tok_ce = torch.zeros(BP, C_max, device=h_loop.device, dtype=torch.float32).masked_scatter(target_valid_flat, valid_ce)
        chunk_ce = tok_ce.sum(dim=-1) / valid_tok_counts

        p_logits = self.pause_gate(torch.cat([valid_h, valid_next_embs], dim=-1)).squeeze(-1)
        p_loss = F.binary_cross_entropy_with_logits(p_logits.float(), valid_pause_targets, pos_weight=self.pause_pos_weight.float())
        return chunk_ce, tok_ce.detach(), p_loss

    def forward(self, input_ids: torch.Tensor, packed: dict, jepa_weight: float = 0.0):
        B, T = input_ids.shape
        D, C_max = self.cfg.d_model, self.cfg.max_chunk_size

        past_page_idx, past_page_pad = packed["past_page_idx"], packed["past_page_pad"]
        boundary_idx, dec_in_pos = packed["boundary_idx"], packed["dec_in_pos"]
        target_ids, pause_targets = packed["target_ids"], packed["pause_targets"]
        target_valid, chunk_valid = packed["target_valid_mask"], packed["chunk_valid_mask"]
        chunk0_mask = packed["chunk0_mask"]
        P = past_page_idx.shape[1]
        BP = B * P

        raw_embs = self.token_emb(input_ids)
        h_ears, _, workspaces, _ = self.ear_stream(raw_embs, boundary_idx=boundary_idx)
        c0_loss = checkpoint(self._c0_aux_loss, h_ears, chunk0_mask, input_ids, use_reentrant=False)

        flat_pos = dec_in_pos.reshape(B, P * C_max)
        h_ears_chunks = torch.gather(h_ears, dim=1, index=flat_pos.unsqueeze(-1).expand(-1, -1, D)).view(BP, C_max, D)
        boundary_h = torch.gather(h_ears, dim=1, index=boundary_idx.unsqueeze(-1).expand(-1, -1, D)).reshape(BP, D)

        target_valid_flat = target_valid.reshape(BP, C_max)
        chunk_valid_flat = chunk_valid.reshape(BP)
        valid_tok_counts = target_valid_flat.float().sum(dim=-1).clamp(min=1.0)
        targets_flat = target_ids.reshape(BP, C_max)
        valid_targets = targets_flat[target_valid_flat]
        valid_next_embs = self.token_emb(valid_targets).detach()
        valid_pause_targets = pause_targets.reshape(BP, C_max)[target_valid_flat].float()

        gather_idx = past_page_idx.reshape(B, P * C_max).unsqueeze(-1).expand(-1, -1, D)
        raw_page_embs = torch.gather(raw_embs, dim=1, index=gather_idx).view(B, P, C_max, D)
        past_pages = self.page_encoder(raw_page_embs, past_page_pad)
        past_tags = self.index_pooler(past_pages, past_page_pad)

        page_means = self._masked_page_mean(past_pages, past_page_pad)
        h_narr_all = self.prefrontal.scan_sequence(workspaces.mean(dim=2), page_means)

        K_tags = self.cfg.n_index_tags
        tags_norm = F.normalize(past_tags.float(), p=2, dim=-1, eps=1e-6)
        gram = torch.matmul(tags_norm, tags_norm.transpose(-1, -2))
        eye_k = torch.eye(K_tags, device=input_ids.device).view(1, 1, K_tags, K_tags)
        tag_div = (((gram - eye_k) ** 2).sum(dim=(-1, -2)) / (K_tags * (K_tags - 1)) * chunk_valid.float()).sum() / chunk_valid.float().sum().clamp(min=1.0)

        jepa_loss = torch.tensor(0.0, device=input_ids.device, dtype=torch.float32)
        if P > 2:
            jepa_valid = chunk_valid[:, 2:]
            if jepa_valid.sum().item() >= 4:
                pred_all = self.prefrontal.predict_future(h_narr_all, page_means)
                pred_v = pred_all[:, :-2][jepa_valid]
                targ_v = F.normalize(past_tags[:, 2:].mean(dim=2).detach()[jepa_valid].float(), p=2, dim=-1, eps=1e-6)
                j_logits = torch.matmul(pred_v, targ_v.transpose(-1, -2)) / 0.1
                jepa_loss = F.cross_entropy(j_logits, torch.arange(pred_v.shape[0], device=input_ids.device))

        x = workspaces.reshape(BP, self.cfg.n_workspace_slots, D)
        y = torch.cat([
            self.system2.y_steer_init.expand(BP, -1, -1),
            h_narr_all.reshape(BP, self.cfg.n_horizon_slots, D),
        ], dim=1)
        z = self.system2.z_init.expand(BP, -1, -1)
        h = h_ears_chunks + self.mouth_pos_emb(torch.arange(C_max, device=input_ids.device)).unsqueeze(0)

        step_chunk_losses, step_tok_ces, step_gate1_logits = [], [], []
        visit_counts = torch.zeros(B, P, P, device=input_ids.device, dtype=torch.float32)
        last_p_loss = torch.tensor(0.0, device=input_ids.device, dtype=torch.float32)

        for _ in range(self.cfg.n_outer_steps):
            z = self.system2.step_scratchpad(x, y, z)
            ret_mem, ret_pad, visit_counts, _ = self.retriever.retrieve_causal_batch(
                (y + z).mean(dim=1).view(B, P, D), past_tags, past_pages, past_page_pad, visit_counts
            )
            y, g1_logit = self.system2.step_draft_and_gate(
                y, z, x, boundary_h, ret_mem.reshape(BP, -1, D), ret_pad.reshape(BP, -1)
            )
            step_gate1_logits.append(g1_logit)
            h = self.looped_mouth(h, y[:, : self.cfg.n_steer_slots, :])

            ce_s, tok_ce_s, p_loss_s = checkpoint(
                self._head_and_loss,
                h, target_valid_flat, valid_targets, valid_next_embs, valid_pause_targets, valid_tok_counts,
                use_reentrant=False,
            )
            step_chunk_losses.append(ce_s)
            step_tok_ces.append(tok_ce_s)
            last_p_loss = p_loss_s

        losses_stack = torch.stack(step_chunk_losses, dim=0)   # (4, BP)
        tok_ce_stack = torch.stack(step_tok_ces, dim=0)        # (4, BP, C_max)
        gates1_stack = torch.stack(step_gate1_logits, dim=0)   # (4, BP)
        c_mask = chunk_valid_flat.float()
        n_valid_chunks = c_mask.sum().clamp(min=1.0)
        step_means = (losses_stack * c_mask.unsqueeze(0)).sum(dim=1) / n_valid_chunks

        raw_w = torch.tensor([0.15, 0.25, 0.45, 1.00], device=input_ids.device, dtype=torch.float32)
        lm_loss = (step_means * (raw_w / raw_w.sum())).sum()

        # [v7.1 FIX]: MAX-TOKEN GAIN Gate 1 target! (Kills boilerplate dilution on Math & 3-Hop!)
        max_tax = getattr(self.cfg, "max_tok_gain_tax", 0.15)
        with torch.no_grad():
            S = self.cfg.n_outer_steps
            final_tok_ce = tok_ce_stack[-1]
            g1_targets = torch.stack([
                torch.ones(BP, device=input_ids.device) if s == S - 1
                else ((tok_ce_stack[s] - final_tok_ce).max(dim=-1).values < max_tax).float()
                for s in range(S)
            ], dim=0)

        g1_bce = F.binary_cross_entropy_with_logits(gates1_stack.float(), g1_targets.float(), reduction="none")
        gate1_loss = (g1_bce * c_mask.unsqueeze(0)).sum() / (S * n_valid_chunks)

        total_loss = lm_loss + 0.15 * c0_loss + 0.20 * gate1_loss + 0.25 * last_p_loss + 0.02 * tag_div + jepa_weight * jepa_loss
        metrics = {
            "step_losses": [v.item() for v in step_means],
            "g1_probs": [(torch.sigmoid(g.float()) * c_mask).sum().item() / n_valid_chunks.item() for g in step_gate1_logits],
        }
        return total_loss, metrics

    @torch.no_grad()
    def eval_extrapolation(self, docs: List[dict], segmenter: ThoughtSegmenter, max_ticks: int = 8, track_early_pages: bool = False, gate_thresh: float = 0.65):
        """[PART 2 PROBE]: Evaluates Ticks 1..max_ticks (including unseen extrapolation Ticks 5..8!)."""
        self.eval()
        B, T = len(docs), len(docs[0]["ids"])
        D, C_max = self.cfg.d_model, self.cfg.max_chunk_size
        ids = torch.tensor([d["ids"] for d in docs], dtype=torch.long, device=DEV_V7)
        rlens = [d["real_len"] for d in docs]
        packed = segmenter.pack_batch(ids, rlens, deterministic=True)

        past_page_idx, past_page_pad = packed["past_page_idx"], packed["past_page_pad"]
        boundary_idx, dec_in_pos = packed["boundary_idx"], packed["dec_in_pos"]
        target_valid = packed["target_valid_mask"]
        P = past_page_idx.shape[1]
        BP = B * P

        with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USE_AMP):
            raw_embs = self.token_emb(ids)
            h_ears, _, workspaces, _ = self.ear_stream(raw_embs, boundary_idx=boundary_idx)

            gather_idx = past_page_idx.reshape(B, P * C_max).unsqueeze(-1).expand(-1, -1, D)
            past_pages = self.page_encoder(torch.gather(raw_embs, dim=1, index=gather_idx).view(B, P, C_max, D), past_page_pad)
            past_tags = self.index_pooler(past_pages, past_page_pad)
            h_narr_all = self.prefrontal.scan_sequence(workspaces.mean(dim=2), self._masked_page_mean(past_pages, past_page_pad))

            flat_pos = dec_in_pos.reshape(B, P * C_max)
            tv_flat = target_valid.reshape(BP, C_max)
            h = torch.gather(h_ears, dim=1, index=flat_pos.unsqueeze(-1).expand(-1, -1, D)).view(BP, C_max, D)
            h = h + self.mouth_pos_emb(torch.arange(C_max, device=DEV_V7)).unsqueeze(0)
            boundary_h = torch.gather(h_ears, dim=1, index=boundary_idx.unsqueeze(-1).expand(-1, -1, D)).reshape(BP, D)

            x = workspaces.reshape(BP, self.cfg.n_workspace_slots, D)
            y = torch.cat([self.system2.y_steer_init.expand(BP, -1, -1), h_narr_all.reshape(BP, self.cfg.n_horizon_slots, D)], dim=1)
            z = self.system2.z_init.expand(BP, -1, -1)

            logits_by_tick, g_probs, all_top_idx = {}, [], []
            visit_counts = torch.zeros(B, P, P, device=DEV_V7, dtype=torch.float32)

            for s in range(max_ticks):
                z = self.system2.step_scratchpad(x, y, z)
                ret_mem, ret_pad, visit_counts, top_idx = self.retriever.retrieve_causal_batch(
                    (y + z).mean(dim=1).view(B, P, D), past_tags, past_pages, past_page_pad, visit_counts
                )
                if s < 4:
                    all_top_idx.append(top_idx)
                y, g_logit = self.system2.step_draft_and_gate(y, z, x, boundary_h, ret_mem.reshape(BP, -1, D), ret_pad.reshape(BP, -1))
                if s < 4:
                    g_probs.append(torch.sigmoid(g_logit.float()).view(B, P))
                h = self.looped_mouth(h, y[:, : self.cfg.n_steer_slots, :])

                h_out = self.final_norm(h).masked_fill(~tv_flat.unsqueeze(-1), 0.0)
                grid = torch.zeros(B, T, D, device=DEV_V7, dtype=h_out.dtype).scatter_add(
                    1, flat_pos.unsqueeze(-1).expand(-1, -1, D), h_out.view(B, P * C_max, D)
                )
                logits_by_tick[s + 1] = self.lm_head(grid[:, :-1]).float()

        g_stack = torch.stack(g_probs, dim=0)
        chosen = torch.full((B, P), 4.0, device=DEV_V7, dtype=torch.float32)
        for s in range(3, -1, -1):
            chosen = torch.where(g_stack[s] >= gate_thresh, float(s + 1), chosen)

        targets = ids[:, 1:]
        accs = {k: [] for k in range(1, max_ticks + 1)}
        ans_losses = {k: [] for k in range(1, max_ticks + 1)}
        payoff_ticks, all_ticks, hippo_hits = [], [], []

        for b, doc in enumerate(docs):
            if "ans_pos" in doc and doc["ans_pos"]:
                idx_t = torch.tensor([p - 1 for p in doc["ans_pos"] if 1 <= p < T], device=DEV_V7, dtype=torch.long)
                for k in range(1, max_ticks + 1):
                    accs[k].append((logits_by_tick[k][b, idx_t].argmax(-1) == targets[b, idx_t]).float().mean().item())
                    ans_losses[k].append(F.cross_entropy(logits_by_tick[k][b, idx_t], targets[b, idx_t]).item())

            ps, pe = doc.get("payoff_span", (-1, -1))
            for p in range(len(packed["all_spans"][b]) - 1):
                ts, te = packed["all_spans"][b][p + 1]
                all_ticks.append(chosen[b, p].item())
                if ps >= 0 and (te > ps) and (ts < pe):
                    payoff_ticks.append(chosen[b, p].item())
                    if track_early_pages:
                        opened = {pg for tidx in all_top_idx for pg in tidx[b, p].tolist()}
                        hippo_hits.append(1.0 if any(pg <= 4 for pg in opened) else 0.0)

        return {
            "acc": {k: sum(v) / max(1, len(v)) for k, v in accs.items()},
            "loss": {k: sum(v) / max(1, len(v)) for k, v in ans_losses.items()},
            "payoff_ticks": sum(payoff_ticks) / max(1, len(payoff_ticks)),
            "all_ticks": sum(all_ticks) / max(1, len(all_ticks)),
            "hippo_hit": sum(hippo_hits) / max(1, len(hippo_hits)),
        }

    @torch.no_grad()
    def generate_stream(
        self,
        prompt_ids: torch.Tensor,
        max_thoughts: int = 4,
        max_think_steps: int = 4,
        think_gate_thresh: float = 0.65,
        pause_gate_thresh: float = 0.55,
        temperature: float = 0.65,
        top_p: float = 0.9,
        eos_token_id: Optional[int] = None,
    ):
        self.eval()
        device = prompt_ids.device
        C_max, D = self.cfg.max_chunk_size, self.cfg.d_model

        def _archive_ids(tok_ids, ws_curr, h_narr):
            real_len = tok_ids.shape[1]
            mask = torch.zeros(1, C_max, device=device, dtype=torch.bool)
            if real_len < C_max:
                tok_ids = torch.cat([tok_ids, torch.zeros(1, C_max - real_len, device=device, dtype=torch.long)], dim=1)
                mask[:, real_len:] = True
            pg = self.page_encoder(self.token_emb(tok_ids), mask)
            tg = self.index_pooler(pg, mask)
            h_narr_next = self.prefrontal.step(h_narr, ws_curr.mean(dim=1), self._masked_page_mean(pg, mask))
            return pg, mask, tg, h_narr_next

        with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USE_AMP):
            states = None
            h_narr = self.prefrontal.h_init.expand(1, -1, -1)
            archived_pages, archived_masks, archived_tags = [], [], []

            for start in range(0, prompt_ids.shape[1], C_max):
                p_slice = prompt_ids[:, start : start + C_max]
                h_ear, states, _, live_ws = self.ear_stream(self.token_emb(p_slice), states=states)
                pg, mk, tg, h_narr = _archive_ids(p_slice, live_ws, h_narr)
                archived_pages.append(pg); archived_masks.append(mk); archived_tags.append(tg)

            cur_h_ear = h_ear[:, -1:, :]
            generated = prompt_ids.clone()
            trace = []

            for t_idx in range(max_thoughts):
                pages_t = torch.stack(archived_pages, dim=1)
                masks_t = torch.stack(archived_masks, dim=1)
                tags_t = torch.stack(archived_tags, dim=1)
                imm_id = len(archived_pages) - 1
                boundary_h = cur_h_ear[:, 0, :]

                y = torch.cat([self.system2.y_steer_init.expand(1, -1, -1), h_narr], dim=1)
                z = self.system2.z_init.expand(1, -1, -1)
                visit_counts = torch.zeros(1, max(1, len(archived_pages) - 1), device=device, dtype=torch.float32)
                y_hist, rec_path = [], []

                for _ in range(max_think_steps):
                    z = self.system2.step_scratchpad(live_ws, y, z)
                    ret_mem, ret_mask, rec_ids, visit_counts = self.retriever.retrieve_single(
                        (y + z).mean(dim=1), tags_t, pages_t, masks_t, visit_counts
                    )
                    if rec_ids:
                        rec_path.append(rec_ids)
                    y, g1_logit = self.system2.step_draft_and_gate(y, z, live_ws, boundary_h, ret_mem, ret_mask)
                    y_hist.append(y[:, : self.cfg.n_steer_slots, :])
                    if torch.sigmoid(g1_logit.float()).item() >= think_gate_thresh:
                        break

                chunk_ears = [cur_h_ear]
                spoken_toks = []
                stop_reason, hit_eos = "MaxBreath", False

                for step_i in range(C_max):
                    h_seq = torch.cat(chunk_ears, dim=1)
                    h_seq = h_seq + self.mouth_pos_emb(torch.arange(h_seq.shape[1], device=device)).unsqueeze(0)
                    for y_s in y_hist:
                        h_seq = self.looped_mouth(h_seq, y_s)
                    last_h = self.final_norm(h_seq)[:, -1, :]

                    logits = self.lm_head(last_h).float() / max(temperature, 1e-5)
                    if t_idx == 0 and eos_token_id is not None:
                        logits[:, eos_token_id] = -1e9
                    probs = F.softmax(logits, dim=-1)
                    s_probs, s_idx = torch.sort(probs, descending=True)
                    cum_p = torch.cumsum(s_probs, dim=-1)
                    rm = cum_p > top_p
                    rm[..., 1:] = rm[..., :-1].clone(); rm[..., 0] = False
                    s_probs[rm] = 0.0
                    next_tok = s_idx.gather(-1, torch.multinomial(s_probs / s_probs.sum(dim=-1, keepdim=True), 1))
                    spoken_toks.append(next_tok)

                    p_pause = torch.sigmoid(
                        self.pause_gate(torch.cat([last_h, self.token_emb(next_tok).squeeze(1)], dim=-1)).float()
                    ).item()

                    cur_h_ear, states, _, live_ws = self.ear_stream(self.token_emb(next_tok), states=states)
                    chunk_ears.append(cur_h_ear)

                    if eos_token_id is not None and next_tok.item() == eos_token_id:
                        stop_reason, hit_eos = "EOS", True
                        break
                    if (step_i + 1) >= self.cfg.min_chunk_size and p_pause >= pause_gate_thresh:
                        stop_reason = f"Pause({p_pause:.2f})"
                        break

                spoken_ids = torch.cat(spoken_toks, dim=1)
                generated = torch.cat([generated, spoken_ids], dim=1)
                trace.append((len(y_hist), imm_id, rec_path, len(spoken_toks), stop_reason, spoken_ids[0].tolist()))
                if hit_eos:
                    break

                pg, mk, tg, h_narr = _archive_ids(spoken_ids, live_ws, h_narr)
                archived_pages.append(pg); archived_masks.append(mk); archived_tags.append(tg)

        return generated, trace


# =============================================================================
# SECTION 5: PARAMETER-MATCHED MODERN STANDARD TRANSFORMER (USED IF FRESH RUN)
# =============================================================================
class RoPEAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout

    @staticmethod
    def _apply_rope(x, cos, sin):
        x1, x2 = x[..., ::2], x[..., 1::2]
        return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = self._apply_rope(q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        k = self._apply_rope(k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        return self.out(y.transpose(1, 2).contiguous().view(B, T, D))


class ModernTransformerBaseline(nn.Module):
    def __init__(self, vocab_size: int = 50257, d_model: int = 384, n_heads: int = 6, n_layers: int = 9, max_seq: int = 512, dropout: float = 0.1):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "norm1": RMSNorm(d_model),
                "attn": RoPEAttention(d_model, n_heads, dropout),
                "norm2": RMSNorm(d_model),
                "ffn": SwiGLU(d_model, hidden=int(d_model * 8 / 3), dropout=dropout),
            })
            for _ in range(n_layers)
        ])
        self.final_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.token_emb.weight

        hd = d_model // n_heads
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, hd, 2).float() / hd))
        freqs = torch.outer(torch.arange(max_seq).float(), inv_freq)
        self.register_buffer("rope_cos", freqs.cos().view(1, 1, max_seq, hd // 2), persistent=False)
        self.register_buffer("rope_sin", freqs.sin().view(1, 1, max_seq, hd // 2), persistent=False)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        T = input_ids.shape[1]
        x = self.token_emb(input_ids)
        cos, sin = self.rope_cos[:, :, :T, :].to(x.dtype), self.rope_sin[:, :, :T, :].to(x.dtype)
        for blk in self.blocks:
            x = x + blk["attn"](blk["norm1"](x), cos, sin)
            x = x + blk["ffn"](blk["norm2"](x))
        return self.lm_head(self.final_norm(x))

    def train_step_loss(self, input_ids: torch.Tensor, all_real_mask: torch.Tensor, chunks_1n_mask: torch.Tensor):
        logits = self.forward_logits(input_ids)[:, :-1, :]
        targets = input_ids[:, 1:]
        loss = F.cross_entropy(logits[all_real_mask].float(), targets[all_real_mask])
        with torch.no_grad():
            lm_1n = F.cross_entropy(logits[chunks_1n_mask].float(), targets[chunks_1n_mask]).item()
        return loss, lm_1n

    @torch.no_grad()
    def eval_task_acc(self, docs: List[dict]) -> float:
        self.eval()
        T = len(docs[0]["ids"])
        ids = torch.tensor([d["ids"] for d in docs], dtype=torch.long, device=DEV_TF)
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USE_AMP):
            logits = self.forward_logits(ids)[:, :-1, :].float()
        targets = ids[:, 1:]
        accs = []
        for b, doc in enumerate(docs):
            idx_t = torch.tensor([p - 1 for p in doc["ans_pos"] if 1 <= p < T], device=DEV_TF, dtype=torch.long)
            if len(idx_t) > 0:
                accs.append((logits[b, idx_t].argmax(-1) == targets[b, idx_t]).float().mean().item())
        return sum(accs) / max(1, len(accs))


# =============================================================================
# SECTION 6: [PART 2] TICK 1->8 TEST-TIME EXTRAPOLATION PROBE + LIVE DEMOS
# =============================================================================
def run_extrapolation_and_demos(v7: ThinkStreamV7, tokenizer, segmenter, exam_3hop, exam_math, exam_easy, tag: str):
    r_3h = v7.eval_extrapolation(exam_3hop, segmenter, max_ticks=8, track_early_pages=True)
    r_mt = v7.eval_extrapolation(exam_math, segmenter, max_ticks=8, track_early_pages=False)
    r_ez = v7.eval_extrapolation(exam_easy, segmenter, max_ticks=4, track_early_pages=False)

    print(f"\n=========== [PART 2] TEST-TIME EXTRAPOLATION PROBE ({tag}) ===========")
    print(f"  Thinking Depth | 3-Hop Acc | 3-Hop AnsLoss | Silent Math Acc | Math AnsLoss")
    for k in range(1, 9):
        lbl = f"Tick {k} (Train) " if k <= 4 else f"Tick {k} (EXTRAP)"
        if k == 5:
            print("  ---------------+-----------+---------------+-----------------+-------------")
        print(f"  {lbl} |  {r_3h['acc'][k]*100:5.1f}%   |     {r_3h['loss'][k]:.3f}     |     {r_mt['acc'][k]*100:5.1f}%      |    {r_mt['loss'][k]:.3f}")
    print(f"  Gate 1 Ticks (Max-Token): Easy:{r_ez['all_ticks']:.2f}t | 3-Hop:{r_3h['payoff_ticks']:.2f}t | Math:{r_mt['payoff_ticks']:.2f}t | Hippo Hit:{r_3h['hippo_hit']*100:.1f}%")

    # Live Interactive Demos (Story + Unseen 3-Hop Puzzle + Unseen Silent Math!)
    print("------------------------- LIVE THOUGHT TRACES -------------------------")
    p_story = "Once upon a time, a little girl named Lily found a shiny blue key in the garden."
    _, tr = v7.generate_stream(torch.tensor([tokenizer.encode(p_story)], device=DEV_V7), max_thoughts=3, max_think_steps=4, temperature=0.7, eos_token_id=tokenizer.eos_token_id)
    print(f"  [1. Story] Prompt: {p_story}")
    for loops, imm, rpath, nt, rsn, toks in tr:
        print(f"     [Loops:{loops}t | Recall:{'->'.join(str(r) for r in rpath) or '-':15s} | {nt:2d}t | {rsn:11s}] -> \"{tokenizer.decode(toks).replace(chr(10),' ')}\"")

    # Unseen 3-Hop live test
    d3 = exam_3hop[0]
    ps3, pe3 = d3["payoff_span"]
    _, tr3 = v7.generate_stream(torch.tensor([d3["ids"][:ps3]], device=DEV_V7), max_thoughts=1, max_think_steps=4, temperature=0.15, eos_token_id=tokenizer.eos_token_id)
    print(f"  [2. Unseen 3-Hop] Ground Truth: \"{tokenizer.decode(d3['ids'][ps3:pe3]).strip()}\"")
    for loops, imm, rpath, nt, rsn, toks in tr3:
        print(f"     v7.1 [Loops:{loops}t | Recall:{'->'.join(str(r) for r in rpath) or '-':15s}] -> \"{tokenizer.decode(toks).strip()}\"")

    # Unseen Silent Math live test
    dm = exam_math[0]
    psm, pem = dm["payoff_span"]
    _, trm = v7.generate_stream(torch.tensor([dm["ids"][:psm]], device=DEV_V7), max_thoughts=1, max_think_steps=4, temperature=0.15, eos_token_id=tokenizer.eos_token_id)
    print(f"  [3. Unseen Math]  Prompt End: \"...{tokenizer.decode(dm['ids'][max(0,psm-45):psm]).strip()}\"")
    print(f"                    Ground Truth: \"{tokenizer.decode(dm['ids'][psm:pem]).strip()}\"")
    for loops, imm, rpath, nt, rsn, toks in trm:
        print(f"     v7.1 [Loops:{loops}t | Recall:{'->'.join(str(r) for r in rpath) or '-':15s}] -> \"{tokenizer.decode(toks).strip()}\"")
    print("=========================================================================\n")


# =============================================================================
# SECTION 7: [PART 1] AUTO-RESUME OR FRESH v7.1 SUSTAINED GROKKING PUSH
# =============================================================================
def pull_tinystory(ds_iter, tokenizer, seq_len: int = 256):
    eos = tokenizer.eos_token_id
    while True:
        ids = tokenizer.encode(next(ds_iter)["text"], add_special_tokens=False) + [eos]
        if len(ids) >= 45:
            rlen = min(len(ids), seq_len)
            return {"ids": ids[:seq_len] + [eos] * max(0, seq_len - len(ids)), "real_len": rlen}


def run_v71_grokking_and_probe():
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.model_max_length = 100_000

    cfg = ThinkStreamV7Config(vocab_size=tokenizer.vocab_size)
    segmenter = ThoughtSegmenter(tokenizer, cfg.min_chunk_size, cfg.max_chunk_size)
    hop3_gen = ThreeHopStoryGenerator(tokenizer)
    math_gen = SilentMathStoryGenerator(tokenizer)
    ds_iter = iter(load_dataset("roneneldan/TinyStories", split="train", streaming=True))

    exam_3hop = [hop3_gen.sample(seq_len=256) for _ in range(24)]
    exam_math = [math_gen.sample(seq_len=256) for _ in range(24)]
    exam_easy = [pull_tinystory(ds_iter, tokenizer, seq_len=256) for _ in range(16)]

    v7 = ThinkStreamV7(cfg).to(DEV_V7)

    # Smart Auto-Resume from saved Step 3000 checkpoint if still present in Kaggle!
    ckpt_candidates = [
        "/kaggle/working/thinkstream_v7_s3000.pt",
        "/kaggle/working/thinkstream_v7_s1500.pt",
    ]
    ckpt_path = next((p for p in ckpt_candidates if os.path.isfile(p)), None)

    if ckpt_path is not None:
        ckpt = torch.load(ckpt_path, map_location=DEV_V7, weights_only=False)
        v7.load_state_dict(ckpt["v7"], strict=True)
        start_step = int(ckpt.get("step", 3000))
        extra_steps = 3000
        total_steps = start_step + extra_steps
        peak_lr = 3.5e-4          # Sustained grokking re-ignition LR!
        tf = None
        print(f"AUTO-RESUMED ThinkStream v7 from {ckpt_path} (Step {start_step})!")
        print(f"  Running immediate Part 2 Probe at Step {start_step}, then pushing to Step {total_steps} with Max-Token Gate 1!")
        run_extrapolation_and_demos(v7, tokenizer, segmenter, exam_3hop, exam_math, exam_easy, tag=f"Pre-Push Step {start_step}")
    else:
        start_step = 0
        extra_steps = 4500
        total_steps = 4500
        peak_lr = 6e-4
        tf = ModernTransformerBaseline(vocab_size=tokenizer.vocab_size, d_model=384, n_heads=6, n_layers=9).to(DEV_TF)
        print(f"Fresh Kaggle session detected -> Training ThinkStream v7.1 ({sum(p.numel() for p in v7.parameters())/1e6:.2f}M) vs Modern Transformer ({sum(p.numel() for p in tf.parameters())/1e6:.2f}M) for {total_steps} steps!")

    batch_size = 8
    grad_accum = 2
    seq_len = 256
    warmup = 100
    plateau_end = int(extra_steps * 0.67)  # Hold sustained LR for 67% of run so grokking completes!

    opt_v7 = torch.optim.AdamW(v7.parameters(), lr=peak_lr, betas=(0.9, 0.95), weight_decay=0.10)
    scaler_v7 = torch.amp.GradScaler("cuda", enabled=USE_SCALER)

    def lr_lambda(rel_step):
        if rel_step < warmup:
            return (rel_step + 1) / warmup
        if rel_step < plateau_end:
            return 1.0  # Sustained grokking plateau!
        prog = (rel_step - plateau_end) / max(1, extra_steps - plateau_end)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sch_v7 = torch.optim.lr_scheduler.LambdaLR(opt_v7, lr_lambda)

    if tf is not None:
        opt_tf = torch.optim.AdamW(tf.parameters(), lr=peak_lr, betas=(0.9, 0.95), weight_decay=0.05)
        scaler_tf = torch.amp.GradScaler("cuda", enabled=USE_SCALER)
        sch_tf = torch.optim.lr_scheduler.LambdaLR(opt_tf, lr_lambda)

    t0 = time.time()
    for rel_step in range(1, extra_steps + 1):
        step = start_step + rel_step
        v7.train()
        opt_v7.zero_grad(set_to_none=True)
        if tf is not None:
            tf.train()
            opt_tf.zero_grad(set_to_none=True)

        jw = 0.0 if (not cfg.use_jepa or step <= cfg.jepa_warmup_start) else min(cfg.jepa_max_weight, cfg.jepa_max_weight * (step - cfg.jepa_warmup_start) / max(1, cfg.jepa_warmup_end - cfg.jepa_warmup_start))

        sum_tf = 0.0
        sum_steps = [0.0] * cfg.n_outer_steps
        sum_g1 = [0.0] * cfg.n_outer_steps

        for _ in range(grad_accum):
            # Grokking-focused Generalist Mix: 30% TinyStories + 35% Silent 3-Hop + 35% Silent Math!
            docs = []
            for _ in range(batch_size):
                r = random.random()
                if r < 0.35:
                    docs.append(hop3_gen.sample(seq_len=seq_len))
                elif r < 0.70:
                    docs.append(math_gen.sample(seq_len=seq_len))
                else:
                    docs.append(pull_tinystory(ds_iter, tokenizer, seq_len=seq_len))

            batch_cpu = torch.tensor([d["ids"] for d in docs], dtype=torch.long)
            rlens = [d["real_len"] for d in docs]

            batch_v7 = batch_cpu.to(DEV_V7, non_blocking=True)
            packed_v7 = segmenter.pack_batch(batch_v7, rlens)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USE_AMP):
                loss_v7, m = v7(batch_v7, packed_v7, jepa_weight=jw)
            scaler_v7.scale(loss_v7 / grad_accum).backward()

            if tf is not None:
                batch_tf = batch_v7 if DEV_TF == DEV_V7 else batch_cpu.to(DEV_TF, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USE_AMP):
                    loss_tf, tf_lm_1n = tf.train_step_loss(
                        batch_tf, packed_v7["all_real_mask"].to(DEV_TF, non_blocking=True), packed_v7["chunks_1n_mask"].to(DEV_TF, non_blocking=True)
                    )
                scaler_tf.scale(loss_tf / grad_accum).backward()
                sum_tf += tf_lm_1n / grad_accum

            for idx in range(cfg.n_outer_steps):
                sum_steps[idx] += m["step_losses"][idx] / grad_accum
                sum_g1[idx] += m["g1_probs"][idx] / grad_accum

        scaler_v7.unscale_(opt_v7)
        torch.nn.utils.clip_grad_norm_(v7.parameters(), 1.0)
        scaler_v7.step(opt_v7); scaler_v7.update(); sch_v7.step()

        if tf is not None:
            scaler_tf.unscale_(opt_tf)
            torch.nn.utils.clip_grad_norm_(tf.parameters(), 1.0)
            scaler_tf.step(opt_tf); scaler_tf.update(); sch_tf.step()

        if rel_step % 50 == 0:
            dt = time.time() - t0; t0 = time.time()
            curve = " -> ".join(f"{v:.2f}" for v in sum_steps)
            g1p = ", ".join(f"{p:.2f}" for p in sum_g1)
            v0 = torch.cuda.max_memory_allocated(0) / 1e9 if N_GPUS >= 1 else 0.0
            tf_str = f"TF:{sum_tf:.3f} vs " if tf is not None else ""
            lr_now = sch_v7.get_last_lr()[0]
            print(f"Step {step:4d}/{total_steps} | {tf_str}v7.1[T1->T4]: [{curve}] | P(Spk):[{g1p}] | lr:{lr_now:.1e} | GPU0:{v0:.1f}GB | {dt:.1f}s")

        if rel_step % 500 == 0:
            r_3h = v7.eval_extrapolation(exam_3hop, segmenter, max_ticks=4, track_early_pages=True)
            r_mt = v7.eval_extrapolation(exam_math, segmenter, max_ticks=4, track_early_pages=False)
            r_ez = v7.eval_extrapolation(exam_easy, segmenter, max_ticks=4, track_early_pages=False)
            print(f"\n--- CHECKPOINT EXAM @ STEP {step} ---")
            if tf is not None:
                print(f"  35.2M Transformer | 3-Hop: {tf.eval_task_acc(exam_3hop)*100:5.1f}% | Silent Math: {tf.eval_task_acc(exam_math)*100:5.1f}%")
            print(f"  v7.1 3-Hop [T1..T4]: {r_3h['acc'][1]*100:5.1f}% -> {r_3h['acc'][2]*100:5.1f}% -> {r_3h['acc'][3]*100:5.1f}% -> {r_3h['acc'][4]*100:5.1f}% | Hippo Hit: {r_3h['hippo_hit']*100:.1f}%")
            print(f"  v7.1 Math  [T1..T4]: {r_mt['acc'][1]*100:5.1f}% -> {r_mt['acc'][2]*100:5.1f}% -> {r_mt['acc'][3]*100:5.1f}% -> {r_mt['acc'][4]*100:5.1f}%")
            print(f"  Max-Token Gate 1   : Easy:{r_ez['all_ticks']:.2f}t | 3-Hop:{r_3h['payoff_ticks']:.2f}t | Math:{r_mt['payoff_ticks']:.2f}t\n")

        if rel_step in (1500, extra_steps) and os.path.isdir("/kaggle/working"):
            out_p = f"/kaggle/working/thinkstream_v71_s{step}.pt"
            torch.save({"step": step, "cfg": cfg, "v7": v7.state_dict()}, out_p)
            print(f"Saved checkpoint: {out_p}")

    # Final Full Tick 1->8 Extrapolation Probe + Live Story / 3-Hop / Math Demos!
    run_extrapolation_and_demos(v7, tokenizer, segmenter, exam_3hop, exam_math, exam_easy, tag=f"FINAL Step {total_steps}")


if __name__ == "__main__":
    run_v71_grokking_and_probe()

# ==============================================================================
# Transformer vs. Architecture v0.2 — Scaling Law Benchmark on TinyStories
# Hardware target: Google Colab L4 GPU (24GB VRAM, bf16)
# ==============================================================================
!pip install -q datasets tiktoken matplotlib

import math, time, gc, warnings
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import tiktoken
from datasets import load_dataset

warnings.filterwarnings("ignore")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision("high")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}) | AMP dtype: {dtype}")

# ------------------------------------------------------------------------------
# 1. EXPERIMENT CONFIG (Tweak STEPS=500 for a 3-min quick test, 1500 for full)
# ------------------------------------------------------------------------------
SEED          = 42
SEQ_LEN       = 256
BATCH_SIZE    = 48            # 12,288 tokens/step -> 18.4M tokens @ 1500 steps
STEPS         = 1500          # Total optimizer steps per model (iso-token!)
EVAL_EVERY    = 300
EVAL_BATCHES  = 40            # ~490k held-out validation tokens
TRAIN_STORIES = 120_000       # ~25M unique tokens (1-epoch streaming, zero overfit)
VAL_STORIES   = 2_500

# 3 matched model scales (~0.8M, ~4.8M, ~14.2M non-embedding parameters)
SCALES = [
    {"name": "Small",  "n_layers": 4, "d_model": 128, "n_heads": 4, "d_ff": 352,  "lr": 1.5e-3},
    {"name": "Medium", "n_layers": 6, "d_model": 256, "n_heads": 8, "d_ff": 704,  "lr": 1.0e-3},
    {"name": "Large",  "n_layers": 8, "d_model": 384, "n_heads": 8, "d_ff": 1056, "lr": 7.0e-4},
]

def set_seed(seed=SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# ------------------------------------------------------------------------------
# 2. LOAD & TOKENIZE TINYSTORIES (Fast tiktoken GPT-2 BPE)
# ------------------------------------------------------------------------------
print("\n[1/4] Loading & tokenizing TinyStories...")
t0 = time.time()
enc = tiktoken.get_encoding("gpt2")
VOCAB_SIZE = enc.n_vocab  # 50,257
EOT = enc.eot_token       # 50,256

def encode_split(split_str):
    ds = load_dataset("roneneldan/TinyStories", split=split_str)
    texts = [x["text"] for x in ds]
    tokenized = enc.encode_ordinary_batch(texts, num_threads=4)
    total_len = sum(len(t) + 1 for t in tokenized)
    arr = np.empty(total_len, dtype=np.uint16)
    pos = 0
    for t in tokenized:
        n = len(t)
        arr[pos:pos + n] = t
        arr[pos + n] = EOT
        pos += n + 1
    return arr

train_tokens = encode_split(f"train[:{TRAIN_STORIES}]")
val_tokens   = encode_split(f"validation[:{VAL_STORIES}]")
print(f"Ready in {time.time()-t0:.1f}s | Train: {len(train_tokens)/1e6:.2f}M toks | Val: {len(val_tokens)/1e6:.2f}M toks")

# Pre-build deterministic validation batches (identical across ALL 6 models!)
def build_val_batches(tokens, batch_size, seq_len, n_batches):
    rng = np.random.default_rng(12345)
    max_start = len(tokens) - seq_len - 1
    batches = []
    for _ in range(n_batches):
        starts = rng.integers(0, max_start, size=batch_size)
        x = np.stack([tokens[s:s + seq_len] for s in starts]).astype(np.int64)
        y = np.stack([tokens[s + 1:s + seq_len + 1] for s in starts]).astype(np.int64)
        batches.append((torch.from_numpy(x), torch.from_numpy(y)))
    return batches

val_batches = build_val_batches(val_tokens, BATCH_SIZE, SEQ_LEN, EVAL_BATCHES)

class StreamBatcher:
    """Deterministic sequential stream so every model sees the exact same token order."""
    def __init__(self, tokens, batch_size, seq_len, seed=SEED):
        self.tokens = tokens
        self.B, self.T = batch_size, seq_len
        self.rng = np.random.default_rng(seed)
        self.max_start = len(tokens) - seq_len - 1
        # Shuffle non-overlapping block starts so data is 1-epoch IID without repetition
        starts = np.arange(0, self.max_start, seq_len)
        self.rng.shuffle(starts)
        self.starts = starts
        self.ptr = 0

    def next_batch(self):
        if self.ptr + self.B > len(self.starts):
            self.rng.shuffle(self.starts)
            self.ptr = 0
        s_idx = self.starts[self.ptr:self.ptr + self.B]
        self.ptr += self.B
        x = np.stack([self.tokens[s:s + self.T] for s in s_idx]).astype(np.int64)
        y = np.stack([self.tokens[s + 1:s + self.T + 1] for s in s_idx]).astype(np.int64)
        return (
            torch.from_numpy(x).to(device, non_blocking=True),
            torch.from_numpy(y).to(device, non_blocking=True),
        )

# ------------------------------------------------------------------------------
# 3. SHARED PRIMITIVES (RMSNorm, SwiGLU, RoPE)
# ------------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight

class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        g, u = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(g) * u)

def build_rope_cache(seq_len, head_dim, device, base=10000.0):
    theta = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    pos = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(pos, theta)
    return freqs.cos()[None, None, :, :], freqs.sin()[None, None, :, :]

def apply_rope(x, cos, sin):
    # x: (B, H, T, D)
    x1, x2 = x[..., ::2], x[..., 1::2]
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.flatten(-2)

# ------------------------------------------------------------------------------
# 4. BASELINE ARCHITECTURE: MODERN TRANSFORMER (RoPE + SwiGLU + Flash SDPA)
# ------------------------------------------------------------------------------
class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.o_proj(attn)
        x = x + self.ffn(self.norm2(x))
        return x

class TransformerLM(nn.Module):
    def __init__(self, vocab_size, n_layers, d_model, n_heads, d_ff, max_seq_len=SEQ_LEN):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying
        cos, sin = build_rope_cache(max_seq_len, d_model // n_heads, torch.device("cpu"))
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        scale = 1.0 / math.sqrt(2.0 * self.n_layers)
        for b in self.blocks:
            b.o_proj.weight.data.mul_(scale)
            b.ffn.w_down.weight.data.mul_(scale)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.tok_emb(idx)
        cos = self.rope_cos[:, :, :T, :].to(x.dtype)
        sin = self.rope_sin[:, :, :T, :].to(x.dtype)
        for blk in self.blocks:
            x = blk(x, cos, sin)
        logits = self.lm_head(self.norm_f(x))
        if targets is None:
            return logits, None, None
        nll = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, nll, nll  # (logits, total_loss, pure_nll)

    def kv_cache_bytes_at_context(self, ctx_len, bytes_per_elem=2):
        # Standard MHA: 2 (K,V) * L * ctx_len * d_model
        return 2 * self.n_layers * ctx_len * self.d_model * bytes_per_elem

# ------------------------------------------------------------------------------
# 5. OUR ARCHITECTURE v0.2
#    (a) Causal H-Net Dynamic Concept Chunker + 2-Level RVQ
#    (b) Chunk-Parallel Gated Delta-Rule (beta in [0, 2] Householder reflections)
#    (c) Single-Head 2-Tier Dual-Key Sparse Fact Search + NSA Blend + 5% Oracle KL
#    (d) 4-Slot Working Memory + Sinkhorn-Knopp Doubly-Stochastic mHC Mixer
# ------------------------------------------------------------------------------
class CausalConceptChunkerRVQ(nn.Module):
    """Bottom-up H-Net causal boundary detector + parallel chunk pooling + 2-level RVQ."""
    def __init__(self, d_model, codebook_size=256, chunk_size=32, target_rate=0.20):
        super().__init__()
        self.d_model = d_model
        self.chunk_size = chunk_size
        self.target_rate = target_rate
        self.q_b = nn.Linear(d_model, d_model // 2, bias=False)
        self.k_b = nn.Linear(d_model, d_model // 2, bias=False)
        self.norm_z = RMSNorm(d_model)
        # 2-level Residual VQ codebooks (L2-normalized for zero collapse)
        self.cb1 = nn.Parameter(F.normalize(torch.randn(codebook_size, d_model), dim=-1))
        self.cb2 = nn.Parameter(F.normalize(torch.randn(codebook_size, d_model), dim=-1))
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def _quantize(self, x, cb):
        x_n = F.normalize(x.float(), dim=-1, eps=1e-6)
        cb_n = F.normalize(cb.float(), dim=-1, eps=1e-6)
        sim = torch.matmul(x_n, cb_n.t())  # (..., K)
        idx = sim.argmax(dim=-1)
        q = cb_n[idx]
        vq_loss = F.mse_loss(x_n, q.detach()) * 0.25 + F.mse_loss(q, x_n.detach())
        q_st = x_n + (q - x_n).detach()
        return q_st.to(x.dtype), idx, vq_loss

    def forward(self, h):
        B, T, D = h.shape
        # 1. Strictly causal cosine-dissimilarity boundary probability p_t
        q = F.normalize(self.q_b(h).float(), dim=-1, eps=1e-6)
        k = F.normalize(self.k_b(h).float(), dim=-1, eps=1e-6)
        k_prev = torch.cat([q[:, :1], k[:, :-1]], dim=1)  # at t=0, force boundary=1 below
        p = 0.5 * (1.0 - (q * k_prev).sum(dim=-1))        # (B, T) in [0, 1]
        p = torch.cat([torch.ones_like(p[:, :1]), p[:, 1:]], dim=1)

        # 2. Chunk-parallel 1D gated scan: z_t = (1 - p_t) * z_{t-1} + p_t * h_t
        C = self.chunk_size
        N = T // C
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            p_f = p.float().clamp(1e-4, 1.0 - 1e-4)
            log_a = torch.log(1.0 - p_f).view(B, N, C)
            b_in = (p_f.unsqueeze(-1) * h.float()).view(B, N, C, D)
            gamma = log_a.cumsum(dim=-1)  # <= 0
            diff = gamma.unsqueeze(-1) - gamma.unsqueeze(-2)
            lower_eq = torch.tril(torch.ones(C, C, device=h.device, dtype=torch.bool))
            decay_le = torch.where(lower_eq, diff, torch.full_like(diff, -1e9)).exp() * lower_eq
            gamma_exp = gamma.exp()

            z_prev = torch.zeros(B, D, device=h.device, dtype=torch.float32)
            z_chunks = []
            for c in range(N):
                z_c = gamma_exp[:, c].unsqueeze(-1) * z_prev.unsqueeze(1) + torch.matmul(decay_le[:, c], b_in[:, c])
                z_chunks.append(z_c)
                z_prev = z_c[:, -1]
            z = torch.stack(z_chunks, dim=1).view(B, T, D).to(h.dtype)

        # 3. 2-level Residual VQ -> discrete causal concept embedding
        z_norm = self.norm_z(z)
        q1, idx1, vq_loss1 = self._quantize(z_norm, self.cb1)
        res = z_norm - q1
        q2, _, vq_loss2 = self._quantize(res, self.cb2)
        c_vec = self.out_proj(q1 + 0.5 * q2)

        # H-Net compression ratio regularization loss
        ratio_loss = (p[:, 1:].mean() - self.target_rate).pow(2)
        return c_vec, p, idx1, (vq_loss1 + vq_loss2), ratio_loss


class ChunkGatedDeltaRule(nn.Module):
    """Exact Chunk-Parallel Gated Delta-Rule with beta in (0, 2) (Householder reflections)."""
    def __init__(self, d_model, n_heads=4, chunk_size=32):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.chunk_size = chunk_size

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.conv_q = nn.Conv1d(d_model, d_model, kernel_size=4, padding=3, groups=d_model)
        self.conv_k = nn.Conv1d(d_model, d_model, kernel_size=4, padding=3, groups=d_model)
        self.alpha_proj = nn.Linear(d_model, n_heads, bias=True)
        self.beta_proj  = nn.Linear(d_model, n_heads, bias=True)
        self.g_gate     = nn.Linear(d_model, d_model, bias=False)
        self.out_norm   = RMSNorm(self.head_dim)
        self.o_proj     = nn.Linear(d_model, d_model, bias=False)

        # Stable initialization: gentle retention (~0.88) & moderate write step (~0.54)
        nn.init.constant_(self.alpha_proj.bias, 2.0)
        nn.init.constant_(self.beta_proj.bias, -1.0)

    def forward(self, x):
        B, T, D = x.shape
        H, Hd, C = self.n_heads, self.head_dim, self.chunk_size
        N = T // C

        q, k, v = self.qkv(x).chunk(3, dim=-1)
        # Strictly causal short depthwise convolutions (left pad 3, slice :T)
        q = F.silu(self.conv_q(q.transpose(1, 2))[:, :, :T].transpose(1, 2))
        k = F.silu(self.conv_k(k.transpose(1, 2))[:, :, :T].transpose(1, 2))

        q = F.normalize(q.view(B, T, H, Hd).transpose(1, 2).float(), p=2, dim=-1, eps=1e-6)
        k = F.normalize(k.view(B, T, H, Hd).transpose(1, 2).float(), p=2, dim=-1, eps=1e-6)
        v = v.view(B, T, H, Hd).transpose(1, 2).float()

        # log_alpha <= 0; beta in (0, 2) enables negative eigenvalues (Householder flips!)
        log_alpha = F.logsigmoid(self.alpha_proj(x).float()).transpose(1, 2)       # (B, H, T)
        beta = 2.0 * torch.sigmoid(self.beta_proj(x).float()).transpose(1, 2)    # (B, H, T)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            q_c = q.view(B, H, N, C, Hd)
            k_c = k.view(B, H, N, C, Hd)
            v_c = v.view(B, H, N, C, Hd)
            b_c = beta.view(B, H, N, C)
            g_c = log_alpha.view(B, H, N, C)

            gamma = g_c.cumsum(dim=-1)  # (B, H, N, C) <= 0
            diff = gamma.unsqueeze(-1) - gamma.unsqueeze(-2)
            strict_lower = torch.tril(torch.ones(C, C, device=x.device, dtype=torch.bool), diagonal=-1)
            lower_eq     = torch.tril(torch.ones(C, C, device=x.device, dtype=torch.bool), diagonal=0)

            decay_strict = torch.where(strict_lower, diff, torch.full_like(diff, -1e9)).exp() * strict_lower
            decay_le     = torch.where(lower_eq,     diff, torch.full_like(diff, -1e9)).exp() * lower_eq

            # WY unit lower-triangular solve across ALL chunks in one fused GPU call
            kk = torch.matmul(k_c, k_c.transpose(-1, -2))
            eye = torch.eye(C, device=x.device, dtype=torch.float32)
            T_mat = b_c.unsqueeze(-1) * decay_strict * kk + eye

            gamma_exp = gamma.exp()
            rhs_W = (b_c * gamma_exp).unsqueeze(-1) * k_c
            rhs_U = b_c.unsqueeze(-1) * v_c
            sol = torch.linalg.solve_triangular(
                T_mat, torch.cat([rhs_W, rhs_U], dim=-1), upper=False, unitriangular=True
            )
            W, U_tilde = sol.split(Hd, dim=-1)
            qk_decay = torch.matmul(q_c, k_c.transpose(-1, -2)) * decay_le

            # Tiny sequential scan over N = T // C chunks (only 8 steps for T=256!)
            S = torch.zeros(B, H, Hd, Hd, device=x.device, dtype=torch.float32)
            outs = []
            for c in range(N):
                u_c = U_tilde[:, :, c] - torch.matmul(W[:, :, c], S)
                q_s = q_c[:, :, c] * gamma_exp[:, :, c].unsqueeze(-1)
                o_c = torch.matmul(q_s, S) + torch.matmul(qk_decay[:, :, c], u_c)
                outs.append(o_c)
                g_end = gamma[:, :, c, -1:]
                k_dec = (g_end - gamma[:, :, c]).exp().unsqueeze(-1) * k_c[:, :, c]
                S = g_end.exp().unsqueeze(-1) * S + torch.matmul(k_dec.transpose(-1, -2), u_c)

            out = torch.stack(outs, dim=2).reshape(B, H, T, Hd)

        out = self.out_norm(out.to(x.dtype)).transpose(1, 2).contiguous().view(B, T, D)
        return self.o_proj(out * F.silu(self.g_gate(x)))


class SingleHeadHierarchicalFactSearch(nn.Module):
    """
    Single-Head 2-Tier Sparse Fact Search over a Conversation Memory Bank:
      - Tier 1: Dual keys per coarse bucket (K_gist + K_salience)
      - Tier 2: Exact verbatim leaves inside Top-k past buckets + causal local bucket
      - Differentiable Bayesian routing + NSA dual blend + 5%-sampled Oracle KL
    """
    def __init__(self, d_model, d_fact, bucket_size=16, top_k=4):
        super().__init__()
        self.d_fact = d_fact
        self.bucket_size = bucket_size
        self.top_k = top_k
        self.scale = 1.0 / math.sqrt(d_fact)

        self.q_proj = nn.Linear(d_model, d_fact, bias=False)
        self.k_proj = nn.Linear(d_model, d_fact, bias=False)
        self.v_proj = nn.Linear(d_model, d_fact, bias=False)
        self.k_gist_proj = nn.Linear(d_model, d_fact, bias=False)
        self.salience_scorer = nn.Linear(d_model, 1, bias=False)
        self.blend_gate = nn.Linear(d_model, 1, bias=True)
        self.o_proj = nn.Linear(d_fact, d_model, bias=False)

    def forward(self, x_fact, concept_vec, compute_oracle=False):
        B, T, _ = x_fact.shape
        Bsz = self.bucket_size
        M = T // Bsz
        k_eff = min(self.top_k, M)
        d_f = self.d_fact

        Q = self.q_proj(x_fact)  # (B, T, d_f)
        K = self.k_proj(x_fact)  # (B, T, d_f)
        V = self.v_proj(x_fact)  # (B, T, d_f)

        # Build Tier-1 Coarse Memory Bank (M buckets)
        K_b = K.view(B, M, Bsz, d_f)
        V_b = V.view(B, M, Bsz, d_f)
        sal_w = F.softmax(self.salience_scorer(x_fact).view(B, M, Bsz), dim=-1).unsqueeze(-1)
        K_salience = (sal_w * K_b).sum(dim=2)                             # (B, M, d_f)
        V_coarse   = (sal_w * V_b).sum(dim=2)                             # (B, M, d_f)
        K_gist     = self.k_gist_proj(concept_vec.view(B, M, Bsz, -1).mean(dim=2))  # (B, M, d_f)

        # Tier-1 Causal Scoring: strictly completed past buckets (j < b(t))
        scores_gist = torch.matmul(Q, K_gist.transpose(-1, -2)) * self.scale
        scores_sal  = torch.matmul(Q, K_salience.transpose(-1, -2)) * self.scale
        tier1_scores = torch.maximum(scores_gist, scores_sal)             # (B, T, M)

        bucket_of_t = torch.arange(T, device=x_fact.device) // Bsz        # (T,)
        past_bucket_mask = bucket_of_t.unsqueeze(1) > torch.arange(M, device=x_fact.device).unsqueeze(0)
        has_past = past_bucket_mask.any(dim=-1, keepdim=True)             # (T, 1), False for bucket 0

        tier1_masked = tier1_scores.masked_fill(~past_bucket_mask.unsqueeze(0), -1e9)
        a_tier1 = F.softmax(tier1_masked.float(), dim=-1).to(Q.dtype) * has_past.unsqueeze(0).to(Q.dtype)
        o_coarse = torch.matmul(a_tier1, V_coarse)                        # (B, T, d_f)

        # Select Top-k completed past buckets & gather Tier-2 exact verbatim leaves
        _, topk_idx = torch.topk(tier1_masked, k=k_eff, dim=-1)           # (B, T, k_eff)
        K_flat = K_b.reshape(B * M, Bsz, d_f)
        V_flat = V_b.reshape(B * M, Bsz, d_f)
        batch_off = (torch.arange(B, device=x_fact.device) * M).view(B, 1, 1)
        flat_idx = (topk_idx + batch_off).reshape(-1)
        K_sel = K_flat[flat_idx].view(B, T, k_eff * Bsz, d_f)
        V_sel = V_flat[flat_idx].view(B, T, k_eff * Bsz, d_f)

        sel_valid_b = topk_idx < bucket_of_t.view(1, T, 1)
        sel_valid = sel_valid_b.unsqueeze(-1).expand(B, T, k_eff, Bsz).reshape(B, T, k_eff * Bsz)

        # Differentiable Bayesian coupling: add log(a_tier1_j) to fine logits inside bucket j
        a_sel = torch.gather(a_tier1, dim=-1, index=topk_idx)
        log_a_sel = torch.log(a_sel.float().clamp_min(1e-6)).to(Q.dtype)
        log_a_sel = log_a_sel.unsqueeze(-1).expand(B, T, k_eff, Bsz).reshape(B, T, k_eff * Bsz)

        past_logits = torch.matmul(Q.unsqueeze(-2), K_sel.transpose(-1, -2)).squeeze(-2) * self.scale + log_a_sel
        past_logits = past_logits.masked_fill(~sel_valid, -1e9)

        # Current local bucket (strictly causal t' <= t)
        K_loc = K_b[:, bucket_of_t]                                       # (B, T, Bsz, d_f)
        V_loc = V_b[:, bucket_of_t]
        pos_in_b = torch.arange(T, device=x_fact.device) % Bsz
        loc_valid = torch.arange(Bsz, device=x_fact.device).view(1, 1, Bsz) <= pos_in_b.view(1, T, 1)
        loc_logits = torch.matmul(Q.unsqueeze(-2), K_loc.transpose(-1, -2)).squeeze(-2) * self.scale
        loc_logits = loc_logits.masked_fill(~loc_valid, -1e9)

        # Exact fine attention over (Top-k past buckets + causal local bucket)
        all_logits = torch.cat([past_logits, loc_logits], dim=-1)
        all_V = torch.cat([V_sel, V_loc], dim=-2)
        attn_w = F.softmax(all_logits.float(), dim=-1).to(Q.dtype)
        o_fine = torch.matmul(attn_w.unsqueeze(-2), all_V).squeeze(-2)

        # NSA Dual-Output Blending
        g = torch.sigmoid(self.blend_gate(x_fact))
        o_fact = torch.where(has_past.view(1, T, 1), g * o_fine + (1.0 - g) * o_coarse, o_fine)

        # 5%-Sampled Oracle Router KL Distillation (Training Only!)
        route_loss = x_fact.new_zeros(())
        if compute_oracle and self.training and M > 1:
            n_samp = max(4, T // 20)
            samp_t = torch.randint(Bsz, T, (n_samp,), device=x_fact.device)
            Q_s = Q[:, samp_t]                                            # (B, n_samp, d_f)
            full_logits = torch.matmul(Q_s, K.transpose(-1, -2)) * self.scale
            q_b = samp_t // Bsz
            k_b = torch.arange(T, device=x_fact.device) // Bsz
            oracle_mask = k_b.view(1, T) < q_b.view(n_samp, 1)
            oracle_p = F.softmax(full_logits.float().masked_fill(~oracle_mask.unsqueeze(0), -1e9), dim=-1)
            p_star = oracle_p.view(B, n_samp, M, Bsz).sum(dim=-1).detach()
            a_s = a_tier1[:, samp_t].float()
            route_loss = (p_star * ((p_star + 1e-8).log() - (a_s + 1e-8).log())).sum(dim=-1).mean()

        return self.o_proj(o_fact), route_loss


class DoublyStochasticMixer(nn.Module):
    """DeepSeek mHC-inspired 4x4 Doubly-Stochastic Working Memory Slot Router (Sinkhorn-Knopp)."""
    def __init__(self, d_model, n_slots=4, n_iters=5):
        super().__init__()
        self.n_slots = n_slots
        self.n_iters = n_iters
        self.proj = nn.Linear(d_model, n_slots * n_slots, bias=False)
        self.scale = nn.Parameter(torch.tensor(0.1))
        self.register_buffer("id_bias", 3.0 * torch.eye(n_slots), persistent=False)

    def forward(self, M):
        # M: (B, T, 4, D)
        B, T, S, _ = M.shape
        summary = M.mean(dim=2)  # (B, T, D)
        logits = self.id_bias.view(1, 1, S, S) + self.scale * self.proj(summary).view(B, T, S, S)
        with torch.amp.autocast(device_type=M.device.type, enabled=False):
            L = logits.float()
            P = torch.exp(L - L.amax(dim=(-1, -2), keepdim=True)) + 1e-6
            for _ in range(self.n_iters):
                P = P / (P.sum(dim=-1, keepdim=True) + 1e-6)
                P = P / (P.sum(dim=-2, keepdim=True) + 1e-6)
        return torch.matmul(P.to(M.dtype), M)


class V02Layer(nn.Module):
    """One 4-Slot Working Memory Block: [S1:State | S2:Fact | S3:Plan | S4:Scratch]."""
    def __init__(self, d_model, n_delta_heads, d_fact, d_ff, chunk_size=32, bucket_size=16, top_k=4):
        super().__init__()
        self.norm_s1 = RMSNorm(d_model)
        self.norm_s2 = RMSNorm(d_model)
        self.norm_s3 = RMSNorm(d_model)
        self.norm_ff = RMSNorm(d_model)

        # Learned read-in weights from the 4 slots (preserving clean lane specialization)
        self.w_state_in = nn.Parameter(torch.tensor([0.85, 0.0, 0.0, 0.15]))  # S1 + S4
        self.w_fact_in  = nn.Parameter(torch.tensor([0.0, 0.85, 0.0, 0.15]))  # S2 + S4
        self.w_ffn_in   = nn.Parameter(torch.tensor([0.25, 0.25, 0.25, 0.25]))

        self.delta_rule  = ChunkGatedDeltaRule(d_model, n_heads=n_delta_heads, chunk_size=chunk_size)
        self.fact_search = SingleHeadHierarchicalFactSearch(d_model, d_fact=d_fact, bucket_size=bucket_size, top_k=top_k)
        self.plan_gate   = nn.Linear(d_model * 2, d_model, bias=True)
        self.ffn         = SwiGLU(d_model, d_ff)
        self.slot_mixer  = DoublyStochasticMixer(d_model, n_slots=4)

    def forward(self, M, concept_vec, compute_oracle=False):
        # M: (B, T, 4, D) -> S1=0 (State), S2=1 (Fact), S3=2 (Plan), S4=3 (Scratch)
        w1 = F.softmax(self.w_state_in, dim=0).view(1, 1, 4, 1)
        w2 = F.softmax(self.w_fact_in,  dim=0).view(1, 1, 4, 1)
        x_state = self.norm_s1((M * w1).sum(dim=2))
        x_fact  = self.norm_s2((M * w2).sum(dim=2))

        # 1. Parallel specialized updates written to their dedicated slots
        d_s1 = self.delta_rule(x_state)
        d_s2, route_loss = self.fact_search(x_fact, concept_vec, compute_oracle=compute_oracle)
        s3_cur = self.norm_s3(M[:, :, 2])
        p_g = torch.sigmoid(self.plan_gate(torch.cat([s3_cur, concept_vec], dim=-1)))
        d_s3 = p_g * (concept_vec - s3_cur)

        M = torch.stack([
            M[:, :, 0] + d_s1,
            M[:, :, 1] + d_s2,
            M[:, :, 2] + d_s3,
            M[:, :, 3],
        ], dim=2)

        # 2. Reasoning Core (FFN) reads across ALL 4 slots -> writes into S4 (Scratch)
        wf = F.softmax(self.w_ffn_in, dim=0).view(1, 1, 4, 1)
        x_ffn = self.norm_ff((M * wf).sum(dim=2))
        d_s4 = self.ffn(x_ffn)
        M = torch.stack([M[:, :, 0], M[:, :, 1], M[:, :, 2], M[:, :, 3] + d_s4], dim=2)

        # 3. Safe Doubly-Stochastic Cross-Slot Routing (mHC)
        M = self.slot_mixer(M)
        return M, route_loss


class V02LM(nn.Module):
    def __init__(self, vocab_size, n_layers, d_model, n_delta_heads, d_fact, d_ff, codebook_size=256):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.d_fact = d_fact
        self.n_delta_heads = n_delta_heads
        self.codebook_size = codebook_size

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.chunker = CausalConceptChunkerRVQ(d_model, codebook_size=codebook_size)
        self.layers  = nn.ModuleList([
            V02Layer(d_model, n_delta_heads, d_fact, d_ff) for _ in range(n_layers)
        ])
        self.norm_s2 = RMSNorm(d_model)
        self.norm_s4 = RMSNorm(d_model)

        # Output Heads: Tied LM Head + Direct Copy Gate from S2 (Fact) + Next-Concept & Branching Heads
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self.copy_gate = nn.Linear(2 * d_model, 1, bias=True)
        self.next_concept_head = nn.Linear(d_model, codebook_size, bias=False)
        self.branch_head = nn.Linear(d_model, 4, bias=True)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.copy_gate.bias, -2.0)  # gentle start for verbatim copy gate
        scale = 1.0 / math.sqrt(2.0 * self.n_layers)
        for layer in self.layers:
            layer.delta_rule.o_proj.weight.data.mul_(scale)
            layer.fact_search.o_proj.weight.data.mul_(scale)
            layer.ffn.w_down.weight.data.mul_(scale)
            nn.init.constant_(layer.delta_rule.alpha_proj.bias, 2.0)
            nn.init.constant_(layer.delta_rule.beta_proj.bias, -1.0)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        h0 = self.tok_emb(idx)

        # 1. Causal Dynamic Concept Chunker -> Plan vector (strictly causal!)
        c_vec, p_b, c_idx1, vq_loss, ratio_loss = self.chunker(h0)

        # Initialize 4-slot working memory: [S1:State, S2:Fact, S3:Plan, S4:Scratch]
        M = torch.stack([h0, h0, c_vec, h0], dim=2)

        route_loss_sum = h0.new_zeros(())
        for layer in self.layers:
            M, r_loss = layer(M, c_vec, compute_oracle=(targets is not None))
            route_loss_sum = route_loss_sum + r_loss

        # 2. Final Next-Token Prediction + Direct Verbatim Copy Gate from S2 (Fact)
        s2_out = self.norm_s2(M[:, :, 1])
        s3_out = M[:, :, 2]
        s4_out = self.norm_s4(M[:, :, 3])

        c_gate = torch.sigmoid(self.copy_gate(torch.cat([s2_out, s4_out], dim=-1)))
        logits = self.lm_head(s4_out + c_gate * s2_out)

        if targets is None:
            return logits, None, None

        # Pure Next-Token NLL (exact apples-to-apples metric!)
        nll = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        # Auxiliary NCM Predictive-Concept & Branching Losses (Training Only, zero leakage!)
        if self.training:
            with torch.no_grad():
                is_b = p_b.detach() > 0.5
                is_b[:, 0] = True
                pos = torch.arange(T, device=idx.device).unsqueeze(0).expand(B, T)
                b_pos = torch.where(is_b, pos, torch.full_like(pos, T - 1))
                b_pos_next = torch.cat([b_pos[:, 1:], torch.full((B, 1), T - 1, device=idx.device)], dim=1)
                next_b = torch.flip(torch.cummin(torch.flip(b_pos_next, dims=[1]), dim=1).values, dims=[1])
                c_target = c_idx1.gather(1, next_b)  # concept code of upcoming boundary
                dist = (next_b - pos).clamp(1, 16)
                # Discrete span/branch buckets: {0: 1-2, 1: 3-4, 2: 5-8, 3: 9+}
                b_target = torch.where(dist <= 2, 0, torch.where(dist <= 4, 1, torch.where(dist <= 8, 2, 3)))

            ncm_loss    = F.cross_entropy(self.next_concept_head(s3_out).view(-1, self.codebook_size), c_target.view(-1))
            branch_loss = F.cross_entropy(self.branch_head(s3_out).view(-1, 4), b_target.view(-1))
            route_loss  = route_loss_sum / self.n_layers
            total_loss  = nll + 0.03 * ncm_loss + 0.01 * branch_loss + 0.05 * route_loss + 0.03 * vq_loss + 0.05 * ratio_loss
        else:
            total_loss = nll

        return logits, total_loss, nll

    def kv_cache_bytes_at_context(self, ctx_len, bucket_size=16, bytes_per_elem=2):
        # Single-Head Tier-2 Leaves (2 * d_fact * ctx) + Tier-1 Dual Keys/Vals (3 * d_fact * ctx/Bsz)
        # + Constant O(1) Delta-Rule Matrix State (n_delta_heads * head_dim^2)
        hd = self.d_model // self.n_delta_heads
        per_layer_kv    = (2 * ctx_len + 3 * (ctx_len // bucket_size)) * self.d_fact * bytes_per_elem
        per_layer_state = self.n_delta_heads * hd * hd * 4  # fp32 state
        return self.n_layers * (per_layer_kv + per_layer_state)

# ------------------------------------------------------------------------------
# 6. PARAMETER MATCHING & AUTOMATED ZERO-LEAKAGE CAUSALITY CHECK
# ------------------------------------------------------------------------------
def count_non_emb_params(model):
    return sum(p.numel() for n, p in model.named_parameters() if "tok_emb" not in n and "lm_head" not in n)

def build_matched_pair(cfg):
    tf = TransformerLM(VOCAB_SIZE, cfg["n_layers"], cfg["d_model"], cfg["n_heads"], cfg["d_ff"])
    target_p = count_non_emb_params(tf)

    d_fact = max(32, cfg["d_model"] // 4)        # Single retrieval head!
    n_delta_heads = max(2, cfg["d_model"] // 32) # Head dim = 32 for fast WY solves
    # Auto-tune d_ff so v0.2 matches Transformer non-embedding params within ~1-2%
    best_dff, best_diff = 64, 10**18
    for cand in range(64, cfg["d_ff"] + 128, 32):
        m = V02LM(VOCAB_SIZE, cfg["n_layers"], cfg["d_model"], n_delta_heads, d_fact, cand)
        diff = abs(count_non_emb_params(m) - target_p)
        if diff < best_diff:
            best_diff, best_dff = diff, cand
        del m
    v02 = V02LM(VOCAB_SIZE, cfg["n_layers"], cfg["d_model"], n_delta_heads, d_fact, best_dff)
    return tf, v02

print("\n[2/4] Running strict zero-leakage causality unit test on both architectures...")
set_seed(SEED)
test_tf, test_v02 = build_matched_pair(SCALES[0])
for name, m in [("Transformer", test_tf), ("v0.2", test_v02)]:
    m.to(device).eval()
    x1 = torch.randint(0, VOCAB_SIZE, (2, SEQ_LEN), device=device)
    x2 = x1.clone()
    probe = 100
    x2[:, probe:] = torch.randint(0, VOCAB_SIZE, (2, SEQ_LEN - probe), device=device)
    with torch.no_grad():
        y1, _, _ = m(x1)
        y2, _, _ = m(x2)
    max_diff = (y1[:, :probe] - y2[:, :probe]).abs().max().item()
    assert max_diff < 1e-4, f"CAUSALITY LEAK in {name}: max_diff={max_diff}"
    print(f"  PASS {name:12s} | max future-perturbation leak before t={probe}: {max_diff:.2e}")
del test_tf, test_v02
torch.cuda.empty_cache()

# ------------------------------------------------------------------------------
# 7. TRAINING & EVALUATION LOOP
# ------------------------------------------------------------------------------
@torch.no_grad()
def evaluate_nll(model):
    model.eval()
    losses = []
    for x, y in val_batches:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=dtype):
            _, _, pure_nll = model(x, y)
        losses.append(pure_nll.item())
    model.train()
    return float(np.mean(losses))

def train_model(model, model_label, lr):
    model.to(device)
    model.train()
    # Standard weight decay split (no decay on 1D norms/biases/codebooks)
    decay_p = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2 and "cb" not in n]
    nodec_p = [p for n, p in model.named_parameters() if p.requires_grad and (p.ndim < 2 or "cb" in n)]
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": 0.1}, {"params": nodec_p, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.95), fused=(device.type == "cuda")
    )
    warmup = max(20, int(0.05 * STEPS))
    batcher = StreamBatcher(train_tokens, BATCH_SIZE, SEQ_LEN, seed=SEED)
    toks_per_step = BATCH_SIZE * SEQ_LEN

    history = {"tokens": [], "val_nll": []}
    t_start = time.time()
    running_nll = 0.0

    for step in range(1, STEPS + 1):
        # Cosine LR with linear warmup
        if step <= warmup:
            cur_lr = lr * (step / warmup)
        else:
            prog = (step - warmup) / max(1, STEPS - warmup)
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        x_full, y_full = batcher.next_batch()
        for xm, ym in zip(x_full.chunk(2), y_full.chunk(2)):
            _, total_loss, pure_nll = model(xm, ym)
            (total_loss / 2).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        running_nll += pure_nll.item()

        if step % EVAL_EVERY == 0 or step == STEPS:
            val_nll = evaluate_nll(model)
            elapsed = time.time() - t_start
            seen_toks = step * toks_per_step
            tps = seen_toks / elapsed
            avg_tr = running_nll / (EVAL_EVERY if step % EVAL_EVERY == 0 else (step % EVAL_EVERY))
            running_nll = 0.0
            history["tokens"].append(seen_toks)
            history["val_nll"].append(val_nll)
            print(f"  {model_label:18s} | step {step:4d}/{STEPS} | tr_nll {avg_tr:.4f} | val_nll {val_nll:.4f} | {tps/1e3:6.1f}k tok/s | {elapsed:5.1f}s")

    return history, (STEPS * toks_per_step) / (time.time() - t_start)

# ------------------------------------------------------------------------------
# 8. RUN ALL 6 MODELS (3 SIZES x 2 ARCHITECTURES)
# ------------------------------------------------------------------------------
print(f"\n[3/4] Training 3 matched scales x 2 architectures ({STEPS * BATCH_SIZE * SEQ_LEN / 1e6:.2f}M tokens each)...")
results = {"Transformer": [], "v0.2": []}

for cfg in SCALES:
    set_seed(SEED)
    tf, v02 = build_matched_pair(cfg)
    tf_p  = count_non_emb_params(tf)
    v02_p = count_non_emb_params(v02)
    print(f"\n--- Scale: {cfg['name']} (L={cfg['n_layers']}, d={cfg['d_model']}) | "
          f"Non-Emb Params: TF={tf_p/1e6:.2f}M vs v0.2={v02_p/1e6:.2f}M (diff {(v02_p-tf_p)/tf_p*100:+.1f}%) ---")

    # Train Transformer
    set_seed(SEED)
    hist_tf, tps_tf = train_model(tf, f"TF-{cfg['name']}", cfg["lr"])
    results["Transformer"].append({
        "scale": cfg["name"], "params": tf_p, "val_nll": hist_tf["val_nll"][-1],
        "history": hist_tf, "tps": tps_tf,
        "kv_100k_mb": tf.kv_cache_bytes_at_context(100_000) / (1024**2),
    })
    del tf
    gc.collect(); torch.cuda.empty_cache()

    # Train v0.2
    set_seed(SEED)
    hist_v02, tps_v02 = train_model(v02, f"v0.2-{cfg['name']}", cfg["lr"])
    results["v0.2"].append({
        "scale": cfg["name"], "params": v02_p, "val_nll": hist_v02["val_nll"][-1],
        "history": hist_v02, "tps": tps_v02,
        "kv_100k_mb": v02.kv_cache_bytes_at_context(100_000) / (1024**2),
    })
    del v02
    gc.collect(); torch.cuda.empty_cache()

# ------------------------------------------------------------------------------
# 9. FIT POWER-LAW SCALING SLOPES & PLOT RESULTS
# ------------------------------------------------------------------------------
print("\n[4/4] Fitting Power-Law Scaling Slopes:  L(N) = c * N^(-alpha)")
print("=" * 84)
print(f"{'Model':14s} | {'Scale':7s} | {'NonEmb M':>9s} | {'Val NLL':>8s} | {'PPL':>7s} | {'tok/s':>8s} | {'KV@100k':>9s}")
print("-" * 84)

slopes = {}
for arch in ["Transformer", "v0.2"]:
    Ns = np.array([r["params"] for r in results[arch]], dtype=np.float64)
    Ls = np.array([r["val_nll"] for r in results[arch]], dtype=np.float64)
    # Log-log OLS: log(L) = -alpha * log(N) + b
    m_slope, b_int = np.polyfit(np.log(Ns), np.log(Ls), 1)
    alpha = -m_slope
    r2 = np.corrcoef(np.log(Ns), np.log(Ls))[0, 1] ** 2
    slopes[arch] = (alpha, b_int, r2)
    for r in results[arch]:
        print(f"{arch:14s} | {r['scale']:7s} | {r['params']/1e6:8.2f}M | {r['val_nll']:8.4f} | "
              f"{math.exp(r['val_nll']):7.2f} | {r['tps']/1e3:6.1f}k | {r['kv_100k_mb']:7.1f}MB")
    print("-" * 84)

a_tf, b_tf, r2_tf = slopes["Transformer"]
a_v2, b_v2, r2_v2 = slopes["v0.2"]
print(f"SCALING SLOPE SUMMARY (Higher alpha = steeper improvement as you scale params):")
print(f"  Transformer : alpha = {a_tf:.4f}  (R^2 = {r2_tf:.4f})")
print(f"  v0.2        : alpha = {a_v2:.4f}  (R^2 = {r2_v2:.4f})  |  Delta alpha = {a_v2 - a_tf:+.4f} ({(a_v2/a_tf - 1)*100:+.1f}%)")
print("=" * 84)

# 3-Panel Publication-Style Plot
fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), dpi=130)
colors = {"Transformer": "#2563eb", "v0.2": "#dc2626"}
markers = {"Transformer": "o", "v0.2": "s"}

# Panel 1: Log-Log Parameter Scaling Law
ax = axes[0]
for arch in ["Transformer", "v0.2"]:
    Ns = np.array([r["params"] for r in results[arch]])
    Ls = np.array([r["val_nll"] for r in results[arch]])
    alpha, b_int, _ = slopes[arch]
    ax.loglog(Ns / 1e6, Ls, markers[arch], color=colors[arch], markersize=9, label=f"{arch} (α = {alpha:.4f})")
    n_grid = np.geomspace(Ns.min() * 0.85, Ns.max() * 1.15, 100)
    ax.loglog(n_grid / 1e6, np.exp(b_int) * (n_grid ** (-alpha)), "--", color=colors[arch], alpha=0.75, lw=2)
    for r in results[arch]:
        ax.annotate(r["scale"][0], (r["params"]/1e6, r["val_nll"]), textcoords="offset points", xytext=(6, 4), fontsize=9, color=colors[arch])
ax.set_title("Scaling Law Slope (Log-Log)", fontsize=12, fontweight="bold")
ax.set_xlabel("Non-Embedding Parameters (Millions)")
ax.set_ylabel("Held-Out Validation Loss (Pure NLL)")
ax.grid(True, which="both", alpha=0.25)
ax.legend(frameon=True, fontsize=10)

# Panel 2: Validation Loss Learning Curves
ax = axes[1]
lstyles = {"Small": ":", "Medium": "--", "Large": "-"}
for arch in ["Transformer", "v0.2"]:
    for r in results[arch]:
        toks_m = np.array(r["history"]["tokens"]) / 1e6
        ax.plot(toks_m, r["history"]["val_nll"], linestyle=lstyles[r["scale"]], marker=markers[arch],
                markersize=4, color=colors[arch], lw=1.8, label=f"{arch[:2]}-{r['scale']}")
ax.set_title("Validation NLL vs. Training Tokens", fontsize=12, fontweight="bold")
ax.set_xlabel("Tokens Seen (Millions)")
ax.set_ylabel("Held-Out Validation Loss (Pure NLL)")
ax.grid(True, alpha=0.25)
ax.legend(ncol=2, fontsize=8.5, frameon=True)

# Panel 3: Val Loss vs. Projected 100k-Context KV-Cache Footprint
ax = axes[2]
for arch in ["Transformer", "v0.2"]:
    kvs = [r["kv_100k_mb"] for r in results[arch]]
    Ls  = [r["val_nll"] for r in results[arch]]
    ax.plot(kvs, Ls, f"-{markers[arch]}", color=colors[arch], markersize=8, lw=2, label=arch)
    for r in results[arch]:
        ax.annotate(r["scale"], (r["kv_100k_mb"], r["val_nll"]), textcoords="offset points", xytext=(6, 4), fontsize=9, color=colors[arch])
ax.set_xscale("log")
ax.set_title("Quality vs. Memory @ 100k Context", fontsize=12, fontweight="bold")
ax.set_xlabel("Inference KV/Memory Bank Footprint at 100k Tokens (MB, log)")
ax.set_ylabel("Held-Out Validation Loss (Pure NLL)")
ax.grid(True, which="both", alpha=0.25)
ax.legend(frameon=True, fontsize=10)

plt.tight_layout()
plt.show()

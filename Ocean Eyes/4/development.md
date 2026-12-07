The summarised conversation:
-
# ThinkStream Development Log (v1 -> v7.1 / ThinkStream-Fast)
> Goal: Design a human-like post-Transformer architecture with constant O(1) working memory, sparse episodic recall, silent adaptive latent reasoning, and strong scaling toward general intelligence.
> Status: Pre-v8 Milestone (v8 Max-IQ scaling test pending).

---

## Phase 0 — Initial Cognitive Design (v1 Concept)
**Original Intuitions:**
- Replace Transformers' unbounded O(N^2) KV cache and rigid per-token compute with a brain-inspired 3-stage system:
  1. **Multi-Head RNN Encoder** — multiple specialized memory heads (solving single-vector amnesia & slow sequential training).
  2. **TRM-Style Recursive Thinking Backbone** — tiny shared Transformer looping silently in a fixed latent space before speaking.
  3. **Impulse-Control Thinking Gate + Lightweight Decoder** — model only opens its mouth once silent thinking finishes.

**Core Engineering Foundations Chosen:**
- **Multi-Head Gated DeltaNet** (2D matrix whiteboards per head with erase-before-write Delta Rule + parallel chunk training).
- **Fixed Latent Workspace** (M concept slots instead of a single vector bottleneck).
- **Hippocampal Indexing Theory** (archive raw variable-length Pages + tiny searchable Index Cards; open only Top-K verbatim pages).
- **Human-Stream Interleaving** (Think -> Speak a thought chunk -> Listen to self -> Repeat).
- **Initial Lab Benchmark:** TinyStories (character names, plot consistency, lightweight single-GPU iteration).

---

## v2.0 — Dual-Gate Variable-Boundary Prototype
- **Hardware / Size:** Colab L4 | 33.24M params | TinyStories
- **Key Additions:**
  - Added **Gate 2 (Pause-to-Think Gate)** + **Uncertainty Rescue (entropy trigger)** + **Dynamic Thought Segmenter** (4–32 tokens) for natural diverse sentence/clause boundaries.
  - Fixed initial OOM (21 GB -> low VRAM) by running the 50k-vocab `lm_head` only on non-padded tokens (`batch=8, grad_accum=4`).
- **Results (to Step 850 before disconnect):**
  - LM Loss: `77.321` (Step 25) -> `4.304` (Step 850) | Speed: `103s` / 25 steps.
  - **What Worked:** Gate 2 immediately learned natural diverse boundaries (`4–12` tok, `PauseGate(0.99)` on periods, `0.72` on `", but"`).
  - **Bugs Exposed:**
    1. Token-by-token 256-step Python DeltaNet loop was painfully slow (`103s`/25 steps).
    2. Default `std=1.0` embedding init exploded initial loss to `77.3` (should be ~`10.8`), wasting ~200 steps.
    3. `Think[T1->T4]` was completely flat (`[4.30 -> 4.30 -> 4.31 -> 4.31]`) because the 2-layer Decoder bypassed `y` via raw Hippocampal pages, detached TRM overwrote `y`, and `explore_noise` fooled Gate 1.

---

## v2.1 — Chunk-Parallel DeltaNet + Pure-Mouth Decoder + Residual TRM
- **Hardware / Size:** Colab L4 | 30.89M params | TinyStories
- **Key Changes:**
  - Replaced sequential Python loop with exact **Chunk-Parallel Gated DeltaNet UT-transform** (`block_size=32`, 8 chunks).
  - Proper `std=0.02` init; removed Decoder Hippocampal bypass (1-layer Pure Mouth reads ONLY `y`, 24 slots); connected residual TRM updates; removed `explore_noise`.
- **Results (1,500 steps):**
  - Speed jumped **2.6x** (`103s` -> `~39s`/25 steps); initial LM fixed (`8.795`); final LM **`2.578–2.978`**.
  - **First real monotonic thinking curve** (`3.52 -> 3.51 -> 3.50 -> 3.48`, `2.81 -> 2.78 -> 2.77 -> 2.77`) and fluent multi-turn dialogue across chunks.
  - **Bottlenecks Found:** Peak VRAM hit `20.6 GB` (4 live logit tensors); Tick 1 was already 6 layers deep (leaving small `~0.04` nat gain for T2–T4); character drift (`"Lily"` -> `"He"`).

---

## v2.2 — Multi-Timescale Head Spectrum + Clean Single-Story Stream + Immediate Echo
- **Hardware / Size:** Colab L4 | 28.52M params | TinyStories
- **Key Discovery & Changes:**
  - **Goldfish Memory Bug Found:** Uniform forget bias `+2.0` (`alpha=0.88`) gave all 8 heads a `5.5`-token half-life (`0.88^20 = 0.07`), erasing `"Lily"` within 2 sentences. Replaced with **Multi-Timescale Head Spectrum** (`bias = linspace(1.5, 6.2)` -> `3.5`-tok syntax heads to `340`-tok whole-story entity heads).
  - Switched to 1 clean story per row (eliminated cross-story memory bleed).
  - Added **Immediate Continuity Echo** (always keeps last page) + Top-2 strictly older Hippocampal pages; shallow 1-layer TRM; checkpointed `lm_head` (`batch=24, grad_accum=1`).
- **Results (2,000 steps):**
  - Speed **`~19s`/25 steps (5.4x faster than v2.0)**; Peak VRAM **`12.3 GB`**; `T1 -> T2` gain widened (`-0.05` to `-0.07` nats); Gate 1 adapted to `2t`.
  - **Bottleneck Discovered ("The Starved Encoder"):** LM stalled around `~2.65–3.15` from Step 775–2000 because the 2-layer Encoder received zero direct language supervision and the 1-layer Mouth cold-started from bare `"."`.

---

## v2.3 — Directly Supervised 4-Layer Encoder (`EncLM`) + Seamless Boundary Handoff
- **Hardware / Size:** Colab L4 | 34.59M params | TinyStories
- **Key Changes:**
  - Added causal auxiliary next-token loss (`EncLM`, 0 extra params, 0 inference cost) directly on a deeper 4-layer Multi-Timescale DeltaNet Encoder.
  - Added contextual boundary handoff (`h_end`) into Decoder Token 0; upgraded Mouth to 2 layers.
- **Results (2,000 steps):**
  - **Shattered the `3.0` LM wall:** dropped from `3.15` -> **`2.154–2.681`** (`12.3 GB` VRAM, `~35s`/25 steps).
  - **100% character & object lock-in across entire stories** (kept `"Lily"`, `"she"`, `"garden"`, and inferred `"can't open the door"` six thoughts after `"shiny blue key"`).
  - Beat raw `EncLM` on harder batches (`2.859 vs 2.954`, `2.505 vs 2.574`).
  - **Remaining Hot Spots:** Prefrontal amnesia (`y`/`z` reset blank between thoughts); Hippocampal tunnel vision (stuck on `Recall:[1, 2]`); redundant Mouth/Ears re-encoding; unfair `EncLM` scoring (included easy Chunk 0).

---

## v3 — 2-Layer Specialized TRM + Persistent Carryover + Safe JEPA + 4-Tag IOR Hippocampus
- **Hardware / Size:** Colab L4 | 37.85M params | TinyStories
- **Key Changes:**
  - **2-Layer Specialized TRM** (Layer 1 = Fact Integrator, Layer 2 = Abstract Planner).
  - **Persistent Prefrontal Carryover** (`y_horizon`, 8 slots) + **Safe Split-Slot Contrastive JEPA** (InfoNCE instead of MSE to avoid averaging blur, `y_speak` detached, delayed warmup after Step 300).
  - **Multi-Tag Hippocampus** (4 diverse facet tags/page) + **Inhibition of Return (IOR)** across thinking ticks + **Top-Down Thought Stamp**.
- **Results (2,000 steps, same seed as v2.3):**
  - **IOR completely fixed `[1, 2]` tunnel vision** (`Recall:[1,2]->[0,2]->[3,1]->[3,0]`) and produced noticeably cleaner narrative arcs.
  - **Safe JEPA reached `16–20%` top-1 2-thoughts-ahead accuracy** (~50x random).
  - **2 Subtle Bugs Caught:** (1) Attaching JEPA to Tick 4 caused a small Tick-4 dip (`2.26 -> 2.24 -> 2.22 -> 2.24`); (2) shrinking Decoder speech slots `24 -> 16` caused a `+0.03` LM slip (`2.188 vs 2.154`).
  - **Strategic Insight:** Outgrew pure TinyStories—needed a real multi-hop memory/reasoning stress test + parameter-matched Transformer baseline.

---

## v4.0 -> v4.2 — Unified System 1 + System 2 & First Head-to-Head vs. Modern Llama Transformer
- **Hardware:** Kaggle `GPU T4 x2` (`fp16` + `GradScaler`, `-1e4` safe masks; ThinkStream on GPU 0, Modern Llama Transformer with RoPE+SwiGLU+FlashAttn on GPU 1).
- **Benchmark:** `70% TinyStories + 30% Unseen 2-Hop Memory & Logic Stories` (256 tokens).

### v4.0 (`37.18M` vs `37.00M` Llama TF)
- Merged Ears + Mouth into ONE unified 6-layer DeltaNet (`4` lower + `2` upper) with `SteeringPort` in the middle, **Tick 0 = Pure System 1 Autopilot**, full `32` slots (`24` steer + `8` horizon), JEPA moved onto `PrefrontalCarryover` (fixed Tick-4 dip; JEPA hit `16.2%`).
- **Bug Caught ("System 1 Autopilot Starvation"):** Burying `SteeringPort` behind 2 upper DeltaNet layers starved System 2 (`T0 == T1 == T2 == T3 == T4`, `SYS1-AUTO` 100%).

### v4.1 (`38.4M` vs `38.8M` Llama TF)
- Ran all 6 DeltaNet layers **ONCE** (`T0`), moved System 2 to a detached 1-hop `ResidualSteeringHead` with per-token Override Gate.
- **Results (to Step 650 before OOM at `14.0 GB`):** System 1 beat 38.8M Llama TF by `-0.15` to `-0.26` nats (`1.95 vs 2.21`). Step 500 2-Hop Exam exposed **"Hard Top-K Exploration Deadlock"** (TF hit `48.5%` while Hard Top-2 Hippocampus stalled at `37.4%` because unselected pages got zero gradient).

### v4.2 (`38.4M` vs `38.8M` Llama TF — Deadlock-Free Hippocampus)
- Added 1-slot **Soft Table-of-Contents Readout** across all `P x 4` Index Tags + un-cancelled full-softmax Top-2 opening; OOM-proof `batch=8, grad_accum=2` (`6.6 GB` VRAM).
- **Results (Full 2,000 steps):**
  - **Beat 38.8M Modern Llama Transformer on EVERY metric:**
    - Overall LM: **`2.37 vs 2.49`** (`1.43 vs 1.54`, `1.66 vs 1.85`) in pure O(1) working memory.
    - Unseen 24-Story 2-Hop Recall Exam: **`67.7%` (Payoff Loss `0.109`) vs Transformer `60.6%` (`0.130`)** (+7.1% accuracy!).
    - Safe JEPA: **`32.8%`** top-1 lookahead accuracy.
  - **Scientific Twist:** System 1's 340-tok heads held 200-tok stories alone (`T0: 66.7%` vs `T4: 67.7%`), leaving System 2 mostly idle.

---

## v5 — 1,024-Token Long-Context Hippocampal Rescue Torture Test
- **Hardware / Size:** Kaggle `T4 x2` | `38.36M` vs `38.77M` Modern Llama Transformer | `seq_len = 1,024`
- **Setup:** Buried two 2-hop chains in Pages 0–3, flooded System 1 with ~720 tokens of real unseen TinyStories chapters, tested 450-tok & 850-tok recall. Tested experimental Surprise-Weighted System 2 loss.
- **Results (1,500 steps, `4.5 GB` GPU0 / `2.8 GB` GPU1):**
  - **Win:** System 1 beat the 38.8M Full-Attention Llama Transformer on **every single step (25 -> 1500)** at `1,024` tokens (`1.63 vs 1.71`), Safe JEPA hit **`34.6%`**.
  - **2 Critical Bugs Caught:**
    1. Surprise importance-weighting broke probability calibration, making `T1..T4` (`1.70`) `+0.07` worse than `T0` (`1.63`).
    2. **Timestamp Recency Collapse (`0.0%` Hippocampus Hit Rate vs `68%` random!):** Time-drifting DeltaNet states + `h_narr` stamps acted like a clock inside Index Tags, teaching the Hippocampus to ONLY open recent pages and avoid Pages 0–5.

---

## v6 — Timestamp-Free Content Hippocampus + System-2 Grokking Gym
- **Hardware / Size:** Kaggle `T4 x2` | `40.2M` vs `40.5M` (12L Modern Llama Transformer)
- **Key Changes:**
  - Built **1-layer local `ContentPurePageEncoder`** on raw token embeddings (zero global timestamp!); dropped broken surprise weighting.
  - Trained 3,000 steps on `50% TinyStories + 25% Silent 3-Hop Chains` (skips intermediate holder `B`) `+ 25% Silent 2–4 Step Math` (no CoT).
- **Results (3,000 steps, `6.6 GB` VRAM):**
  - **Timeless Hippocampus Hit Rate jumped `0.0% -> 87.5%–91.7%`!**
  - **Beat 40.5M 12-Layer Modern Llama Transformer on ALL THREE benchmarks:**
    - LM Loss: **`0.88 vs 0.96`** (`2.27 vs 2.48`).
    - Unseen Silent 3-Hop Recall: **`57.5% vs 50.2%`** (+7.3%).
    - Unseen Silent 2–4 Step Math: **`12.5%` (peak `16.7%`) vs `4.2%` (peak `12.5%`)**.
  - **Bug Caught:** Inside `ResidualSteeringHead`, `ffn(q + c_out)` still passed `h_sys1` (`q`) directly into the FFN, acting as a 7th System 1 layer and keeping `T1 == T2 == T3 == T4`.

---

## v7 & v7.1 — True No-Bypass Looped Brain + Test-Time Extrapolation
- **Hardware / Size:** Kaggle `T4 x2` | `35.27M` vs `35.23M` (9L Modern Llama Transformer)
- **Key Breakthrough:** Removed the giant 6-layer bypass completely! Lean 3-layer DeltaNet Ears -> **No-Bypass Looped Prefrontal Core** (`2L TRM` + `Timeless Hippocampus` + weight-tied `LoopedMouthBlock`). **Effective depth literally = Thinking Ticks (`T1 = 1 loop` -> `T4 = 4 loops`).**
- **v7 Results (3,000 steps, 40% TinyStories / 30% 3-Hop / 30% Math):**
  - **`100.0%` Timeless Hippocampus Hit Rate** across all exams (Steps 1250–3000).
  - **First monotonic tick-by-tick reasoning climb (Step 2750):**
    - Silent 3-Hop: **`48.8% -> 49.8% -> 50.8% -> 51.9%`**
    - Silent Math: **`20.8% -> 25.0%`**
  - Beat Llama TF on overall LM (`1.98 vs 2.13`, `0.73 vs 0.76`) with coherent looped streaming stories.
- **v7.1 Results (4,500 steps, Sustained Grokking LR + Max-Token Gate 1 + `Tick 1 -> 8` Extrapolation Probe):**
  - **Beat 35.2M Modern Llama Transformer on Silent 2–4 Step Math (`33.3% vs 29.2%`)** with zero CoT tokens!
  - **True Test-Time Extrapolation Proven (trained ONLY on 4 ticks):**
    - Math Answer Loss dropped monotonically past training depth to **Tick 6**:
      `T1 1.923 -> T2 1.863 -> T3 1.830 -> T4 1.813 -> T5(EX) 1.804 -> T6(EX) 1.801`.
  - **2 Final Polish Fixes Exposed:** Tick

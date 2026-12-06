[Incoming Words / Live Spoken Words]
                                              │
                                              ▼
┌──────────────────────────────────────────────────────────────────────────────────────────┐
│ STAGE 1A — FAST SENSORY EARS (3-Layer Multi-Timescale Gated DeltaNet)                    │
│  • 8 Heads = 8 independent 48×48 Matrix Whiteboards (Erase-Before-Write Delta Rule)      │
│  • Multi-Timescale Spectrum: Head 0 (~3.5w grammar) ──► Head 7 (~340w whole-story!)      │
│  • Runs in O(N) chunk-parallel during training & O(1) memory during streaming speech     │
│  • Emits: (a) Shallow contextual stream h_ears   (b) Fixed 32-slot Workspace x           │
└───────────────┬──────────────────────────────────────────────────┬───────────────────────┘
                │                                                  │
                │ Raw Page Tokens (NO global timestamp!)           │
                ▼                                                  │
┌──────────────────────────────────────────────────────────┐       │
│ STAGE 1B — TIMELESS CONTENT HIPPOCAMPUS (100% Hit Rate!) │       │
│  • 1-Layer local ContentPageEncoder on raw word embs     │       │
│    (ZERO clock drift -> same tags at Token 20 or 5,000!) │       │
│  • Extracts 4 Diverse Facet Tags/Page (WHO/WHAT/WHERE/..)│       │
│  • Soft Table-of-Contents Readout + Sparse Top-2 Opening │       │
│  • Inhibition of Return (IOR): suppresses opened pages   │       │
│    on the next tick -> forces true multi-hop search!     │       │
└───────────────────────────────┬──────────────────────────┘       │
                                │ [ToC + Echo + Top-2 Pages]       │ Fixed Workspace x
                                ▼                                  ▼
┌──────────────────────────────────────────────────────────────────────────────────────────┐
│ STAGE 2 — NO-BYPASS LOOPED PREFRONTAL BRAIN (Depth LITERALLY = Thinking Ticks!)          │
│                                                                                          │
│  Persistent Plot Horizon (8 slots carried by PrefrontalCarryover + Safe JEPA Lookahead)  │
│  + 24 Speech-Plan Slots (y_steer)  |  32 Scratchpad Slots (z)  |  Live Chunk Stream (h)  │
│                                                                                          │
│  ┌──────────────► SILENT RECURSIVE LOOP (Tick 1 = Fast Sys1 | Ticks 2..4+ = Deep Sys2)   │
│  │  1. Scratchpad:   z = z + scale * TRM(x + y + z)                                      │
│  │  2. Memory Hop:   Query Timeless 4-Tag Hippocampus (with IOR penalty!)                │
│  │  3. 2-Layer TRM:  L1 Fact Integrator (cross-attn) -> L2 Abstract Planner (self-attn)  │
│  │  4. Looped Mouth: h = LoopedMouthBlock(h, y_steer)   [NO bypass to lm_head!]          │
│  │                                                                                       │
│  │            ╔═════════════════════════════════════════════════════════╗                │
│  │            ║ GATE 1: THINKING GATE (v7.1 Max-Token Gain Target!)     ║                │
│  │            ║ "Does ANY critical word need another thinking loop?"    ║                │
│  │            ╚════════╤═══════════════════════════════════════╤════════╝                │
│  │         [YES: Loop] │                                       │ [NO: Ready to Speak!]   │
│  └─────────────────────┘                                       ▼                         │
└────────────────────────────────────────────────────────────────┼─────────────────────────┘
                                                                 │ Finished h (1..4+ loops)
                                                                 ▼
┌──────────────────────────────────────────────────────────────────────────────────────────┐
│ STAGE 3 — SPEECH HEAD + GATE 2 (Pause-to-Think Gate)                                     │
│  • Emits next word w_t (weight-tied lm_head)                                             │
│  • GATE 2 inspects [h_out, emb(w_t)] -> natural variable sentence/clause pacing (6–32w)  │
│  • Live Feedback: w_t feeds straight back into Stage 1A Ears (ZERO re-encoding!)         │
└──────────────────────────────────────────────────────────────────────────────────────────┘

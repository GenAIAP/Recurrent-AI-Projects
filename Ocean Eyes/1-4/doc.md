<img width="2321" height="663" alt="image" src="https://github.com/user-attachments/assets/024a1649-6fed-459d-85bf-d169ac0654be" />v0.2:
Device: cuda (NVIDIA L4) | AMP dtype: torch.bfloat16

[1/4] Loading & tokenizing TinyStories...
Ready in 16.2s | Train: 26.52M toks | Val: 0.51M toks

[2/4] Running strict zero-leakage causality unit test on both architectures...
  PASS Transformer  | max future-perturbation leak before t=100: 0.00e+00
  PASS v0.2         | max future-perturbation leak before t=100: 0.00e+00

[3/4] Training 3 matched scales x 2 architectures (18.43M tokens each)...

--- Scale: Small (L=4, d=128) | Non-Emb Params: TF=0.80M vs v0.2=0.79M (diff -1.4%) ---
  TF-Small           | step  300/1500 | tr_nll 5.2563 | val_nll 3.7790 |   96.6k tok/s |  38.1s
  TF-Small           | step  600/1500 | tr_nll 3.5416 | val_nll 3.3445 |   96.8k tok/s |  76.1s
  TF-Small           | step  900/1500 | tr_nll 3.1701 | val_nll 3.0553 |   97.0k tok/s | 114.1s
  TF-Small           | step 1200/1500 | tr_nll 2.9228 | val_nll 2.8669 |   97.0k tok/s | 152.0s
  TF-Small           | step 1500/1500 | tr_nll 2.7710 | val_nll 2.7592 |   97.0k tok/s | 190.0s
  v0.2-Small         | step  300/1500 | tr_nll 4.7743 | val_nll 3.3933 |   31.2k tok/s | 118.2s
  v0.2-Small         | step  600/1500 | tr_nll 3.1205 | val_nll 2.9587 |   31.1k tok/s | 236.8s
  v0.2-Small         | step  900/1500 | tr_nll 2.7957 | val_nll 2.7180 |   31.1k tok/s | 355.6s
  v0.2-Small         | step 1200/1500 | tr_nll 2.6076 | val_nll 2.5690 |   31.2k tok/s | 472.4s
  v0.2-Small         | step 1500/1500 | tr_nll 2.4970 | val_nll 2.5005 |   31.3k tok/s | 588.3s

--- Scale: Medium (L=6, d=256) | Non-Emb Params: TF=4.82M vs v0.2=4.83M (diff +0.2%) ---
  TF-Medium          | step  300/1500 | tr_nll 4.7128 | val_nll 3.5700 |   68.4k tok/s |  53.9s
  TF-Medium          | step  600/1500 | tr_nll 3.2840 | val_nll 3.0996 |   68.7k tok/s | 107.4s
  TF-Medium          | step  900/1500 | tr_nll 2.9109 | val_nll 2.7825 |   68.7k tok/s | 161.0s
  TF-Medium          | step 1200/1500 | tr_nll 2.6417 | val_nll 2.5850 |   68.7k tok/s | 214.6s
  TF-Medium          | step 1500/1500 | tr_nll 2.4820 | val_nll 2.4669 |   68.7k tok/s | 268.3s
  v0.2-Medium        | step  300/1500 | tr_nll 4.2484 | val_nll 3.0432 |   21.6k tok/s | 170.3s
  v0.2-Medium        | step  600/1500 | tr_nll 2.8112 | val_nll 2.6434 |   21.7k tok/s | 339.1s
  v0.2-Medium        | step  900/1500 | tr_nll 2.5067 | val_nll 2.4196 |   21.8k tok/s | 506.7s
  v0.2-Medium        | step 1200/1500 | tr_nll 2.3066 | val_nll 2.2720 |   21.8k tok/s | 674.9s
  v0.2-Medium        | step 1500/1500 | tr_nll 2.1924 | val_nll 2.1958 |   21.9k tok/s | 843.3s

--- Scale: Large (L=8, d=384) | Non-Emb Params: TF=14.46M vs v0.2=14.33M (diff -0.8%) ---
  TF-Large           | step  300/1500 | tr_nll 4.5474 | val_nll 3.4439 |   42.8k tok/s |  86.2s
  TF-Large           | step  600/1500 | tr_nll 3.1698 | val_nll 3.0098 |   42.8k tok/s | 172.4s
  TF-Large           | step  900/1500 | tr_nll 2.8109 | val_nll 2.6923 |   42.8k tok/s | 258.4s
  TF-Large           | step 1200/1500 | tr_nll 2.5369 | val_nll 2.4702 |   42.8k tok/s | 344.5s
  TF-Large           | step 1500/1500 | tr_nll 2.3712 | val_nll 2.3558 |   42.8k tok/s | 430.5s
  v0.2-Large         | step  300/1500 | tr_nll 4.0489 | val_nll 2.9604 |   13.1k tok/s | 281.8s
  v0.2-Large         | step  600/1500 | tr_nll 2.7012 | val_nll 2.5529 |   13.1k tok/s | 563.6s
  v0.2-Large         | step  900/1500 | tr_nll 2.3849 | val_nll 2.2877 |   13.1k tok/s | 845.5s
  v0.2-Large         | step 1200/1500 | tr_nll 2.1791 | val_nll 2.1432 |   13.1k tok/s | 1127.0s
  v0.2-Large         | step 1500/1500 | tr_nll 2.0605 | val_nll 2.0650 |   13.1k tok/s | 1408.8s

[4/4] Fitting Power-Law Scaling Slopes:  L(N) = c * N^(-alpha)
====================================================================================
Model          | Scale   |  NonEmb M |  Val NLL |     PPL |    tok/s |   KV@100k
------------------------------------------------------------------------------------
Transformer    | Small   |     0.80M |   2.7592 |   15.79 |   97.0k |   195.3MB
Transformer    | Medium  |     4.82M |   2.4669 |   11.79 |   68.7k |   585.9MB
Transformer    | Large   |    14.46M |   2.3558 |   10.55 |   42.8k |  1171.9MB
------------------------------------------------------------------------------------
v0.2           | Small   |     0.79M |   2.5005 |   12.19 |   31.3k |    53.5MB
v0.2           | Medium  |     4.83M |   2.1958 |    8.99 |   21.9k |   160.4MB
v0.2           | Large   |    14.33M |   2.0650 |    7.89 |   13.1k |   320.8MB
------------------------------------------------------------------------------------
SCALING SLOPE SUMMARY (Higher alpha = steeper improvement as you scale params):
  Transformer : alpha = 0.0555  (R^2 = 0.9903)
  v0.2        : alpha = 0.0667  (R^2 = 0.9962)  |  Delta alpha = +0.0112 (+20.2%)
====================================================================================

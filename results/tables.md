## survey

| op | what changes | results for the same row | max abs diff |
|:---|:---|:---|:---|
| F.linear qkv [128->384] | rows in the call (1-256) | 3 distinct of 256 (same bits within 1 / 2-5 / 6-256 rows) | 6.0e-07 |
| tiled_linear (invariant) qkv [128->384] | rows in the call (1-256) | 1 distinct of 256 | 0 |
| F.linear fc [128->512] | rows in the call (1-256) | 3 distinct of 256 (same bits within 1 / 2-5 / 6-256 rows) | 4.8e-07 |
| tiled_linear (invariant) fc [128->512] | rows in the call (1-256) | 1 distinct of 256 | 0 |
| F.linear fc_out [512->128] | rows in the call (1-256) | 3 distinct of 256 (same bits within 1 / 2-15 / 16-256 rows) | 7.2e-07 |
| tiled_linear (invariant) fc_out [512->128] | rows in the call (1-256) | 1 distinct of 256 | 0 |
| F.linear lm_head [128->257] | rows in the call (1-256) | 3 distinct of 256 (same bits within 1 / 2-5 / 6-256 rows) | 1.0e-06 |
| tiled_linear (invariant) lm_head [128->257] | rows in the call (1-256) | 1 distinct of 256 | 0 |
| LayerNorm | rows in the call (1-256) | 1 distinct of 256 | 0 |
| RMSNorm (F.rms_norm) | rows in the call (1-256) | 1 distinct of 256 | 0 |
| RMSNorm (x * rsqrt(mean(x^2))) | rows in the call (1-256) | 1 distinct of 256 | 0 |
| softmax over the vocabulary | rows in the call (1-256) | 1 distinct of 256 | 0 |
| log_softmax over the vocabulary | rows in the call (1-256) | 1 distinct of 256 | 0 |
| SDPA | decode rows in the call (1-64) | 1 distinct of 5 | 0 |
| SDPA | masked padding keys (0-63) | up to 4 distinct of 64 per context length; 4 of 5 context lengths vary | 8.9e-08 |
| SDPA | prefill vs decode (each position) | 191 of 192 positions differ | 1.1e-06 |
| SDPA | chunked prefill size (1-100 vs whole) | 5 distinct of 7 | 1.1e-06 |
| manual (matmul, softmax, matmul) | decode rows in the call (1-64) | 2 distinct of 5 | 1.2e-07 |
| manual (matmul, softmax, matmul) | masked padding keys (0-63) | up to 3 distinct of 64 per context length; 4 of 5 context lengths vary | 3.0e-08 |
| manual (matmul, softmax, matmul) | prefill vs decode (each position) | 191 of 192 positions differ | 6.0e-07 |
| manual (matmul, softmax, matmul) | chunked prefill size (1-100 vs whole) | 3 distinct of 7 | 6.0e-07 |
| tile_attention (invariant) | decode rows in the call (1-64) | 1 distinct of 5 | 0 |
| tile_attention (invariant) | masked padding keys (0-63) | 1 distinct of 64 per context length; 0 of 5 context lengths vary | 0 |
| tile_attention (invariant) | prefill vs decode (each position) | 0 of 192 positions differ | 0 |
| tile_attention (invariant) | chunked prefill size (1-100 vs whole) | 1 distinct of 7 | 0 |
| paged gather (index_select of pages) | page size (1-256) | 1 distinct of 5 | 0 |

## variation

| condition (vs. reference) | default: positions differing | default: max abs logit diff | default: expected flips per 1M tokens | default: sequences diverged | linear only: positions differing | attention only: positions differing | invariant: positions differing |
|:---|---:|---:|---:|---:|---:|---:|---:|
| batch composition: 2 concurrent | 2,048 / 2,048 | 1.3e-05 | 3.93 | 0 | 0 | 2,048 | 0 |
| batch composition: 4 concurrent | 2,048 / 2,048 | 1.3e-05 | 3.93 | 0 | 0 | 2,048 | 0 |
| batch composition: 8 concurrent | 2,048 / 2,048 | 1.5e-05 | 5.67 | 0 | 0 | 2,048 | 0 |
| batch composition: 16 concurrent | 2,048 / 2,048 | 1.5e-05 | 5.85 | 0 | 128 | 2,048 | 0 |
| batch composition: 32 concurrent | 2,048 / 2,048 | 1.5e-05 | 5.87 | 0 | 128 | 2,048 | 0 |
| batch composition: 64 concurrent | 2,048 / 2,048 | 1.5e-05 | 5.87 | 0 | 128 | 2,048 | 0 |
| batch composition: 128 concurrent | 2,048 / 2,048 | 1.5e-05 | 5.87 | 0 | 128 | 2,048 | 0 |
| batch composition: 256 concurrent | 2,048 / 2,048 | 1.5e-05 | 5.87 | 0 | 128 | 2,048 | 0 |
| chunked prefill: chunks of 8 | 2,048 / 2,048 | 9.1e-06 | 3.24 | 0 | 2,048 | 2,048 | 0 |
| chunked prefill: chunks of 32 | 1,984 / 2,048 | 8.3e-06 | 2.69 | 0 | 1,984 | 1,024 | 0 |
| KV paging: 8-slot pages | 1,919 / 2,048 | 8.1e-06 | 2.97 | 0 | 1,919 | 0 | 0 |
| KV paging: 32-slot pages | 0 / 2,048 | 0 | 0.00 | 0 | 0 | 0 | 0 |
| KV paging: one 256-slot page (contiguous) | 0 / 2,048 | 0 | 0.00 | 0 | 0 | 0 | 0 |
| preemption + recompute: 32 concurrent, small KV pool vs ample (8 preemptions, 969 tokens recomputed) | 703 / 2,048 | 1.3e-05 | 1.39 | 0 | 269 | 677 | 0 |
| trainer forward vs sampler: one sequence at a time | 2,048 / 2,048 | 1.8e-05 | 6.49 | 0 | 2,047 | 2,048 | 0 |
| trainer forward vs sampler: padded batch of 32 | 2,048 / 2,048 | 1.8e-05 | 6.50 | 0 | 2,047 | 2,048 | 0 |

## onpolicy

| ops | RL step | tokens with a logprob gap | max abs gap | max abs sequence log-ratio | importance ratio range | mean per-token KL(sampler, trainer) |
|:---|---:|---:|---:|---:|---:|---:|
| default | 0 | 2,755 / 4,096 | 8.1e-06 | 1.9e-05 | [0.99999189, 1.00000572] | 3.8e-13 |
| default | 1 | 3,403 / 4,096 | 7.9e-06 | 2.2e-05 | [0.99999356, 1.00000787] | 7.2e-13 |
| default | 2 | 3,691 / 4,096 | 1.4e-05 | 3.8e-05 | [0.99999142, 1.00001395] | 9.9e-13 |
| default | 3 | 3,670 / 4,096 | 8.1e-06 | 1.9e-05 | [0.99999285, 1.00000811] | 8.3e-13 |
| default | 4 | 3,558 / 4,096 | 9.9e-06 | 1.9e-05 | [0.99999011, 1.00000811] | 5.6e-13 |
| invariant | 0 | 0 / 4,096 | 0 | 0 | [1.00000000, 1.00000000] | 0 |
| invariant | 1 | 0 / 4,096 | 0 | 0 | [1.00000000, 1.00000000] | 0 |
| invariant | 2 | 0 / 4,096 | 0 | 0 | [1.00000000, 1.00000000] | 0 |
| invariant | 3 | 0 / 4,096 | 0 | 0 | [1.00000000, 1.00000000] | 0 |
| invariant | 4 | 0 / 4,096 | 0 | 0 | [1.00000000, 1.00000000] | 0 |

## bench_micro

| op | shape | default (us) | invariant (us) | invariant / default | invariant, 64-row tiles (us) |
|:---|:---|---:|---:|---:|---:|
| linear qkv [128->384] | 1 rows | 5 | 26 | 5.2x | 57 (11.2x) |
| linear qkv [128->384] | 4 rows | 7 | 26 | 3.9x | 57 (8.4x) |
| linear qkv [128->384] | 16 rows | 16 | 23 | 1.5x | 57 (3.5x) |
| linear qkv [128->384] | 64 rows | 42 | 77 | 1.8x | 53 (1.3x) |
| linear qkv [128->384] | 256 rows | 147 | 310 | 2.1x | 204 (1.4x) |
| linear qkv [128->384] | 1024 rows | 659 | 1,472 | 2.2x | 1,001 (1.5x) |
| linear fc_out [512->128] | 1 rows | 5 | 47 | 8.9x | 89 (16.9x) |
| linear fc_out [512->128] | 4 rows | 7 | 47 | 6.8x | 89 (12.9x) |
| linear fc_out [512->128] | 16 rows | 35 | 43 | 1.2x | 89 (2.5x) |
| linear fc_out [512->128] | 64 rows | 70 | 151 | 2.1x | 79 (1.1x) |
| linear fc_out [512->128] | 256 rows | 212 | 621 | 2.9x | 310 (1.5x) |
| linear fc_out [512->128] | 1024 rows | 981 | 2,562 | 2.6x | 1,364 (1.4x) |
| attention, decode | 1 queries, context <= 192 | 15 | 205 | 14.0x | - |
| attention, decode | 16 queries, context <= 192 | 334 | 3,822 | 11.5x | - |
| attention, decode | 64 queries, context <= 192 | 1,294 | 20,457 | 15.8x | - |
| attention, decode | 256 queries, context <= 192 | 8,248 | 91,230 | 11.1x | - |
| attention, prefill | one 192-token chunk | 219 | 33,502 | 153.3x | - |

## bench_e2e

| workload | unit | default | invariant | default / invariant |
|:---|:---|---:|---:|---:|
| engine, 64 requests x 64 tokens, 8 concurrent | generated tok/s | 1,841 | 818 | 2.2x |
| engine, 64 requests x 64 tokens, 64 concurrent | generated tok/s | 3,658 | 1,470 | 2.5x |
| trainer forward + backward, padded batch 64 x 192 | tokens/s | 9,108 | 275 | 33.1x |

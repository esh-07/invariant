# invariant

Can a plain-PyTorch LLM inference stack give a request bitwise-identical float32 logits no matter what else is in its batch, how its prompt is chunked, how its KV cache is paged, and whether it was preempted, and can the trainer's forward reproduce them exactly? On one CPU thread with MKL, the default stack can't: a request's logits move by up to 1.5e-5 when its batch, its prefill chunking or a preemption changes, or when KV pages hold 8 slots instead of 16 (pages of 32 or 256 slots changed nothing), at 94-100% of positions in most conditions. The trainer's full-sequence forward differs from the sampler's logits by up to 1.8e-5, and its logprobs differ from the sampler's on 67-90% of sampled tokens. Only two kinds of op are responsible. MKL's matrix multiply gives a row one of three results depending on how many rows share the call, and attention changes between prefill and decode, with the chunk boundaries, and with masked padding whenever the real keys don't end on a multiple of 16. LayerNorm, RMSNorm and softmax were already invariant.

Replacing just those two (every GEMM call made with a fixed 16-row shape; attention over 16-key tiles counted from the start of the sequence and added in position order) makes every one of 32 requests' logits bitwise identical across 1 to 256 concurrent requests, prefill chunks of 8 and 32, KV pages of 8, 32 and 256 slots, preemption with recompute, and the trainer's padded full-sequence forward. In a 5-step RL loop every importance ratio was exactly 1 and the sampler-trainer KL exactly 0. No default-ops token actually flipped in this workload (the exact flip probability is 1.4 to 6.5 per million sampled tokens, depending on the condition), so the practical gain is that "on-policy" becomes something a trainer can assert. The cost, without custom kernels, is a 2.2-2.5x slower engine and a 33x slower trainer forward and backward.

![cost per call](figures/cost.png)

## The question

An LLM inference server batches requests together, splits long prompts into chunks, and keeps its KV cache in pages. None of that should change what a given request computes, but in floating point it does: a matrix multiply over 1 row and over 64 rows can add up the same products in a different order, and a different order rounds differently. In my fanout engine that meant float32 runs could only be checked to a tolerance, and exact token equality was only claimed in float64.

For RL this is not cosmetic. The sampler draws rollouts and records their logprobs; the trainer recomputes the same logprobs with a full-sequence forward and forms importance ratios against them. If the two disagree, a nominally on-policy algorithm is slightly off-policy, and the disagreement depends on whatever else happened to be in the batch. Horace He's post "Defeating Nondeterminism in LLM Inference" (Thinking Machines Lab, 2025) argues that on GPUs the main cause of this is kernels that are not batch-invariant, and removes it by making matmul, normalization and attention batch-invariant.

This repo asks the same three questions in plain PyTorch on a CPU:

1. Which ops actually change a row's float32 result when its batch, chunking or paging changes, and by how much? Does it ever change a sampled token?
2. Can a small paged-KV engine be made to give bitwise-identical logits for a request no matter what else is batched with it, how its prompt is chunked, how its KV is paged, and whether it was preempted and recomputed, and can the trainer's forward reproduce those logits bit for bit?
3. What does that cost?

## How it works

Everything is in `invariant/`, plain PyTorch, about 800 lines.

### The model and the engine

The model is a byte-level GPT (4 layers, d=128, 4 heads of 32, RoPE, LayerNorm, GELU, tied embeddings; 821,632 parameters) adapted from fanout. The engine is fanout's paged-KV engine without group fork and prefix caching: continuous batching, chunked prefill under a per-step token budget, KV pages handed out on demand, preemption by recompute when the pool runs out, and one RNG stream per sequence with inverse-CDF sampling in float64, so the sampler itself adds no batch dependence. Every matmul and every attention goes through `invariant/ops.py`, which has a default and an invariant implementation of each.

The default attention is fanout's: all decode rows of a step are gathered into one batch padded to the longest context and handed to SDPA with a mask; a prefill chunk at position 0 uses SDPA with `is_causal`, and a later chunk gathers its context through the page table and uses an offset mask.

### Invariant matmul: fix the call shape

On this machine MKL's result for a row depends on the shape of the call: a row multiplied alone, in a call with 2-5 rows, or in a call with 6 or more rows gets three different results (the thresholds move with the weight shape; see the survey below), presumably because MKL picks a different kernel or blocking for each. Within one call shape, though, a row's result does not depend on which other rows are in the call or where it sits among them. So `tiled_linear` pads the rows to a multiple of 16 and runs each tile of 16 rows through its own `F.linear` call of exactly shape [16, K] x [K, N]. Every row is then computed by an identical call. I did not need an explicit, fixed split of K: with one thread and a fixed call shape the tests find no remaining dependence (any row count, any permutation, any neighbours).

### Invariant attention: fixed key tiles, added in position order

`tile_attention` handles every query row the same way, whether it is a decode or one row of a prefill chunk, and whether the keys come from the paged cache or from the trainer's dense tensors:

1. The query's context, read in position order, is cut into tiles of 16 keys counted from position 0 of the sequence. The tiling belongs to the sequence, not to the KV page size or the chunk, so 1-slot pages, 48-slot pages and a contiguous buffer all produce the same tiles.
2. Scores are an elementwise product and a sum over the 32 head dimensions; keys after the query's position are masked to -inf. The row maximum is exact in any order.
3. Inside a tile, `exp(s - max)` and the value-weighted sum over the 16 keys use fixed-shape reductions; masked keys contribute exactly zero, and they sit at the same slots for a given position whether it is computed as prefill or decode.
4. Tiles are added to the running numerator and denominator one at a time, in position order, in a Python loop. A tile past the query's own last tile is skipped with `torch.where`, not added as zeros, so a batch padded to a longer context cannot change the result.

A prefill chunk's own keys are written to the cache before attention reads it, so a prompt token's attention in a chunked prefill, in a one-shot prefill, after preemption, and in the trainer's forward are the same sequence of floating-point operations.

LayerNorm, softmax and log_softmax are left alone: the survey found them already per-row invariant on this CPU, and `tests/test_ops.py` checks that the invariant engine's assumption still holds.

## Results

### Setup

- Model: the 821,632-parameter byte-level GPT above, trained for 5 minutes (789 steps) on one CPU thread on CPython's stdlib source (`scripts/train.py`; held-out loss 1.21 nats/byte). It only needs to produce realistic, peaked next-byte distributions; nothing here depends on its quality. The checkpoint is committed (`checkpoints/char-gpt.pt`, 3.3 MB), because every default-ops number below depends on these exact weights.
- Workload: 32 target requests, each a random 32-128 byte window of held-out stdlib source, sampling 64 bytes at temperature 1 with its own RNG seed. Fillers for the larger batches are 224 more requests drawn the same way.
- Reference: each target run alone (`max_num_seqs=1`), whole prompt in one prefill chunk, 16-slot KV pages. Every other run of the same targets is compared with it position by position, up to and including the first position where the sampled tokens differ (after that the contexts differ and the logits are not comparable).
- Flips: at temperature 1 a token flips only if the shared uniform falls between the two runs' CDF boundaries, which at these differences is rare, so I also compute the exact probability of that per position (`invariant/compare.py`: the sum over tokens of each token's CDF interval minus its overlap with the other run's) and report it as expected flips per million sampled tokens.
- Machine: one thread (`torch.set_num_threads(1)`), PyTorch 2.15 with MKL 2024.2, an AVX-512 Xeon VM shared with other jobs. Every bitwise result here is deterministic on this machine; timings are not.

### Step 1: what varies, op by op

`scripts/survey.py` holds one probe row fixed and changes one thing around it. The linear layers use the trained weights; inputs are random. For masked padding the probe is the last query of a context of 33, 57, 100, 150 or 192 keys, followed by 0 to 63 masked keys, so its results are counted per context length.

<!-- BEGIN:survey -->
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
<!-- END:survey -->

On this CPU, the ops that vary are the matrix multiply and attention, and nothing else:

- `F.linear` gives a row one of three results depending on how many rows share the call: alone, with a few others, or in a call of 6 or more rows (16 or more for `fc_out`, whose K is 512). Above that threshold the result no longer changes up to 256 rows. So the batch-size dependence here is really "small call vs. large call", not "every batch size is different".
- LayerNorm, both RMSNorm implementations, softmax and log_softmax give identical bits for a row at any row count.
- SDPA does not care how many decode rows share the call. It does change between prefill and decode at 191 of 192 positions, and with the chunk size of a chunked prefill. Masked padding keys change its result too, but in every case I measured only when the real keys don't end on a multiple of 16 (an AVX-512 register holds 16 floats, so presumably the kernel's vector tail): 4 of the 5 context lengths varied, and the one that did not is 192. The first version of this survey probed only a 192-key context and reported padding as harmless; the engine's page-size comparison below is what showed otherwise.
- A paged gather is a copy and never changes anything by itself.

### Same request, different surroundings

`scripts/variation.py` runs the 32 targets under each condition with four op configurations: everything default, only the linear layers invariant, only attention invariant, everything invariant. The "trainer forward" rows teacher-force the reference run's own tokens through `GPT.forward`, one sequence at a time or as one right-padded batch, and compare its logits with the ones the sampler used.

<!-- BEGIN:variation -->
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
<!-- END:variation -->

With default ops, every condition except two changed the logits, at 1,919 to 2,048 of 2,048 compared positions (703 under preemption). The largest absolute logit differences are 0.8e-5 to 1.8e-5. Not one of the 32 sequences produced a different token in any condition, and that is what the flip probabilities predict: 1.4 to 6.5 expected flips per million sampled tokens (2.7 to 6.5 leaving out preemption), so 0.003 to 0.013 expected flips per condition here. At RL scale that is no longer zero. A run that samples a billion tokens at these rates would draw 1,400 to 6,500 tokens that depend on batch composition, and every one of them sends its sequence down a different path from then on.

The two exceptions are 32-slot pages and a single 256-slot page: with default ops they gave logits bitwise identical to the 16-slot reference. Decode attention pads every context to whole pages, and padding to any multiple of 16 left SDPA's result unchanged here: 16-, 32- and 256-slot pages agree bit for bit. 8-slot pages pad to multiples of 8 and changed 1,919 positions. fanout uses 16-slot pages, which hid this.

The batch-size sweep has the same structure as the matmul survey. 2 and 4 concurrent requests give identical statistics (3.93 expected flips per million), and from 8 up to 256 they barely move (5.67 to 5.87): what matters is whether a call is small or large, not the exact batch size.

Fixing one op is not enough, but which one matters depends on the source:

- Invariant linear layers alone make batch composition exact up to 8 concurrent requests. From 16 on, 128 positions (two whole sequences) still differ. Those come from attention, not padding: with 16 or more new prompts the 1,024-token step budget cannot prefill them all at once, so the scheduler splits one or two prompts across steps, which is a chunked prefill. (A one-off rerun with an 8,192-token budget gave zero differences at 16 concurrent; it is not in `results/`.) Changing the chunk size or the page size directly, preemption, and the trainer's forward still differ.
- Invariant attention alone fixes every page size, because at one request at a time the page size only reaches attention. Everything that changes how many rows a matmul call sees (batch composition, chunked prefill, recompute, the trainer's batched forward) still differs.
- Both together: zero differing positions in every condition, from 2 to 256 concurrent requests, chunks of 8 and 32, pages of 8, 32 and 256 slots, 8 preemptions with 969 tokens recomputed, and the trainer's forward one sequence at a time or as a padded batch of 32. The tests (`tests/test_engine.py`) check the same properties on a random-init model, plus chunks of 1, 1-slot pages and float64 closeness.

### Is the RL loop on-policy?

`scripts/onpolicy.py` samples 64 rollouts of 64 bytes with the engine (64 concurrent, prompts prefilled in chunks of 32), scores the same tokens with the trainer's padded full-sequence forward with autograd on, takes one Adam step (lr 1e-3) on a toy reward, and repeats for 5 steps. The gap is trainer logprob minus sampler logprob per token; the KL is the full-distribution KL(sampler || trainer) per position, computed in float64 from the two sets of float32 logits.

<!-- BEGIN:onpolicy -->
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
<!-- END:onpolicy -->

With default ops, 67% to 90% of the sampled tokens have a nonzero gap between the logprob the sampler recorded and the one the trainer computes, the importance ratios spread over about 1 ± 1e-5, and the mean per-token KL is 4e-13 to 1e-12. With invariant ops every gap is exactly zero, every ratio is exactly 1 and the KL is exactly 0 at all five steps, while the toy reward climbed from 0.49 to 0.99, so the weights moved a long way between checks. The rewards were identical in the two runs at every step: no rollout differed by a single token, which is what the flip rates above predict. The default run's problem is not different rollouts but a trainer that scores the rollouts it did get slightly differently from the sampler that drew them.

Gaps this small do nothing to a 5-step toy run. The argument for exactness is that it turns "the ratio should be 1" from an approximation into a checkable invariant: an RL framework can assert it, and then any ratio other than exactly 1 (any nonzero log-ratio) is a bug rather than noise.

### What it costs

<!-- BEGIN:bench_micro -->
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
<!-- END:bench_micro -->

<!-- BEGIN:bench_e2e -->
| workload | unit | default | invariant | default / invariant |
|:---|:---|---:|---:|---:|
| engine, 64 requests x 64 tokens, 8 concurrent | generated tok/s | 1,841 | 818 | 2.2x |
| engine, 64 requests x 64 tokens, 64 concurrent | generated tok/s | 3,658 | 1,470 | 2.5x |
| trainer forward + backward, padded batch 64 x 192 | tokens/s | 9,108 | 275 | 33.1x |
<!-- END:bench_e2e -->

Each microbenchmark is the median of 7 timed repeats; each end-to-end number is the median of 3 runs, alternating default and invariant. The machine was shared with other jobs, and the 3 runs of one configuration spread by as much as 45% of their median (`results/bench.json` keeps them all), so only the large ratios mean much.

- **Tiled linear.** At 1 to 4 rows it costs 4-9x `F.linear`, because it runs a 16-row GEMM for 1 real row. At 16 rows it is within 1.5x. Above that it is 1.8-2.9x slower, because many 16-row calls are slower than one large one. 64-row tiles reverse the trade: 1.1-1.5x at 64 rows and more, 2.5-17x at 16 rows or fewer. Any fixed tile wastes either small batches or large ones; avoiding that needs a GEMM whose per-element reduction order stays fixed for every M, which is a kernel-level change, not something a caller can do.
- **Tile attention.** 11-16x slower than SDPA for decode and 153x for a 192-token prefill. It materializes a [rows, tiles, 16, heads, 32] product where SDPA keeps dot products in registers, adds tiles in a Python loop, and in prefill every row of a chunk computes all of the chunk's tiles, masked or not.
- **End to end.** The engine generates 2.2x fewer tokens per second at 8 concurrent requests and 2.5x fewer at 64. The trainer's forward and backward over 64 x 192 tokens is 33x slower: autograd has to go back through every elementwise op and every step of the tile loop. That asymmetry matters for RL, where exactness is needed on both sides.

### Predictions

`PREDICTIONS.md` was committed before any measurement script ran (commit `bea0316`). P1 was informed by a scratch probe I ran before writing it, which the file says. P3, and P5's claim that invariant ops leave no trainer-sampler gap, were not blind either, which the file does not say: the property tests committed one commit earlier (`e559812`) already checked both on a small random-init model. For those the measurements confirmed a design requirement on the trained model rather than testing a prediction.

- **P1, which ops vary (informed by the probe): held.** `F.linear` varies with the row count in three groups; norms and softmax don't; SDPA varies with prefill vs decode, chunking and padding but not with the number of decode rows; a gather changes nothing. The padding part only holds for contexts that don't end on a multiple of 16, which I had not anticipated.
- **P2, default ops on the workload: mostly held, two misses.** I predicted every condition would change the logits; 32-slot pages and a single contiguous page did not. I predicted max differences between 1e-7 and 1e-5; the largest were up to 1.8e-5. The flip predictions held: no divergent sequence anywhere (I predicted fewer than 1 per condition) and at most 6.5 expected flips per million tokens (predicted below 10).
- **P3, invariant ops are exact everywhere: held**, as the tests had already shown on a random-init model.
- **P4, one fix is not enough: held, but my reason for the linear-only case was wrong.** Linear-only still varies with batch composition from 16 concurrent requests on, but because the token budget splits prompts into chunks, not because decode attention is padded to the longest context; that padding is to whole 16-slot pages and SDPA ignores it. The predicted exception (attention-only is exact across page sizes) held.
- **P5, trainer vs sampler: held.** 67-90% of tokens have a gap with default ops (predicted more than half), the max gap is 0.8e-5 to 1.4e-5 (predicted around 1e-5), mean per-token KL 4e-13 to 1e-12 (predicted 1e-12 or smaller), and exactly zero with invariant ops at every step.
- **P6, cost: half held, half failed.** The engine came in at 2.2-2.5x slower, inside my 1.5-3x, and tiled linear was several times slower at 1 row, as predicted (5.2x for qkv, 8.9x for fc_out). The rest was worse than predicted: tiled linear is 1.8-2.9x slower at 64 rows and more (predicted within 1.5x), and tile attention 11-153x (predicted 3-10x). I predicted the trainer's forward alone would be 2-4x slower, but `bench.py` only times forward and backward together (33x slower), so that item was never measured and I can't score it.

### What surprised me

- **The default engine was already invariant to KV page size, as long as pages hold a multiple of 16 slots.** Decode attention pads each context to whole pages, and SDPA's CPU kernel only changed its answer when the padded length was not a multiple of 16. fanout's 16-slot pages hid this; 8-slot pages expose it. My first survey hid it too, because the one context length it probed was 192.
- **Batch size matters only as "small or large".** The same row has just three possible results across 1 to 256 rows in a call. Against the one-request reference, 2 and 4 concurrent requests give identical statistics (3.93 expected flips per million tokens), and 8 to 256 give 5.67 to 5.87. Growing a batch that is already large changes nothing.
- **The trainer is where invariance costs the most.** In plain PyTorch, a fixed reduction order is cheap to impose on the sampler (2.2-2.5x) and expensive in the trainer's backward pass (33x). The first version of the on-policy script was killed at 13 GB, because tile attention gathered a full copy of the context for every query row and autograd kept them all; reading a sequence's keys as a broadcast view fixed it without changing a bit of the output.

## Limitations

- One machine, one thread, one BLAS. `tiled_linear` is invariant because MKL computes a row the same way within one call shape, which the tests check on this machine but no library promises. A different BLAS, CPU or version could break it, and `make test` is the way to find out. With more than one thread, both MKL and PyTorch's elementwise kernels split work across threads, and I have not tested invariance there.
- This is a CPU study. On a GPU the sources of variation are different (for example split-K matmul strategies chosen by batch size, and attention kernels that split the KV dimension differently for prefill and decode), and those are what Horace He's post deals with. The survey table says which ops vary on this CPU and nothing about any GPU.
- The model is tiny (4 layers, d=128, 257-token vocabulary) and sequences are at most 192 bytes, so attention never spans more than 12 key tiles. I would expect larger logit differences, and so more flips, in deeper and wider models, but I have not measured that.
- The cost numbers measure my plain-PyTorch invariant attention, which materializes a [rows, tiles, 16, heads, 32] product and adds tiles in a Python loop. A fused kernel with the same reduction order would cost far less, so the end-to-end slowdown says more about doing this without custom kernels than about batch invariance itself.
- The preemption comparison cannot isolate preemption: a small KV pool also changes how many sequences run together. The invariant engine is exact either way; for default ops the number mixes both effects.
- The RL loop is a toy (5 steps, a reward that only exists to move the weights). It shows the importance ratios are exactly 1 after real optimizer updates, not anything about learning.
- Flip counts come from 32 sequences per condition. The exact flip probability is the better number; it is still a per-position probability given an identical prefix, not a simulation of a full run.

## Reproduce

```
pip install torch numpy matplotlib 'pytest>=7'
make test           # 42 tests, about 3 s
make experiments    # about 12 min on one thread, with the committed checkpoint
make figures        # figure and README tables from results/*.json
```

All results were measured with the committed `checkpoints/char-gpt.pt` (sha256 `4bc40f3b4365fd4c9b5981e431d697435e00d46e44a5cc44cd6e2a8b43ccdc37`). `make checkpoint` retrains it only if the file is missing. Training stops on a wall-clock budget and its learning-rate schedule follows elapsed time, so a retrain takes a different number of steps (789 here) and gives different weights depending on the machine and its load. The invariant-ops zeros would hold for those weights too, but every default-ops count, difference and flip rate would change.

Measured wall-clock on the shared 4-core VM, one thread each: training 5 min, `survey.py` 2 s, `variation.py` 5.0 min, `onpolicy.py` 3.6 min, `bench.py` 3.0 min. Each script has `--quick` for a smoke test (`make quick`, under a minute), which writes `results/*_quick.json` and leaves the committed results alone. Without a checkpoint every script falls back to a seeded random init; the invariance results hold for any weights, but the flip rates would change. Given the committed checkpoint, every bitwise result and every count is deterministic on a given machine; only the timings (`bench.json`, and the wall-clock seconds recorded in the other files) vary between runs.

## Layout

```
invariant/
  ops.py        default and invariant linear and attention
  model.py      byte-level GPT; GPT.forward is the trainer's full-sequence path
  engine.py     paged-KV engine: continuous batching, chunked prefill, preemption
  sampler.py    per-sequence RNG, inverse-CDF sampling in float64
  compare.py    logit comparison, exact flip probability, RNG replay
  corpus.py     stdlib source as training data and prompts
scripts/
  train.py      5-minute training run for the checkpoint
  survey.py     step 1, op by op
  variation.py  steps 1 and 2, end to end through the engine
  onpolicy.py   sampler vs trainer logprobs in a small RL loop
  bench.py      per-op and end-to-end cost
  plots.py, report.py   figure and README tables from results/*.json
tests/          property tests: bitwise invariance, float64 closeness, determinism
checkpoints/char-gpt.pt   the trained weights every result was measured with
```

## License

MIT, see `LICENSE`.

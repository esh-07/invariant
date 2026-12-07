# Predictions

Written before running any of the measurement scripts. The git history shows this
file was committed before `results/` existed.

Disclosure: before writing these I ran a short scratch probe (not committed) of
`F.linear`, LayerNorm, RMSNorm, softmax, log_softmax and SDPA on random inputs,
to decide what the invariant ops had to replace. So P1 is informed by that probe
and is not a blind prediction. P2 to P6 are about things the probe did not touch:
the trained model, the engine, token flips, the trainer/sampler gap and the cost.

Setup the predictions refer to: a byte-level GPT (d=128, 4 layers, 4 heads),
float32, one CPU thread, MKL on an AVX-512 Xeon. "Alone" means each request runs
by itself (`max_num_seqs=1`), whole prompt in one prefill chunk, 16-slot KV pages.

**P1 (informed by the probe). Which ops vary.**
- `F.linear` changes its output for a given row when the number of rows in the
  call changes. The probe showed at least three distinct results per row
  (1 row, 2-5 rows, 6 or more rows; the thresholds depend on the shape).
- LayerNorm, RMSNorm, softmax and log_softmax do not vary with the number of rows.
- SDPA does not vary with the number of decode rows in a batch, but does vary with
  key padding (masked extra keys), prefill vs decode at the same position, and
  where chunked prefill splits a prompt.
- A paged gather is a copy and changes nothing by itself; it matters only through
  the padding it hands to attention.

**P2. Default ops on a realistic workload.** Compared with running alone, every
variation source (co-batching at 2 to 256 concurrent sequences, chunk size,
page size, preemption with recompute, and the trainer's full-sequence forward)
gives nonzero logit differences, with max abs differences between 1e-7 and 1e-5.
Sampled tokens almost never flip: at temperature 1 and differences this small I
expect fewer than 1 divergent sequence out of 32 per condition, and an expected
flip rate (computed exactly from the two CDFs) below 10 per million sampled tokens.

**P3. Invariant ops.** Every condition in P2 gives bitwise-identical logits
(max abs difference exactly 0, zero flips), including the trainer's forward.

**P4. Fixing one op is not enough.** With only the linear layers made invariant,
co-batching still changes logits (decode attention is padded to the longest
context in the batch). With only attention made invariant, co-batching and chunk
size still change logits (the linear layers see a different number of rows). One
exception: at one sequence at a time, changing only the KV page size touches
attention alone, so "invariant attention only" is already exact there.

**P5. Trainer vs sampler.** With default ops, more than half of the generated
tokens have a nonzero logprob gap between the sampler (engine) and the trainer
(padded full-sequence forward), with max |gap| around 1e-5 and per-token KL
around 1e-12 or smaller. With invariant ops the gap is exactly 0 on every token,
so every importance ratio is exactly 1, and this still holds after a few
optimizer steps of a small RL loop.

**P6. Cost.**
- Tiled linear: within 1.5x of `F.linear` at 64 rows or more; several times
  slower at 1 row, since it pads to 16.
- Tile attention: 3x to 10x slower than SDPA.
- End to end: the invariant engine generates 1.5x to 3x fewer tokens per second
  than the default engine, and the invariant trainer forward is 2x to 4x slower.

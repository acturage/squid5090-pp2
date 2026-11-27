# `kld` — the quality metric PP2 has, and what its numbers mean

`src/kld.zig` + `squid5090 kld` (commit `feat(kld): port a minimal, honest KLD
command`). Read this before quoting a KLD number anywhere.

## What it does

```
squid5090 kld <model_dir> --tokens-file ids.csv --pp2 [--pp2-layout reverse|12:12] \
  [--kld-steps 32] [--kld-topk 32] --kld-out ref.kld
squid5090 kld <model_dir> --tokens-file ids.csv --pp2 [--pp2-layout reverse|12:12] \
  [--kld-steps 32] [--kld-topk 32] --kld-ref ref.kld
```

The token CSV is **teacher-forced**: the first `prompt_len - steps` tokens are
prefilled, then each of the next `steps` tokens is fed one at a time and the
full logits row is copied back after each position. Both runs therefore score
exactly the same token sequence and nothing is sampled, so a layout difference
cannot be confused with a sampling path difference.

Per position it stores the top-K log-probabilities, the argmax and
`tail_logp = log(1 - Σ top-K p)`. The KLD is exact over the union of the two
top-K sets; the rest of the 200,058-token vocabulary is one aggregate bin. That
bin's mass is printed as `max mass outside both top-k sets` — **it is the error
bar of the number next to it**.

## Why the reference is layout vs layout, not BF16

Upstream had `logits` + `kld` with a checked-in corpus. This fork does not:

* no `logits` command, no `--prompt-file`, no `tools/kld_corpus.txt`;
* exact (bf16) weights for Inkling-2-Mini do not fit in one 16 GiB card, and the
  frozen single-GPU binary wants 23+ GiB for a 1M context;
* the LM-head kernel only materialises logits when `inv_temp > 0`
  (`write_logits`, `cuda/kernels_gemv.cu`), so `--temp 0` cannot produce them at
  all. `kld` uploads its own effectively-greedy sampler config (temp 1e-4) for
  that reason alone; nothing it samples is used.

So `--kld-out` records in one PP2 layout and `--kld-ref` scores the other. The
summary line always ends with `basis=PP2 layout vs PP2 layout`, and a reference
recorded in the *same* layout prints a WARNING because then the number is noise.

## Measured on iron, 2026-11-27 (both cards otherwise idle)

44-token CSV (a Python LRU-cache prompt), `--kld-steps 24`, ctx 8192, nvfp4/q4,
CUDA0 = the card the service unit pins first:

| ref layout | current layout | topk | mean | median | p95 | max | top-1 agree | max tail mass |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `12:12` | `6:12:6-reverse` | 32 | 0.082782 | 0.032079 | 0.251150 | 0.436438 | 21/24 (87.5 %) | 3.36e-01 |
| `12:12` | `6:12:6-reverse` | 64 | 0.058763 | 0.022808 | 0.180341 | 0.222990 | 21/24 (87.5 %) | 2.25e-01 |
| `6:12:6-reverse` | `6:12:6-reverse` | 32 | 0.024158 | 0.014088 | 0.069042 | 0.098866 | 23/24 (95.8 %) | 3.14e-01 |

Read it as: **the layouts differ by ~3.4× the engine's own run-to-run noise**
(0.083 vs 0.024 nats/token at topk 32), and 3 of 24 positions disagree on the
argmax. That is a real, measurable layout effect — and it is not a BF16 loss
figure, because no BF16 reference exists in this fork.

Two caveats that come straight out of the table:

* The tail is large (22–34 % of the mass is outside the top-K) because these
  positions are genuinely flat. Raising K from 32 to 64 changes the mean by 30 %
  (0.083 → 0.059), so the number is only comparable at a fixed `--kld-topk`.
* Run-to-run logit noise is real: two identical processes in the same layout
  differ at ~1e-3 relative, and one near-tie flipped the argmax. That is the
  0.024 nats floor above; a KLD claim smaller than it is meaningless.

Not established: whether the noise comes from ragged prefill chunk shapes (the
last chunk is `prompt_len mod 8` wide) or from the atomicAdd MoE binning
(`cuda/kernels_prefill.cu:492`). The experiment that would separate them —
a CSV whose prefill length is a multiple of 8 — was cut short by a foreign
process taking both cards mid-run (OOM in `cublasCreate`), so it is open.

## Limits, stated plainly

* 24–256 positions of one prompt; not a corpus metric. There is no
  `tools/kld_corpus.txt` in this fork, so this does not replace upstream's
  7,784-token corpus evaluation.
* `--kld-steps <= 256`, `--kld-topk <= 64`, `--ctx` must exceed the token count.
* Teacher forcing means the metric does not exercise the sampler at all.

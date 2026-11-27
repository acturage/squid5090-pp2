# A8 — Measurement & correctness harness for PP2 (2× RTX 5060 Ti)

Audit date: 2026-11-27. Repo `/home/abg/Projects/pp2-opt`.
All `src/` citations are against **`ad59ef8`** (`git show ad59ef8:src/main.zig`), because the working tree has since
moved to `2265411` (P0 branch `p0-gpu-profile`), which inserts a `gpuid` command into `main.zig` and shifts later
line numbers. Docs are cited from the working tree (unchanged since `ad59ef8` except `BASELINE.md`, which is new).

Deliverables: `report.md`, `gaps.json`, `bench.sh` (driver + remote runner, `--dry-run`-able, `bash -n` clean).

---

## 0. TL;DR — three things that change the plan

1. **The only correctness gate in the tree is stale and cannot pass.** `tools/pp2_parity.sh:28` greps for
   `[pp2] devices=0,1 split=12:12`, but `ad59ef8` changed that line to
   `[pp2] devices=0,1 layout={s} ctx=… kv=… mtp=off graphs=…` (`src/pp2_engine.zig:123`). The marker check is
   executed before the token comparison (`tools/pp2_parity.sh:28-31`), so the script aborts with
   “FAIL: PP2 marker missing” on `main` even when greedy parity is bit-exact. `PP2-1M.md:52-54` still tells the
   reader to run it as *the* release gate.
2. **PP2 has no quality metric at all.** Upstream has `logits` + `kld` commands and a checked-in 7,784-token
   corpus (upstream `README.md:154-156`, `LEARNINGS.md:31`); the PP2 fork dropped both — `src/main.zig:512-522`
   lists only `serve|generate|bench|longctx|tokenize`, there is no `--prompt-file`/`--ref` parser, and `tools/`
   has no `kld_corpus.txt`. Worse, `--pp2` rejects `--mode exact|fp8` outright (`src/main.zig:254-257`), so the
   exact/bf16 KLD *reference* is not even runnable on the two-GPU path. Quality on PP2 is therefore
   needle-retrieval + greedy parity only, unless `kld` is ported.
3. **The 1M story is half-instrumented and the documented VRAM figure is the wrong layout.** `longctx` refuses
   `--pp2` (`src/main.zig:246-249`), `--tokens-file` reads into a fixed 8 MiB buffer and silently drops the tail
   (`src/main.zig:229-235`), a prompt `>= ctx` silently returns empty stats with exit 0
   (`src/pp2_engine.zig:444`), MTP is force-disabled (`src/main.zig:258-261`), and the reverse layout's measured
   1M peak is **14,404 MiB** (`ad59ef8` commit body) — not the **12.2/12.7 GiB** in `PP2-1M.md:17`, which was
   measured on 12/12 (`0897da5` commit body). Headroom at 1M on the reverse layout is ~1.9 GiB, not ~3.6 GiB;
   any experiment that budgets KV/workspace from `PP2-1M.md` will OOM.

Everything else below is the detail behind `bench.sh`.

---

## 1. What exists today — every benchmark, parity and quality tool

### 1.1 `bench` — multi-run median decode (`src/main.zig:379-440`)

```sh
./zig-out/bin/squid5090 bench /home/user/models/inkling-2-mini \
  --prompt "Write a Python LRU cache with tests." \
  --mode nvfp4 --kv q4 --ctx 32768 --mtp 0 --temp 0 --top-p 0.95 --top-k 0 \
  --max-tokens 512 --runs 3 --embed-host --pp2 --pp2-layout reverse
```

* Warmup of `min(32, max_tokens)` tokens before the loop, which also captures the CUDA graph
  (`src/main.zig:381-386`).
* `--runs` is clamped to `1..64` (`bench_runs_max`, `src/main.zig:14`, clamp at `:380`), insertion-sorted
  (`:421-427`), median = middle element for odd `n`, mean of the two middle for even `n` (`:428-431`).
* Per run it prints `run i/N: gen=… decode=…ms speed=… tok/s (acc=…% dl=…)` (`:414-417`); the `MEDIAN:` line
  prints median/min/max, **only the last run's prefill**, acc, dl, mode, mtp and the *requested* graph flag
  (`:433-436`).
* tok/s excludes the first generated token: `dec_toks = generated_tokens - 1` (`:402`).
* Every run re-prefills: PP2's prefix cache is off unless `SQUID_PP2_PREFIX_CACHE` is set
  (`src/pp2_engine.zig:51`, `:337`).
* The MTF/`lookup` counters are only meaningful on the single-GPU path; under `--pp2` they are `0/0`.

### 1.2 `generate` — one shot, the timing line the harness parses (`src/main.zig:360-377`)

```sh
./zig-out/bin/squid5090 generate /home/user/models/inkling-2-mini \
  --prompt "Write a Python LRU cache with tests." --raw \
  --mode nvfp4 --kv q4 --ctx 32768 --mtp 0 --temp 0 --max-tokens 512 \
  --embed-host --pp2 --pp2-layout reverse [--no-graph]
```

Prints exactly one machine-readable line (`src/main.zig:370-373`):

```
[gen] prompt=43 gen=512 prefill=164.28ms decode=4501.23ms speed=113.36 tok/s | mtp=0 acc=0.0% dl=1.00 lookup=0/0
```

plus `TOKENS: <csv>` (`:374`) and, when a tokenizer was loaded, a decoded dump (`:375`, `:503-510`).
`prefill_ms` spans reset + all prefill chunks and ends after the first token has been sampled and copied back
(`src/pp2_engine.zig:548`), so it *is* TTFT for a cold request; `decode_ms` covers tokens 2..N
(`src/pp2_engine.zig:585`). **There is no `ttft_ms` field anywhere** (`grep -i ttft src/` → nothing; the HTTP
`timings` object exposes `prefill_ms/decode_ms/tokens_per_second` only, `src/server.zig:785`).

`generate` is preferred over `bench` for the harness because it (a) reports prefill for *every* run and (b) does
not double-prefill (see 1.1 warmup). Cost: weights reload each invocation (~5.8 s at 1M allocation,
`/home/user/inkling-audit-20261126/bench-base-512.txt:4`).

### 1.3 `longctx` — synthetic position ladder, single-GPU only (`src/main.zig:337-355`)

```sh
./zig-out/bin/squid5090 longctx /home/user/models/inkling-2-mini --mode nvfp4 --kv q4 --ctx 1048576
```

Iterates `{1024, 16384, 32768, 65536, 131072, 262144, 393216, 524288, 786432, 1048000}` (`:338`), skips any
`pos+256 >= ctx` (`:346`), and calls `engine.bench_step_at_pos(pos, 0, 24)` / `(pos, 3, 24)` (`:347-348`),
printing `B=1 ms/tok`, `B=1 tok/s`, `B=4 ms/step` and the `2500/ms4` “@dl=2.5” projection (`:349-352`).
It does **not** fill KV with real tokens — the KV ring is positioned, not written — which is why `PLAN.md:78-80`
labels those rows “scaling”. It is rejected under `--pp2` (`src/main.zig:246-249`), so PP2 has **no** 1M
scaling tool at all.

### 1.4 `tokenize` — no GPU, usable as the prompt builder (`src/main.zig:157-183`)

```sh
./zig-out/bin/squid5090 tokenize /home/user/models/inkling-2-mini --prompt "<TEXT>" [--raw]
```

Prints `[tokenize] count=N encode_us=…` and `IDS: <csv>`. It returns before any CUDA init (`:182`), so it is safe
while the box is busy and is what `bench.sh prepare` uses to turn a 4.3 MB haystack into a token CSV in ~12
chunks.

### 1.5 Parity: `tools/pp2_parity.sh` (`tools/pp2_parity.sh:1-42`)

```sh
tools/pp2_parity.sh [MODEL_DIR] [BASELINE_BIN] [PP2_BIN]
# defaults: /home/user/models/inkling-2-mini
#           /home/user/Projects/squid5090/bin/squid5090-3ee093c   (frozen single-GPU binary)
#           /home/user/Projects/squid5090-pp2/zig-out/bin/squid5090
```

It runs the *same* greedy config on both binaries —
`--mode nvfp4 --kv q4 --ctx 32768 --mtp 0 --temp 0 --max-tokens 64 --embed-host` (`:11`), PP2 adds
`--pp2 --no-graph` (`:21`) — greps `^TOKENS:` from each (`:17`, `:22`), and `cmp`s them (`:33`).
Broken as described in §0.1: the marker it greps (`:28`) no longer exists (`src/pp2_engine.zig:123`). It also
compares a 16 GiB single-GPU binary that cannot allocate 1M context (23.2 GiB at 1M on one card, `README.md:26`) — so this
script can only ever gate ≤64k.

### 1.6 Quality: KLD (upstream), abliteration/refusal (present, offline)

| Tool | Exists in PP2? | Command |
|---|---|---|
| `logits` (reference logits dump) | **no** — `src/main.zig:512-522` has no such command, no `--prompt-file`, no `--out` | upstream only: `./squid5090 logits MODEL --prompt-file tools/kld_corpus.txt --raw --ctx 8192 --mode exact --kv bf16 --out /tmp/ref.bin` (upstream `README.md:154`) |
| `kld` (streaming FP64 KL vs reference) | **no** | upstream only: `./squid5090 kld MODEL --prompt-file tools/kld_corpus.txt --raw --ctx 8192 --ref /tmp/ref.bin --mode nvfp4 --kv q4` (upstream `README.md:155-156`) |
| `tools/kld_corpus.txt` (7,784 tok, 7.6× the 1,024 window) | **no** — absent from `tools/` | `git -C ~/Projects/forks/squid5090 show origin/main:tools/kld_corpus.txt`; described in upstream `LEARNINGS.md:31` |
| `tools/ablate.py` (has `kld_vs_baseline`, `kl` sub-command) | yes (`tools/ablate.py:424`, `:966-969`) | `uv run --project tools tools/ablate.py verify --ablation W/ablation.safetensors --baseline W/baseline.pt --out W/verify.json` (`tools/ablate.py:11-14`) — needs torch + HF transformers (`tools/pyproject.toml:6-16`), not runnable on iron's 2×16 GiB anyway; and `--pp2` rejects `--ablation` (`src/main.zig:250-253`) |
| `tools/refusal_eval.py` (30 mild prompts over HTTP) | yes | `uv run tools/refusal_eval.py --base-url http://127.0.0.1:8000/v1 --label original --out results/refusals.json` (`tools/refusal_eval.py:12-16`); needs a live server on a spare port, i.e. it occupies both GPUs |
| `tools/inkling_ref.py` (HF reference model, research hooks) | yes | needs torch/transformers; it is the parity oracle of last resort, not a gate |

### 1.7 Needle / recall tests — **no code exists**

There is no needle harness, no prompt corpus, no expected-answer file anywhere in the tree
(`grep -ri needle` → only `src/server.zig:63-68`, which is the stop-string matcher). The only evidence of needle
runs is prose: `PLAN.md:74-77` (`prompt=15177 / 30467 / 60937` at 16K/32K/64K) and `LEARNINGS.md:34`
(“Cold 64K Needle-in-a-Haystack PASS” on the 5090). Those prompt sizes are not reproducible from the repo.
For PP2 there is **no** needle result at any context length — `PP2-1M.md:20-26` lists parity and the unit tests
only, and `PP2-1M.md:33-34` explicitly says filled 1M context speed is unmeasured.

### 1.8 New in P0 (post-`ad59ef8`, already merged on `p0-gpu-profile`)

* `gpuid <model|->` — `cudaGetDeviceCount` + `cudaDeviceProp` per device, no weights, no VRAM
  (commit `fe6481d`; documented at `BASELINE.md:36-38`). Use it as the zero-VRAM hardware probe.
* `BASELINE.md` — the first committed set of measured PP2 numbers (§5).

---

## 2. What the harness is up against (facts, not opinions)

| # | Fact | Evidence |
|---|---|---|
| F1 | PP2 accepts **only** `--mode nvfp4`; `fp8`/`exact` exit 1 | `src/main.zig:254-257` |
| F2 | MTP is forced to 0 under `--pp2`, with a notice on stdout | `src/main.zig:258-261`; `src/pp2_engine.zig:123` prints `mtp=off` |
| F3 | Graph capture is forced off unless layout is `middle12_reverse` | `src/main.zig:265`; capture predicate `src/pp2_engine.zig:653-656` |
| F4 | `--embed-host` is forced on under `--pp2` | `src/main.zig:266` |
| F5 | `longctx` and `--ablation` are rejected under `--pp2` | `src/main.zig:246-253` |
| F6 | prefill is chunked at `mtp_block_size_max == 8` tokens/visit-pass | `src/constants.zig:41`; chunk loop `src/pp2_engine.zig:512-520`; assert `:616` |
| F7 | `--tokens-file` buffer is 8 MiB and truncation is silent | `src/main.zig:229-235` (`read_file_into` stops at `buf.len`) |
| F8 | `prompt_len >= ctx` returns zeroed stats with exit 0 | `src/pp2_engine.zig:444` |
| F9 | CLI token buffer caps the prompt at 1,048,576 ids | `src/main.zig:15`, `:210` |
| F10 | PP2 logs no VRAM accounting (no weight/runtime GiB line of its own) | only line printed is `src/pp2_engine.zig:123`; per-device `[engine] Initialized … runtime VRAM=…` comes from `src/engine.zig:510-514` |
| F11 | `nvidia-smi` is the only source of peak VRAM; the service unit pins `CUDA_VISIBLE_DEVICES=GPU-0a7f…,GPU-9e05…`, i.e. **CUDA0 = physical index 1** | `systemd/inkling-squid-pp2.service:9`; verified on gpu-host: index 0 = `GPU-9e05417a…`, index 1 = `GPU-0a7f3caa…` |
| F12 | 1M peak on the **reverse** layout is 14,404 MiB on the middle-layer card | `ad59ef8` commit body (“heavy GPU-0a at 14,404 MiB, light GPU-9e plus desktop at 10,453 MiB of 16,311 MiB each”) |
| F13 | 1M peak on **12/12** is 12.2/12.7 GiB — the number `PP2-1M.md:17` publishes | `0897da5` commit body |
| F14 | Clocks are not locked, persistence mode is off; idle SM clock is 240 MHz vs 3,150 MHz max | verified on gpu-host: `nvidia-smi -q` → `Persistence Mode: Disabled`, `clocks.current.sm 240 MHz`, `clocks.max.sm 3150 MHz`, power limit 180 W |
| F15 | `ncu` exists but is admin-only: `RmProfilingAdminOnly: 1`; a user run returns `ERR_NVGPUCTRPERM` | `/proc/driver/nvidia/params`; `ncu --query-metrics …` on iron; earlier CSVs are root-owned (`/home/user/inkling-audit-20261126/ncu-*.csv`) |
| F16 | `nsys` is not installed anywhere on iron | `which nsys` fails; `find / -name 'nsys*'` empty; `/opt` holds only `cuda` and `superwhisper` |
| F17 | `wip-iron-live`'s batched prefill **panics** on the first cross-device transfer | `BASELINE.md:73-76` (`peer_copy failed rc=1 … panic at src/pp2_engine.zig:888`) |

Consequences for the harness, encoded in `bench.sh`:

* every row must be validated against the binary's own `[pp2] …` line, because F1-F4 silently override intent
  (rows carry `extra.status=warn` and a note when actual ≠ requested);
* "mtp on" is a *probe* row that records `mtp=1 → actual 0`, never a fabricated number;
* class C (1M prefill) must be opt-in and is expected to run for hours: 131,072 chunks × (≥ one 8-token
  forward) at ~9-12 ms each (decode is 8.85 ms/token, `ad59ef8` body) ⇒ **HYPOTHESIS: 1.3–3 h**, dominated by
  attention growth with position. No measurement exists, so `--prefill-ladder 32768,131072,262144` exists to get
  three honest points and extrapolate before burning a night on the full 1M.

---

## 3. The harness: `bench.sh`

Lives at `.audit/a8-bench/bench.sh` (single file; it writes the remote runner from an embedded heredoc). It has
been exercised end-to-end: `bash -n`, `matrix`, `guard` (against live iron), `prepare --dry-run`,
`run --dry-run`, and `run` against a stub binary on the bench box with fixture reference files
(rows, parity PASS/FAIL, VRAM sampling and `summarize` all verified).

### 3.1 Classes and matrix

| Class | ctx | prompt | gen tokens | kv | graph | mtp | purpose |
|---|---|---|---|---|---|---|---|
| **A** | 4096 | short code prompt (fixed string) | 512 | `--kv-a` (default q4) | **on and off** | 0 ×N, plus 1 probe | short-context decode; the `--runs` median comparable to `PLAN.md:4` |
| **B** | 1048576 | real needle-in-a-haystack (≈1.046 M tok) | 32 | q4 | on | 0 ×2, plus 1 probe | 1M decode with a populated KV |
| **C** | 1048576 | same haystack | 1 (prefill only) | q4 | on | 0 | 1M prefill; `--allow-slow-prefill` required; optional ladder |

A runs both layouts when `--layouts reverse,12:12` is given (12/12 reports `graphs=off` from the binary, F3, and
the row is not graph-comparable — this is exactly the caveat `BASELINE.md:56-61` demands).

Per config the driver runs **N separate processes** (default 3; B defaults to 2), which is what gives one full
JSONL row per run *including* prefill and peak VRAM. Warmup is implicit: the first decode step captures the graph
(`src/pp2_engine.zig:653-660`), so run 1 of a fresh process pays capture; with N≥3 the median is unaffected and
`extra.status` keeps run 1 visible.

### 3.2 Row schema (one line per run, `runs.jsonl`)

```json
{"ts":"2026-11-27T05:00:00Z","git_commit":"deadbeef","branch":"p0-gpu-profile","class":"A","ctx":4096,
 "mode":"nvfp4","kv":"q4","mtp":0,"temp":0,"tokens":512,"ttft_ms":164.28,"prefill_ms":164.28,
 "decode_ms":4501.23,"tok_s":113.36,"acc_pct":0.0,"peak_vram_gpu0_mib":14404,"peak_vram_gpu1_mib":10453,
 "parity_ok":true,"cmd":"…","extra":{"status":"ok","layout":"6:12:6-reverse","graphs":"on",
 "mtp_actual":"0","spec_dl":1.0,"needle_hit":null,"tokens_sha1":"…","cuda0_uuid":"GPU-0a7f…",
 "cuda1_uuid":"GPU-9e05…","note":""}}
```

Field semantics that are easy to get wrong:

* `ttft_ms` = the binary's `prefill_ms` (F-note §1.2). They are duplicated deliberately so a later in-engine
  TTFT (which would exclude the first decode step) can be distinguished.
* `tok_s` = `(gen-1)*1000/decode_ms`, exactly the binary's `speed=` (`src/main.zig:402-403`) — *not*
  `gen/ttft+decode`.
* `acc_pct` = the binary's speculative acceptance %, the repo-wide meaning of `acc` (`PLAN.md:33`, `:45`); it is
  0 under PP2 by construction (F2). Needle quality is separate: `extra.needle_hit` ∈ {0,1,null}.
* `parity_ok` is `null` when no reference file matches that (class, layout) — never silently `true`.
* `extra.status` ∈ `ok|warn|rc<code>|dry`; `warn` means the binary contradicted the requested config.

### 3.3 Peak VRAM (200 ms, mapped by UUID)

```
( while :; do nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits >>"$RAW"; sleep 0.2; done ) &
```

One synchronous sample is taken *before* the loop starts, so a run shorter than 200 ms still has a data point.
At stop, the max per UUID is reduced with awk and then mapped to logical `gpu0`/`gpu1` through the resolved
`CUDA_VISIBLE_DEVICES` order — necessary because the production unit lists `GPU-0a7f…` first
(`systemd/inkling-squid-pp2.service:9`), i.e. **cuda0 is physical index 1** on iron. Rows therefore carry
`extra.cuda0_uuid`/`cuda1_uuid`; without that, "peak on GPU0" is ambiguous between the two identical cards.

### 3.4 Parity against a stored reference from `main`

* `bench.sh ref` exports the pinned commit (`--ref-commit`, default `ad59ef8`) with `git archive` into
  `/home/user/scratch/ref-ad59ef8/src`, builds it there, and records greedy streams
  (`--temp 0 --kv q4 --ctx 4096 --max-tokens 128 --pp2 --no-graph`) into `.audit/a8-bench/refs/`.
* Each run compares the **first 128 ids** of its stream with the reference for its (class, layout); a 512-token
  A run therefore gates prefix parity and, via `extra.tokens_sha1`, determinism across repeats.
* Why not the single-GPU binary: `tools/pp2_parity.sh:7` points at `/home/user/Projects/squid5090/bin/squid5090-3ee093c`,
  which needs 23.2 GiB for 1M on one card (`README.md:26`) and cannot run on a 16 GiB card. `ref` therefore pins **PP2 `main`**
  as the oracle, which is also what the programme's "no regression" claim actually means.
* `--parity-1m` additionally records a 1M reference (8 greedy tokens, `--no-graph`). It costs a full 1M prefill
  on the reference build; it is off by default and should be run once, overnight, and then frozen.

### 3.5 Guards (refusal is the default)

Both the driver (`bench.sh guard|preflight|run`) and the remote runner execute the same check before touching a
GPU:

1. `systemctl --user is-active inkling-squid-pp2.service` **and** `systemctl is-active …` — any `active` ⇒ abort
   (the unit is a user unit with `WantedBy=default.target`, `systemd/inkling-squid-pp2.service:20`). The harness
   never stops or restarts it: `PP2-1M.md:96-103` is the operator's procedure, not the harness's.
2. `nvidia-smi --query-compute-apps` — any process with `used_memory ≥ 1024 MiB` ⇒ abort (and it lists the
   offender).
3. `nvidia-smi --query-gpu=memory.used` — any GPU ≥ 1024 MiB with no compute process ⇒ abort, unless
   `ALLOW_BASELINE_VRAM=1` (a desktop session is tolerated only if that number is recorded in the row).
4. The remote runner re-checks (same code) immediately before the first run, because iron is shared
   (`BASELINE.md:77-78` notes another session benchmarking the live tree).

Verified live: on iron the guard passes today (`service inactive`, GPUs at 347 MiB / 2 MiB, no compute apps);
on the bench box (chromium holding 1.4 GiB) the same code exits 1 with
`GUARD FAIL: GPU … has 1466 MiB used with no compute process`.

### 3.6 Where it runs, and the exact command shapes

Nothing is written on iron outside `/home/user/scratch/<branch>/` (`OPT-PLAN.md:70-73`). `<branch>` is the
sanitised `git rev-parse --abbrev-ref HEAD`, so a `p0-*` branch and `main` never share a build directory.

```sh
# 1. push source (no .git, no .audit, no build outputs)
rsync -a --delete --exclude=.git --exclude=.audit --exclude=zig-out \
      --exclude=.zig-cache --exclude=.zig-global-cache \
      "$REPO_ROOT/" gpu-host:/home/user/scratch/<branch>/src/

# 2. push the remote runner (generated from the heredoc inside bench.sh)
rsync -a .work/bench_remote.sh gpu-host:/home/user/scratch/<branch>/bench_remote.sh

# 3. build on iron, in scratch only, with iron's own toolchain and a scratch-local cache
ssh iron 'cd /home/user/scratch/<branch>/src && \
  /home/user/opt/zig-x86_64-linux-0.17.1/zig build -Doptimize=ReleaseFast -Dcuda-path=/opt/cuda \
    --cache-dir /home/user/scratch/<branch>/.zig-cache \
    --global-cache-dir /home/user/scratch/<branch>/.zig-global-cache'

# 4. ship config + prompt payload + reference tokens (scp shape for single files)
scp .work/bench.env            gpu-host:/home/user/scratch/<branch>/results/<ts>/bench.env
scp results/<ts>/prompts/ids.csv gpu-host:/home/user/scratch/<branch>/results/<ts>/prompts/ids.csv
rsync -a .audit/a8-bench/refs/ gpu-host:/home/user/scratch/<branch>/results/<ts>/refs/

# 5. run (single ssh, everything else happens on iron; hours-long runs survive nothing — keep the driver in tmux)
ssh iron 'BENCH_ENV=/home/user/scratch/<branch>/results/<ts>/bench.env \
          bash /home/user/scratch/<branch>/bench_remote.sh'

# 6. pull results and summarise
rsync -a gpu-host:/home/user/scratch/<branch>/results/<ts>/ .audit/a8-bench/results/<ts>/
.audit/a8-bench/bench.sh summarize --dir .audit/a8-bench/results/<ts>
```

`bench.sh all` performs 1-6 in order; `--dry-run` prints every one of these lines and executes only the local
prompt generator and the JSON emitter (no ssh, no build, no GPU). Build artefacts are verified with
`cuobjdump -res-usage` right after the build (the AUDIT-5060 method, §4.3), so a register/spill regression shows
up before any measurement.

Because the driver holds the ssh session, long runs must be started inside `tmux`/`screen` on the driver box, or
with `nohup`; `bench.sh` cannot detach, and `timeout` per run is 1800 s (A), 7200 s (B), 21600 s (C). On timeout
the row is written with `status=rc124` instead of being dropped.

### 3.7 The 1M haystack, and why it is built this way

`bench.sh prepare`:

1. Writes a deterministic 4.3 MB haystack (`python3`, seed `0x1A8B`): ~20 k “Record NNNNNNN: …” lines with
   randomised subjects/states, one needle at 60 % depth —
   `NOTE FROM THE FACILITIES OFFICE: the access code for the vault is MAGENTA-FALCON-7412.` — and a
   question + `Answer:` tail. Verified: 4,341,153 bytes, 12 chunks, needle appears exactly once.
2. Splits it on line boundaries into ~380 KB chunks (so the needle can never be cut mid-token).
3. Tokenises each chunk **on iron** with `tokenize --raw` (no CUDA init, §1.4) and concatenates the ids into a
   single CSV — chunk boundaries cost a token or two, irrelevant for retrieval.
4. Enforces three gates before any GPU time: `tokens < 1,048,000` (leaves room under `ctx`, F8/F9), CSV bytes
   `< 8.1 MB` (F7), and re-derives the target from the measured tokens/bytes and retries (up to 3×) when a gate
   trips, because the chars-per-token ratio of synthetic prose is only a guess.
5. Records `needle_hit` by scanning the run's decoded output for `MAGENTA-FALCON-7412`. Decoding is enabled by
   passing `--prompt .` **alongside** `--tokens-file`: `has_tokens_arg` makes the CSV win for the prompt
   (`src/main.zig:214-239`) while a non-empty `--prompt` still sets `need_tokenizer`
   (`src/main.zig:185`), which turns on the decoded dump (`src/main.zig:375`). This is undocumented in the CLI
   and is the only way to get text out of a `--tokens-file` run.

---

## 4. nsys / ncu recipe

Verified state on iron (2026-11-27):

```
$ ssh iron 'which nsys ncu; ls /opt/cuda/bin | head -30'
which: no nsys in (…)
which: no ncu in (…)
/opt/cuda/bin: __nvcc_device_query bin2c compute-sanitizer crt ctadvisor cu++filt
               cuda-gdb cuda-gdb-minimal … cudafe++ cuobjdump fatbinary nvcc ptxas tileiras
```

* **`nsys`: not installed** anywhere on the root fs (`find / -name 'nsys*'` → empty).
* **`ncu`: installed, off-PATH** at `/home/user/opt/nsight-compute-2026.4/pkg/ncu`, v2026.4.0.0 (GB206
  supported). It is **admin-only**: `/proc/driver/nvidia/params` has `RmProfilingAdminOnly: 1`, and even
  `ncu --query-metrics …` as user `iron` returns `ERR_NVGPUCTRPERM`. The November audit's `ncu-*.csv` are
  root-owned because it ran `sudo bash profile_l2.sh`. **Profiling therefore needs sudo, which is outside the
  read-only-ssh rule — it must be an explicitly approved step, not something the harness does.**

### 4.1 (a) nsys timeline of a 32-token generation

`nsys` must first be installed user-locally (mirroring the existing `nsight-compute` layout, nothing global):

```sh
scp NsightSystems-linux-public-2026.4.*.run gpu-host:/home/user/scratch/tools/
ssh iron 'cd /home/user/scratch/tools && sh NsightSystems-*.run --accept -- -b'
# -> /home/user/scratch/tools/nsight-systems-2026.4/bin/nsys
```

```sh
CUDA_VISIBLE_DEVICES=GPU-0a7f…,GPU-9e05… LD_LIBRARY_PATH=/opt/cuda/lib \
NSYS=/home/user/scratch/tools/nsight-systems-2026.4/bin/nsys
$NSYS profile --force-overwrite true -o nsys-32tok \
  --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none --stats=false \
  /home/user/scratch/<branch>/src/zig-out/bin/squid5090 generate /home/user/models/inkling-2-mini \
    --prompt "Write a Python LRU cache with tests." --raw \
    --mode nvfp4 --kv q4 --ctx 4096 --mtp 0 --temp 0 --max-tokens 32 \
    --embed-host --pp2 --pp2-layout reverse
$NSYS stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum \
  --force-export=true nsys-32tok.nsys-rep
```

Notes: no `--capture-range=cudaProfilerApi` (the engine never calls `cudaProfilerStart`), so the whole process is
traced; ~5.8 s of weight load dominates wall time and the 32 decode steps are ~0.3 s — read
`cuda_gpu_kern_sum` and `cuda_gpu_mem_time_sum`, not the timeline scale. The two rows that matter are the two
GPU activity rows and `CUDA memcpy PtoP` — reverse layout has 2 ownership transitions per forward
(`src/pp2.zig:64-95`, `src/pp2_engine.zig:641-687`), 12/12 has 5 (`PP2-1M.md:12`).

### 4.2 (b) ncu per-kernel metrics for the top-5 kernels

```sh
NCU=/home/user/opt/nsight-compute-2026.4/pkg/ncu
# step 1 - rank (basic = 230 metrics)
$NCU --set basic --launch-count 40 --cache-control none --clock-control none --csv --page raw -o ncu-basic \
  <BIN> generate <MODEL> --prompt "Write a Python LRU cache with tests." --raw \
    --mode nvfp4 --kv q4 --ctx 4096 --mtp 0 --temp 0 --max-tokens 2 --embed-host --pp2 --pp2-layout reverse

# step 2 - targeted metrics, one launch per kernel
$NCU --replay-mode kernel --cache-control none --clock-control none \
  --kernel-name-base demangled \
  --kernel-name 'regex:moe_(up|down)_tc_kernel|qkvrg_fused_nvfp4_mma_kernel|lm_head_nvfp4_mma_stage1_kernel|global_attn_bulk_splitk_kernel' \
  --launch-skip 8 --launch-count 4 --csv --page raw -o ncu-top5 \
  --metrics gpu__time_duration.sum,\
sm__throughput.avg.pct_of_peak_sustained_elapsed,\
sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,\
sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_elapsed,\
dram__throughput.avg.pct_of_peak_sustained_elapsed,\
lts__t_sector_hit_rate.pct,\
l1tex__t_sector_hit_rate.pct,\
sm__warps_active.avg.pct_of_peak_sustained_active,\
launch__registers_per_thread,\
launch__shared_mem_per_block_static,\
launch__shared_mem_per_block_dynamic,\
launch__occupancy_limit_registers,\
launch__occupancy_limit_shared_mem,\
launch__occupancy_limit_warps,\
launch__occupancy_limit_blocks,\
smsp__sass_inst_executed_op_local_ld.sum,\
smsp__sass_inst_executed_op_local_st.sum \
  <BIN> generate … --max-tokens 2 …
```

Every metric name above was checked against this install's own database
(`pkg/sections/*.section`, `pkg/host/target-linux-x64/GpuMetrics/gb20x.config`) — the naive spellings
`smsp__inst_executed_op_local_ld.sum` **do not exist** in 2026.4 (they are `smsp__sass_inst_executed_op_local_*`),
and `--query-metrics` cannot be used to discover names because it needs the counters you do not have (F15).

Mapping to the requested list: SM/Tensor utilisation = `sm__throughput…` + both `sm__pipe_tensor*`; DRAM =
`dram__throughput…`; L2 hit = `lts__t_sector_hit_rate.pct` (+ `l1tex__t_sector_hit_rate.pct` for L1); registers =
`launch__registers_per_thread`; spills = `smsp__sass_inst_executed_op_local_{ld,st}.sum` dynamic + `LOCAL:` bytes
static (§4.3); achieved occupancy = `sm__warps_active.avg.pct_of_peak_sustained_active`, with the four
`launch__occupancy_limit_*` explaining *why*.

**Is `--set full` affordable? No.** `ncu --list-sets` on iron reports `full` = **9,183 estimated metrics**
(`basic` 230, `detailed` 1,151, `pmsampling` 1,371, `roofline` 6,783). At ~30 replay passes per launch that is
minutes per launch and a re-executed kernel each pass — for 5 kernels × 48 visits it is a day, and it destroys
inter-kernel L2 state (`--cache-control all` is the default; the November audit deliberately used
`--cache-control none`, `/home/user/inkling-audit-20261126/profile_l2_min.sh:14-20`). Use the 17-metric list, or
`--set detailed` on one kernel if you need the full memory tables.

Two more caveats: `--devices 0` restricts collection to CUDA0 (the 36-visit graph segment) — otherwise ncu
serialises both GPUs and the PtoP overlap disappears; and graph-node launches are supported but serialised, so
take per-kernel numbers from `--no-graph` and all overlap questions from §4.1.

### 4.3 Static register/spill audit (no GPU, no sudo — run it every build)

```sh
ssh iron '/opt/cuda/bin/cuobjdump -res-usage /home/user/scratch/<branch>/src/zig-out/bin/squid5090' > res-usage.txt
grep -c 'LOCAL:0' res-usage.txt     # 368/368 meant zero spills for the 5060 audit
```

This is the method `AUDIT-5060.md` used (“368 device functions … LOCAL:0 on every function”), and `bench.sh build`
runs it automatically.

---

## 5. Baseline table (template + provenance)

Every number below exists today; the empty rows are what A/B/C fill. **`SOURCE-INFO` does not exist** — neither in
this repo nor anywhere under `/home/user` (`find /home/user -iname '*SOURCE*INFO*'` → nothing), even though
`BASELINE.md:63` cites it. The 114.66/113.36/113.58 triple lives only in the `ad59ef8` commit body.

| # | config | ctx | gen tok | mode / kv | mtp | graph | median tok/s | peak VRAM | source (verbatim) |
|---|---|---|---|---:|---|---:|---|---|---|
| R1 | single 5090, upstream (reference ceiling) | 8K | 1024 | nvfp4/q4 | 7 | on | 589.5 (code), 332.5 (chat) | 15.6 GiB | `README.md:5`, `README.md:26` |
| R2 | single 5090, `longctx` synthetic | 1M | — | nvfp4/q4 | 7 | on | 96.1 (B=4@dl=2.5), 45.0 (B=1) | 22.47 GiB | `PLAN.md:80` |
| R3 | single 5060 Ti (one card) | 65K | 512 | nvfp4/q4 | 7 | on | 187.18 (min 187.16 / max 187.18) | 13.69+1.55 GiB | `/home/user/inkling-audit-20261126/bench-base-512.txt` MEDIAN line |
| R4 | single 5060 Ti | 65K | 128 | nvfp4/q4 | 0 | on | 115.20 | — | `…/mtp0-base.txt` run 1–3 lines |
| B1 | PP2 12/12 (frozen single-GPU 5090 binary vs PP2) | 32K | 512 | nvfp4/q4 | 0 | off | **114.66** (baseline) / **113.36** (PP2 eager) | 14.9–15.1 GiB | `ad59ef8` commit body |
| B2 | PP2 6/12/6 reverse, graph | 32K | 512 | nvfp4/q4 | 0 | on | **113.58** | 14,404 / 10,453 MiB at 1M load | `ad59ef8` commit body |
| B3 | PP2 12/12 | 32K | ~256 | nvfp4/q4 | 0 | off | ~112 (vs ~114 single-GPU) | 14.9/15.1 GiB | `047c610` commit body |
| B4 | PP2 12/12 | 1M alloc | EOS-short | nvfp4/q4 | 0 | off | ~113 | **12.2 / 12.7 GiB** | `0897da5` body, `PP2-1M.md:17-18` |
| B5 | PP2 6/12/6 reverse | 32K | 32 | nvfp4/q4 | 0 | on | 112.84 (prefill 109.67 ms) | — | `BASELINE.md:42-47` |
| B6 | PP2 6/12/6 reverse, 3 runs | 32K | 256 | nvfp4/q4 | 0 | on | **113.68** (113.47–113.69), prefill 164.28 ms | — | `BASELINE.md:53` |
| B7 | PP2 12/12, 3 runs | 32K | 256 | nvfp4/q4 | 0 | **off** | **112.36** (112.11–112.37), prefill 167.31 ms | — | `BASELINE.md:54` |
| — | **A: PP2 6/12/6 reverse, graph on** | 4096 | 512 | nvfp4/q4 | 0 | on | *(harness)* | *(harness)* | `bench.sh run --classes A` |
| — | **A: PP2 6/12/6 reverse, graph off** | 4096 | 512 | nvfp4/q4 | 0 | off | *(harness)* | *(harness)* | ditto |
| — | **A: PP2 12/12, graph off (forced)** | 4096 | 512 | nvfp4/q4 | 0 | off | *(harness)* | *(harness)* | ditto |
| — | **B: PP2 1M decode, needle** | 1M | 32 | nvfp4/q4 | 0 | on | *(harness)* | *(harness; expect ≈14.4 GiB g0)* | `bench.sh run --classes B` |
| — | **C: PP2 1M prefill** | 1M | 1 | nvfp4/q4 | 0 | on | *(harness; hours)* | *(harness)* | `bench.sh run --classes C --allow-slow-prefill` |

Two reading notes for the table:

* B6 vs B7 differ by 1.2 % (113.68 vs 112.36) and **are not graph-comparable** — 12/12 has no capture path
  (`BASELINE.md:56-61`, `src/main.zig:265`). Any "12/12 is slower" claim must carry that qualifier.
* R4 (115.20 tok/s, single card, mtp=0) vs B1 (113.36, PP2, mtp=0) says the *PP2 penalty at B=1 is ~1.6 %*; the
  whole 187 vs 113 gap on the same hardware is MTP, not the pipeline. That is P1's business (`OPT-PLAN.md:47-49`),
  but the harness must not let it be mistaken for a pipeline regression — hence `mtp` is a column, not a footnote.

---

## 6. HYPOTHESES the harness is designed to kill (in order)

1. **1M prefill is 1–3 h** (F6: 131k chunks × ≥9 ms). *Test:* `--prefill-ladder 32768,131072,262144`, fit
   `ms ≈ a + b·pos`, predict 1M, then confirm once with `--allow-slow-prefill`. If the fit is linear in `pos`,
   the Split-K global attention is doing its job; if it is superlinear, that is the finding.
2. **Reverse's 1M peak (14,404 MiB) is at the allocation ceiling, not a decode-time high-water mark.**
   *Test:* compare `peak_vram_gpu0_mib` for B (1M decode) against C (1M prefill) and against the 347 MiB idle
   baseline; the difference is transient workspace.
3. **Graph capture is worth <1 % at 32k** (`ad59ef8` body says "within noise"; B2 113.58 vs 113.36). *Test:* A
   with `--no-graph` vs default, 3 runs each, same process-level config — the harness prints exactly that pair.
4. **LLM-side decode at 1M on 2×5060 is ~10× slower than the 5090 number in `PLAN.md:80`** (no `longctx` on PP2,
   no measurement exists). *Test:* class B `tok_s` vs 96.1 tok/s @1M on a 5090; the gap is the 36-vs-170 SM
   geometry plus the 8-token chunking.
5. **`wip-iron-live` cannot be measured at all** (F17: the batched-prefill port panics). *Test:* `bench.sh`
   points at whatever branch is checked out; running it against `wip-iron-live` should produce `status=rc134`
   rows, not numbers — that is the expected outcome and should be recorded, not debugged in the harness.

---

## 7. Gap index

Machine-readable in `gaps.json` (16 entries). Highest priority:

| id | one line | file:line |
|---|---|---|
| a8-01 | parity gate greps a marker string that `ad59ef8` deleted → gate always fails | `tools/pp2_parity.sh:28` |
| a8-02 | no `kld`/`logits` on PP2 and no `kld_corpus.txt` → zero quality metric | `src/main.zig:512-522` |
| a8-03 | 1M prefill unmeasurable: `longctx` refuses `--pp2` | `src/main.zig:246-249` |
| a8-04 | published 1M peak VRAM is the 12/12 number; reverse needs 14.4 GiB | `PP2-1M.md:17` |
| a8-05 | `--tokens-file` silently truncates at 8 MiB | `src/main.zig:229-235` |
| a8-06 | prompt ≥ ctx silently returns empty stats, exit 0 | `src/pp2_engine.zig:444` |
| a8-07 | MTP forced off under `--pp2` → "mtp on" rows are impossible | `src/main.zig:258-261` |
| a8-08 | no `ttft_ms` anywhere; harness derives it from `prefill_ms` | `src/engine.zig:22-33` |
| a8-09 | `bench` warmup double-prefills and prints only the last prefill | `src/main.zig:383`, `:433-436` |
| a8-10 | no JSONL/commit stamping; provenance lives in commit messages | `BASELINE.md:63` |
| a8-11 | PP2 logs no VRAM accounting → only external sampling works | `src/pp2_engine.zig:123` |
| a8-12 | ncu is admin-only (`RmProfilingAdminOnly: 1`); nsys absent | `/proc/driver/nvidia/params` |
| a8-13 | no needle corpus/expected answers checked in | `PLAN.md:74-77` |
| a8-14 | clocks unlocked, persistence off → run-to-run comparability risk | `nvidia-smi -q` on iron |
| a8-15 | 1M parity cannot use the single-GPU oracle (23.2 GiB > 16 GiB) | `tools/pp2_parity.sh:7` |
| a8-16 | `tok_s` excludes the first token, so it disagrees with `tokens/(ttft+decode)` | `src/main.zig:402` |

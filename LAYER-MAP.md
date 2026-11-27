# Layer map — verified against the model files and this fork's own code

Both sessions were arguing about whether the split is 0-based or 1-based. It is settled: the
physical layer map is 0-based, and the only 1-based tensor family is `attn_queries`. Verified
on iron against `/home/user/models/inkling-2-mini/{config.json,model.safetensors.index.json}`
and in this fork at `ad59ef8`.

## Tensors

- `model.llm.layers.N` exists for N = 0..23. There is no `layers.24`.
- `config.text_config.loop_config`: `core_start = 6`, `core_end = 18` (half-open, 0-based).
- `local_layer_ids` omits 5, 11, 17, 23 — those four are the global/full-attention layers.
- `src/constants.zig:99` `is_global_layer(l) = (l + 1) % block_layer_count == 0` → exactly
  5, 11, 17, 23. Rule and config agree.

## Visit schedule (`src/constants.zig:114`, `build_visit_schedule`)

| visit range | physical layers | passes | count |
|---|---|---|---|
| 0–5 | 0–5 | 1 | 6 |
| 6–41 | 6–17 | 3 | 36 |
| 42–47 | 18–23 | 1 | 6 |

48 visits total = 6 + 36 + 6, matching the model card's "middle 12 layers run three times".

- `mtp_target_visits = {5, 23, 41, 48}` (`src/constants.zig:44`) are **visit indices**, not
  physical layers. Visit 48 is the post-final visit.
- 6/12/6-reverse ownership: GPU0 owns physical 6–17 (36 of 48 visits); GPU1 owns 0–5 and
  18–23 (12 visits). That 36:12 imbalance is the layout's defining property.

## The one 1-based family: `attn_queries`

```
src/weights.zig:73    attn_queries: [constants.layer_count - 1]?[*]f32   // 23 entries
src/weights.zig:235   "model.llm.attn_res.attn_queries.{d}", layer_idx - 1   // layer_idx 1..23
src/engine.zig:1464   if (l > 0) w.attn_queries[l - 1] else null,
src/engine.zig:2255   if (l > 0) w.attn_queries[l - 1] else null,
src/engine.zig:2583   w.attn_queries[nl - 1].?
```

So tensor `attn_queries.N` belongs to physical layer N+1, and layer 0 has none. This is a
property of that tensor family (the attention-residual query is consumed by the *following*
layer), it is intentional, and it is validated by bit-exact single-GPU greedy parity.

It cannot cause a split bug, because `attn_queries` is loaded for **all** layers on **both**
devices — it is not owner-filtered (`src/weights.zig:230-240`).

## What this means for the prefill parity failure

The batched-prefill WIP diverging at visit 6 is **not** a layer-numbering or layer-ownership
error. It is a state-transfer bug at the segment seam: the WIP defers the layer-5 MLP post to
the destination device and carries it across in `p_boundary_ring` + `p_boundary_mlp_sconv_w`.
See `.audit/a3-prefill/report.md` (copied to `docs/audit-2026-11-27/`) for the allocation
audit and the recommended fix: close the pending MLP post on the source device at
`segment_end`, which removes those two buffers entirely and cuts the boundary payload from
302 MB to ~113 MB per chunk.

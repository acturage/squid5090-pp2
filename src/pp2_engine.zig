// Two-device pipeline-parallel Inkling-2-Mini engine.
//
// Two ownership layouts are supported (see pp2.zig):
//   split_12_12:      GPU0 layers 0..11, GPU1 12..23 (six segments)
//   middle12_reverse: GPU0 6..17, GPU1 0..5 and 18..23 (three segments)
//
// Every visit's KV cache and short-convolution rings stay on the device that
// executes that visit. Only small recurrent activation state crosses PCIe at
// the ownership transitions. In the reverse layout the whole 36-visit repeated
// block is GPU0-local and can be replayed as one CUDA graph.
//
// MTP (DSpark drafter): the machinery is present and correct-by-construction,
// but the CLI still forces --mtp 0 (main.zig) because the verify path, the
// per-width segment graphs and the rejection sampler are not ported yet. The
// drafter, when enabled, lives entirely on GPU1 (embed / unembed / final_norm
// are GPU1-only, and tap 0 + tap 3 are produced there).
//
// Verify width is FIXED per engine build (PP2Engine.num_drafts) and selected on
// the host by choosing which pre-captured graph pair to launch. Do not port the
// single-GPU adaptive {2,4,8} cudaGraphCondTypeSwitch here: it lives inside one
// device's graph, while in PP2 the width re-shapes GPU0's 36-visit segment on a
// different device. Running always-B=8 and discarding rows would instead waste
// 4 of 8 rows on the device that already owns 36 of the 48 visits.

const constants = @import("constants.zig");
const cuda = @import("cuda.zig");
const engine_mod = @import("engine.zig");
const kld = @import("kld.zig");
const pp2 = @import("pp2.zig");
const prefix_policy = @import("prefix_policy.zig");
const std = @import("std");
const tiger = @import("tiger.zig");
const weights_mod = @import("weights.zig");

const transition_event_count: usize = 5;
const prefix_checkpoint_count: usize = prefix_policy.checkpoint_slots;
const prefix_idle_ns: u64 = prefix_policy.cache_idle_ns;

/// Which prefill path produced a chunk. PP2 has two: the exact per-8 path
/// (`mtp_block_size_max` tokens per forward) and, once feat/prefill-boundary
/// lands, the batched Tensor-Core path (32..2048 tokens per forward).
/// SQUID_NO_TC_PREFILL always selects per-8.
pub const PrefillPath = enum { per_eight, batched };

pub fn prefillPathName(path: PrefillPath) []const u8 {
    return switch (path) {
        .per_eight => "per-8",
        .batched => "batched",
    };
}

/// One completed prefill chunk, as observed by `longctx --pp2`.
///
/// `used_bytes` is the whole-device used total (cudaMemGetInfo) sampled right
/// after both pipeline streams reached completion, so it includes the CUDA
/// context and any other process on the card — not just this engine's arenas.
/// That is deliberate: it is the number that predicts an OOM on the next run.
pub const PrefillChunkSample = struct {
    index: u32,
    tokens: u32,
    cumulative: u32,
    chunk_ms: f64,
    used_bytes: [2]u64,
    total_bytes: [2]u64,
    path: PrefillPath,
};

pub const PrefillObserver = struct {
    context: ?*anyopaque = null,
    /// Return false to stop the fill. longctx uses this to abort cleanly when
    /// a VRAM query fails instead of panicking mid-chunk.
    on_chunk: ?*const fn (context: ?*anyopaque, sample: PrefillChunkSample) bool = null,
};

const PP2PrefixCheckpoint = struct {
    pos: u32 = 0,
    valid: bool = false,
    data: [2][]u8 = .{ &.{}, &.{} },
};

pub const PP2Engine = struct {
    weights: [2]weights_mod.ModelWeights = .{ .{}, .{} },
    engines: [2]engine_mod.Engine = .{ .{}, .{} },
    transition_events: [5]?*anyopaque = @splat(null),
    transition_count: usize = 0,
    // Recorded on GPU1 after its final segment of each forward; both streams
    // wait on it before the next forward's work. Without this back-pressure,
    // GPU0's next-forward segment-0 kernels and transition-0 peer copies
    // overwrite GPU1's core buffers while GPU1's previous final segment is
    // still reading them (the pipeline tail is otherwise ungated).
    release_event: ?*anyopaque = null,
    context_tokens_max: u32 = 0,
    kv_format: constants.KVFormat = .q4,
    use_graphs: bool = false,
    /// Non-zero only when the caller asked for speculative decoding AND the
    /// drafter was loaded. Everything MTP-related in this engine is gated on
    /// this field, so `--mtp 0` (the default, and the only value the CLI
    /// currently lets through) leaves every kernel launch byte-for-byte
    /// unchanged.
    num_drafts: u32 = 0,
    sample_params: engine_mod.SampleParams = .{},
    initialized: bool = false,
    h_pos: i32 = 0,
    h_token: i32 = 0,

    prefix_cache_enabled: bool = false,
    prefix_session_tokens: []i32 = &.{},
    prefix_session_len: u32 = 0,
    prefix_last_used_ns: u64 = 0,
    prefix_checkpoints: [prefix_checkpoint_count]PP2PrefixCheckpoint = @splat(.{}),

    /// Non-null only while a caller wants per-chunk prefill telemetry
    /// (`longctx --pp2`). Null on serve/generate/bench/kld, which keeps those
    /// paths free of the extra per-chunk stream syncs.
    prefill_observer: ?PrefillObserver = null,
    prefill_chunks: u32 = 0,
    prefill_aborted: bool = false,
    prefill_abort_chunk: u32 = 0,
    prefill_abort_device: u32 = 0,
    prefill_abort_rc: i32 = 0,

    pub fn init(
        self: *PP2Engine,
        model_directory: []const u8,
        quant_mode: constants.QuantMode,
        context_tokens_max: u32,
        kv_format: constants.KVFormat,
        embed_on_host: bool,
        use_graphs: bool,
        mtp_drafts: u32,
    ) bool {
        tiger.assert(context_tokens_max >= 64);
        tiger.assert(quant_mode == .nvfp4);
        self.context_tokens_max = context_tokens_max;
        self.kv_format = kv_format;
        self.use_graphs = use_graphs;
        self.num_drafts = @min(mtp_drafts, constants.mtp_draft_count_max);

        var device: u32 = 0;
        while (device < pp2.device_count) : (device += 1) {
            tiger.assert_cuda(cuda.squid_cuda_set_device(@intCast(device)));
            // The drafter lives with the LM head: embed, unembed/final_norm and
            // (when the draft vocab is not pruned) unembed_draft all belong to
            // GPU1. Requesting the drafter on GPU0 would need a second copy of
            // the embedding plus a second tap transfer direction, so it is not
            // an option here. With --mtp 0 this argument stays false and the
            // weight set, VRAM footprint and kernel stream are unchanged.
            const load_mtp: bool = self.num_drafts > 0 and pp2.owns_lm_head(device);
            if (!self.weights[device].load(model_directory, quant_mode, load_mtp, embed_on_host, "", device)) {
                tiger.print_stderr("[pp2] Failed to load weights on GPU{d}\n", .{device});
                return false;
            }
            tiger.assert(!load_mtp or device == 1);
            self.engines[device].init_owned(
                &self.weights[device],
                context_tokens_max,
                use_graphs,
                kv_format,
                device,
                device,
            );
        }

        if (tiger.getenv("SQUID_PP2_VERIFY_WEIGHTS") != null) self.verify_weight_scales();
        if (tiger.getenv("SQUID_PP2_VERIFY_WEIGHT_BYTES") != null) self.verify_weight_bytes();

        // A missing/unloadable mtp.safetensors must not leave the engine
        // "MTP-enabled" with null drafter buffers; drop to plain decode with a
        // message instead (audit a1-mtp Q2 trap).
        if (self.num_drafts > 0 and !self.engines[1].drafter_ready()) {
            tiger.print_stderr(
                "[pp2] DSpark drafter requested but not resident on GPU1 (mtp.safetensors missing?); MTP disabled\n",
                .{},
            );
            self.num_drafts = 0;
        }

        var can01: i32 = 0;
        var can10: i32 = 0;
        tiger.assert_cuda(cuda.squid_cuda_device_can_access_peer(&can01, 0, 1));
        tiger.assert_cuda(cuda.squid_cuda_device_can_access_peer(&can10, 1, 0));
        tiger.assert(can01 != 0 and can10 != 0);

        // Peer access is normally fresh in a new process. Ignore a nonzero return
        // only when it is the harmless "already enabled" case; the first peer copy
        // below still asserts the actual transfer path.
        _ = cuda.squid_cuda_device_enable_peer_access(0, 1);
        _ = cuda.squid_cuda_device_enable_peer_access(1, 0);

        var transition_idx: usize = 0;
        const schedule = constants.build_visit_schedule();
        const ranges = pp2.segment_ranges(&schedule);
        self.transition_count = ranges.len - 1;
        while (transition_idx < self.transition_count) : (transition_idx += 1) {
            const source_device: u32 = ranges.items[transition_idx].device;
            tiger.assert_cuda(cuda.squid_cuda_set_device(@intCast(source_device)));
            tiger.assert_cuda(cuda.squid_cuda_event_create(&self.transition_events[transition_idx], 1));
        }

        tiger.assert_cuda(cuda.squid_cuda_set_device(1));
        tiger.assert_cuda(cuda.squid_cuda_event_create(&self.release_event, 1));
        // Pre-record so the first forward's back-pressure wait targets a
        // completed record instead of a never-recorded event.
        tiger.assert_cuda(cuda.squid_cuda_event_record(self.release_event, self.engines[1].stream));
        tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.engines[1].stream));

        self.initialized = true;
        tiger.print_stdout(
            "[pp2] devices=0,1 layout={s} ctx={d} kv={s} mtp={s} graphs={s}\n",
            .{
                pp2.getLayout().name(),
                context_tokens_max,
                kv_format.name(),
                if (self.num_drafts > 0) "drafter-fed" else "off",
                if (use_graphs) "on" else "off",
            },
        );
        self.logVramAccounting();
        return true;
    }

    /// One line of PP2's own VRAM accounting, per device, in MiB so it compares
    /// directly with `nvidia-smi --query-gpu=memory.used`. Each arena is a single
    /// cudaMalloc; `resident` is weights + runtime arena (which contains the KV
    /// cache), and it excludes the CUDA context, cuBLAS handles and any transient
    /// workspace, so a 1M process may show more than this in nvidia-smi.
    fn logVramAccounting(self: *PP2Engine) void {
        const mib: u64 = 1024 * 1024;
        var line_buf: [512]u8 = undefined;
        var w = tiger.ByteWriter.init(&line_buf);
        var device: u32 = 0;
        while (device < pp2.device_count) : (device += 1) {
            const weights_bytes = self.weights[device].arena.capacity_bytes;
            const runtime_bytes = self.engines[device].arena.capacity_bytes;
            const kv_bytes = self.engines[device].kv_bytes;
            tiger.assert(runtime_bytes >= kv_bytes);
            w.append_fmt(
                "{s}gpu{d} weights={d}MiB runtime={d}MiB kv={d}MiB resident={d}MiB",
                .{
                    if (device == 0) "" else " | ",
                    device,
                    weights_bytes / mib,
                    runtime_bytes / mib,
                    kv_bytes / mib,
                    (weights_bytes + runtime_bytes) / mib,
                },
            );
        }
        tiger.print_stdout(
            "[pp2-vram] {s} (estimate: excludes CUDA context, cuBLAS, workspace)\n",
            .{w.slice()},
        );
    }

    fn verify_weight_scales(self: *PP2Engine) void {
        var mismatches: usize = 0;

        if (self.weights[0].unembed.data != null and self.weights[1].unembed.data != null and
            self.weights[0].unembed.global_scale != self.weights[1].unembed.global_scale)
        {
            mismatches += 1;
            tiger.print_stdout(
                "[pp2-weights] unembed global_scale {d} != {d}\n",
                .{ self.weights[0].unembed.global_scale, self.weights[1].unembed.global_scale },
            );
        }

        var layer: u32 = 0;
        while (layer < constants.layer_count) : (layer += 1) {
            // Split loads: only compare tensors both packs actually own.
            if (self.weights[0].layers[layer].w_qrgs.data == null or self.weights[1].layers[layer].w_qrgs.data == null) continue;
            const a = &self.weights[0].layers[layer];
            const b = &self.weights[1].layers[layer];

            const pairs = [_]struct { name: []const u8, a: f32, b: f32 }{
                .{ .name = "w_qrgs", .a = a.w_qrgs.global_scale, .b = b.w_qrgs.global_scale },
                .{ .name = "w_kv", .a = a.w_kv.global_scale, .b = b.w_kv.global_scale },
                .{ .name = "w_o", .a = a.w_o.global_scale, .b = b.w_o.global_scale },
                .{ .name = "router", .a = a.router_nvfp4.global_scale, .b = b.router_nvfp4.global_scale },
            };
            for (pairs) |pair| {
                if (pair.a != pair.b) {
                    mismatches += 1;
                    tiger.print_stdout(
                        "[pp2-weights] L{d} {s} global_scale {d} != {d}\n",
                        .{ layer, pair.name, pair.a, pair.b },
                    );
                }
            }

            var ctrl_idx: usize = 0;
            while (ctrl_idx < a.ctrl.len) : (ctrl_idx += 1) {
                const ca = &a.ctrl[ctrl_idx];
                const cb = &b.ctrl[ctrl_idx];
                const ctrl_pairs = [_]struct { name: []const u8, a: f32, b: f32 }{
                    .{ .name = "down", .a = ca.down_nvfp4.global_scale, .b = cb.down_nvfp4.global_scale },
                    .{ .name = "forget", .a = ca.forget_nvfp4.global_scale, .b = cb.forget_nvfp4.global_scale },
                    .{ .name = "gain", .a = ca.gain_nvfp4.global_scale, .b = cb.gain_nvfp4.global_scale },
                };
                for (ctrl_pairs) |pair| {
                    if (pair.a != pair.b) {
                        mismatches += 1;
                        tiger.print_stdout(
                            "[pp2-weights] L{d} ctrl{d} {s} global_scale {d} != {d}\n",
                            .{ layer, ctrl_idx, pair.name, pair.a, pair.b },
                        );
                    }
                }
            }
        }

        tiger.print_stdout("[pp2-weights] global_scale mismatches={d}\n", .{mismatches});
    }

    fn device_bytes_equal(
        self: *PP2Engine,
        device0_ptr: *const anyopaque,
        device1_ptr: *const anyopaque,
        bytes: usize,
    ) bool {
        const host0 = tiger.alloc_host_zeroed(u8, bytes);
        defer tiger.free_host_slice(u8, host0);
        const host1 = tiger.alloc_host_zeroed(u8, bytes);
        defer tiger.free_host_slice(u8, host1);

        tiger.assert_cuda(cuda.squid_cuda_set_device(0));
        tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(host0.ptr), device0_ptr, bytes, self.engines[0].stream));
        tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.engines[0].stream));
        tiger.assert_cuda(cuda.squid_cuda_set_device(1));
        tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(host1.ptr), device1_ptr, bytes, self.engines[1].stream));
        tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.engines[1].stream));
        return std.mem.eql(u8, host0, host1);
    }

    fn verify_weight_bytes(self: *PP2Engine) void {
        var mismatches: usize = 0;
        var layer: u32 = 12;
        while (layer < 18) : (layer += 1) {
            const a = &self.weights[0].layers[layer];
            const b = &self.weights[1].layers[layer];

            // Split loads: GPU0 holds layers 0-11 (plus layer 12's boundary
            // attn_norm), so cross-pack comparisons cover only the shared
            // query arrays for layers this pair both fully owns.
            if (a.w_qrgs.data == null or b.w_qrgs.data == null) {
                if (!self.device_bytes_equal(@ptrCast(self.weights[0].attn_queries[layer - 1].?), @ptrCast(self.weights[1].attn_queries[layer - 1].?), constants.hidden_dim * 4)) {
                    mismatches += 1;
                    tiger.print_stdout("[pp2-weight-bytes] L{d} attn_query mismatch\n", .{layer});
                }
                if (!self.device_bytes_equal(@ptrCast(self.weights[0].mlp_queries[layer].?), @ptrCast(self.weights[1].mlp_queries[layer].?), constants.hidden_dim * 4)) {
                    mismatches += 1;
                    tiger.print_stdout("[pp2-weight-bytes] L{d} mlp_query mismatch\n", .{layer});
                }
                continue;
            }

            const linears = [_]struct { name: []const u8, a: cuda.CLinearWeight, b: cuda.CLinearWeight }{
                .{ .name = "w_qrgs", .a = a.w_qrgs, .b = b.w_qrgs },
                .{ .name = "w_kv", .a = a.w_kv, .b = b.w_kv },
                .{ .name = "w_o", .a = a.w_o, .b = b.w_o },
                .{ .name = "router", .a = a.router_nvfp4, .b = b.router_nvfp4 },
            };
            for (linears) |lw| {
                const rows: usize = @intCast(lw.a.rows);
                const cols: usize = @intCast(lw.a.cols);
                const data_bytes: usize = rows * (cols / 2);
                const scale_bytes: usize = rows * (cols / 16);
                if (!self.device_bytes_equal(lw.a.data.?, lw.b.data.?, data_bytes)) {
                    mismatches += 1;
                    tiger.print_stdout("[pp2-weight-bytes] L{d} {s} data mismatch\n", .{ layer, lw.name });
                }
                if (!self.device_bytes_equal(lw.a.scales.?, lw.b.scales.?, scale_bytes)) {
                    mismatches += 1;
                    tiger.print_stdout("[pp2-weight-bytes] L{d} {s} scales mismatch\n", .{ layer, lw.name });
                }
            }

            const banks = [_]struct { name: []const u8, a: cuda.CExpertBank, b: cuda.CExpertBank }{
                .{ .name = "w13", .a = a.w13, .b = b.w13 },
                .{ .name = "w2", .a = a.w2, .b = b.w2 },
            };
            for (banks) |bank| {
                const experts: usize = @intCast(bank.a.n_experts);
                const rows: usize = @intCast(bank.a.rows);
                const cols: usize = @intCast(bank.a.cols);
                const data_bytes: usize = experts * rows * (cols / 2);
                const scale_bytes: usize = experts * rows * (cols / 16);
                if (!self.device_bytes_equal(bank.a.data.?, bank.b.data.?, data_bytes)) {
                    mismatches += 1;
                    tiger.print_stdout("[pp2-weight-bytes] L{d} {s} expert data mismatch\n", .{ layer, bank.name });
                }
                if (!self.device_bytes_equal(bank.a.scales.?, bank.b.scales.?, scale_bytes)) {
                    mismatches += 1;
                    tiger.print_stdout("[pp2-weight-bytes] L{d} {s} expert scales mismatch\n", .{ layer, bank.name });
                }
            }

            if (!self.device_bytes_equal(@ptrCast(self.weights[0].attn_queries[layer - 1].?), @ptrCast(self.weights[1].attn_queries[layer - 1].?), constants.hidden_dim * 4)) {
                mismatches += 1;
                tiger.print_stdout("[pp2-weight-bytes] L{d} attn_query mismatch\n", .{layer});
            }
            if (!self.device_bytes_equal(@ptrCast(self.weights[0].mlp_queries[layer].?), @ptrCast(self.weights[1].mlp_queries[layer].?), constants.hidden_dim * 4)) {
                mismatches += 1;
                tiger.print_stdout("[pp2-weight-bytes] L{d} mlp_query mismatch\n", .{layer});
            }

            const norm0: *const anyopaque = if (a.is_global) a.q_in_norm.? else a.attn_norm.?;
            const norm1: *const anyopaque = if (b.is_global) b.q_in_norm.? else b.attn_norm.?;
            const small_tensors = [_]struct { name: []const u8, a: *const anyopaque, b: *const anyopaque, bytes: usize }{
                .{ .name = "input_norm0", .a = norm0, .b = norm1, .bytes = constants.hidden_dim * 2 },
                .{ .name = "mlp_norm", .a = a.mlp_norm.?, .b = b.mlp_norm.?, .bytes = constants.hidden_dim * 2 },
                .{ .name = "attn_sconv", .a = a.attn_sconv_w.?, .b = b.attn_sconv_w.?, .bytes = constants.hidden_dim * constants.conv_tap_count * 2 },
                .{ .name = "mlp_sconv", .a = a.mlp_sconv_w.?, .b = b.mlp_sconv_w.?, .bytes = constants.hidden_dim * constants.conv_tap_count * 2 },
                .{ .name = "q_clip", .a = a.q_clip_scale.?, .b = b.q_clip_scale.?, .bytes = constants.head_count * constants.head_dim * 2 },
                .{ .name = "rel_clip", .a = a.rel_clip_scale.?, .b = b.rel_clip_scale.?, .bytes = constants.head_count * constants.rel_dim * 2 },
                .{ .name = "rel_proj", .a = a.rel_logits_proj.?, .b = b.rel_logits_proj.?, .bytes = constants.rel_dim * constants.rel_extent * 2 },
                .{ .name = "router_bias", .a = @ptrCast(a.router_bias.?), .b = @ptrCast(b.router_bias.?), .bytes = constants.expert_count * 4 },
            };
            for (small_tensors) |tensor| {
                if (!self.device_bytes_equal(tensor.a, tensor.b, tensor.bytes)) {
                    mismatches += 1;
                    tiger.print_stdout("[pp2-weight-bytes] L{d} {s} mismatch\n", .{ layer, tensor.name });
                }
            }
        }
        tiger.print_stdout("[pp2-weight-bytes] dense+expert+small mismatches={d}\n", .{mismatches});
    }

    pub fn deinit(self: *PP2Engine) void {
        if (!self.initialized) return;
        self.deinit_prefix_cache();

        var transition_idx: usize = 0;
        const schedule = constants.build_visit_schedule();
        const ranges = pp2.segment_ranges(&schedule);
        while (transition_idx < self.transition_count) : (transition_idx += 1) {
            const source_device: u32 = ranges.items[transition_idx].device;
            tiger.assert_cuda(cuda.squid_cuda_set_device(@intCast(source_device)));
            if (self.transition_events[transition_idx]) |ev| {
                tiger.assert_cuda(cuda.squid_cuda_event_destroy(ev));
                self.transition_events[transition_idx] = null;
            }
        }

        tiger.assert_cuda(cuda.squid_cuda_set_device(1));
        if (self.release_event) |ev| {
            tiger.assert_cuda(cuda.squid_cuda_event_destroy(ev));
            self.release_event = null;
        }

        var device: u32 = 0;
        while (device < pp2.device_count) : (device += 1) {
            self.engines[device].deinit();
            tiger.assert_cuda(cuda.squid_cuda_set_device(@intCast(device)));
            self.weights[device].deinit();
        }
        self.initialized = false;
    }

    /// Enable host-RAM prefix checkpoints for both pipeline devices.
    pub fn enable_prefix_cache(self: *PP2Engine) void {
        if (self.prefix_cache_enabled) return;
        if (tiger.getenv("SQUID_PP2_PREFIX_CACHE")) |value| {
            if (std.mem.eql(u8, std.mem.span(value), "0")) return;
        }
        tiger.assert(self.initialized);
        self.prefix_session_tokens = tiger.alloc_host_zeroed(i32, self.context_tokens_max);
        var bytes: usize = self.context_tokens_max * @sizeOf(i32);
        for (&self.prefix_checkpoints) |*ckpt| {
            for (0..2) |device| {
                const n = self.engines[device].prefix_checkpoint_bytes(self.context_tokens_max);
                ckpt.data[device] = tiger.alloc_host_zeroed(u8, n);
                bytes += n;
            }
        }
        self.prefix_cache_enabled = true;
        tiger.print_stdout(
            "[pp2-cache] cross-GPU prefix cache enabled ({d} checkpoints, idle lease={d}s, host RAM={d:.1} GiB, extra VRAM=0 MiB)\n",
            .{ prefix_checkpoint_count, prefix_idle_ns / std.time.ns_per_s, @as(f64, @floatFromInt(bytes)) / (1024.0 * 1024.0 * 1024.0) },
        );
    }

    fn deinit_prefix_cache(self: *PP2Engine) void {
        if (self.prefix_session_tokens.len > 0) tiger.free_host_slice(i32, self.prefix_session_tokens);
        for (&self.prefix_checkpoints) |*ckpt| {
            for (ckpt.data) |buf| {
                if (buf.len > 0) tiger.free_host_slice(u8, buf);
            }
        }
        self.prefix_session_tokens = &.{};
        self.prefix_session_len = 0;
        self.prefix_last_used_ns = 0;
        self.prefix_checkpoints = @splat(.{});
        self.prefix_cache_enabled = false;
    }

    fn invalidate_prefix_cache(self: *PP2Engine) void {
        self.prefix_session_len = 0;
        for (&self.prefix_checkpoints) |*ckpt| ckpt.valid = false;
    }

    fn save_prefix_checkpoint(self: *PP2Engine, slot: usize, pos: u32) void {
        tiger.assert(self.prefix_cache_enabled and slot < prefix_checkpoint_count and pos > 0);
        const ckpt = &self.prefix_checkpoints[slot];
        for (0..2) |device| self.engines[device].save_prefix_checkpoint(ckpt.data[device], pos);
        ckpt.pos = pos;
        ckpt.valid = true;
    }

    fn restore_prefix_checkpoint(self: *PP2Engine, slot: usize) u32 {
        tiger.assert(self.prefix_cache_enabled and slot < prefix_checkpoint_count);
        const ckpt = &self.prefix_checkpoints[slot];
        tiger.assert(ckpt.valid);
        for (0..2) |device| {
            const eng = &self.engines[device];
            eng.restore_prefix_checkpoint(ckpt.data[device], ckpt.pos);
            eng.current_position = @intCast(ckpt.pos);
            tiger.assert_cuda(cuda.squid_cuda_set_device(@intCast(eng.device_id)));
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(eng.d_pos), @ptrCast(&eng.current_position), @sizeOf(i32), eng.stream));
        }
        return ckpt.pos;
    }

    fn append_prefix_token(self: *PP2Engine, token: i32) void {
        if (!self.prefix_cache_enabled or self.prefix_session_len >= self.context_tokens_max) return;
        self.prefix_session_tokens[self.prefix_session_len] = token;
        self.prefix_session_len += 1;
    }

    /// Uniform Engine-facing wrapper used by the OpenAI server. PP2 does not
    /// implement speculative decoding yet, so `num_drafts` is intentionally
    /// ignored.
    pub fn generate(
        self: *PP2Engine,
        prompt: []const i32,
        max_new_tokens_in: u32,
        num_drafts_in: u32,
        out_tokens: []i32,
        on_token: ?engine_mod.TokenCallbackFn,
        callback_context: ?*anyopaque,
    ) engine_mod.GenerateStats {
        return self.generate_with_hint(prompt, 0, max_new_tokens_in, num_drafts_in, out_tokens, on_token, callback_context);
    }

    pub fn generate_pp2(
        self: *PP2Engine,
        prompt: []const i32,
        max_new_tokens_in: u32,
        out_tokens: []i32,
        on_token: ?engine_mod.TokenCallbackFn,
        callback_context: ?*anyopaque,
    ) engine_mod.GenerateStats {
        return self.generate_with_hint(prompt, 0, max_new_tokens_in, self.num_drafts, out_tokens, on_token, callback_context);
    }

    pub fn generate_with_hint(
        self: *PP2Engine,
        prompt: []const i32,
        system_prefix_hint: u32,
        max_new_tokens_in: u32,
        num_drafts_in: u32,
        out_tokens: []i32,
        on_token: ?engine_mod.TokenCallbackFn,
        callback_context: ?*anyopaque,
    ) engine_mod.GenerateStats {
        // The verify path itself is not wired in PP2 yet (audit a1-mtp C1/C4),
        // so a per-request width cannot change the token stream. Warn when a
        // request disagrees with the engine's fixed width instead of silently
        // ignoring it — but never panic on it: this runs per request.
        if (num_drafts_in != self.num_drafts) {
            tiger.print_stderr(
                "[pp2] request asked for {d} drafts but this engine was initialised with {d}; MTP width is fixed at build time\n",
                .{ num_drafts_in, self.num_drafts },
            );
        }
        var stats: engine_mod.GenerateStats = .{ .prompt_tokens = @intCast(prompt.len) };
        tiger.assert(self.initialized);
        if (prompt.len == 0 or max_new_tokens_in == 0) return stats;
        if (prompt.len >= self.context_tokens_max) {
            // Not an empty success: a 1M-token run against a smaller --ctx used
            // to return zeroed stats and exit 0, which reads as a pass.
            tiger.print_stderr(
                "[pp2] ERROR prompt_tokens={d} >= ctx={d}: prefill cannot fit in the KV ring, no token can be generated. Raise --ctx or shorten the prompt.\n",
                .{ prompt.len, self.context_tokens_max },
            );
            stats.prompt_exceeds_context = true;
            return stats;
        }

        var max_new_tokens: u32 = max_new_tokens_in;
        const room: u32 = self.context_tokens_max - @as(u32, @intCast(prompt.len));
        if (max_new_tokens > room) max_new_tokens = room;
        if (out_tokens.len > 0 and max_new_tokens > out_tokens.len) max_new_tokens = @intCast(out_tokens.len);

        const prompt_len: u32 = @intCast(prompt.len);
        var current_position: i32 = 0;
        var start_pos: u32 = 0;
        var update_session = true;
        const observe_prefill: bool = self.prefill_observer != null;
        if (observe_prefill) {
            self.prefill_chunks = 0;
            self.prefill_aborted = false;
            self.prefill_abort_chunk = 0;
            self.prefill_abort_device = 0;
            self.prefill_abort_rc = 0;
        }
        const prefill_start_ns: u64 = tiger.clock_monotonic_ns();
        const now_ns = tiger.clock_monotonic_ns();

        if (self.prefix_cache_enabled) {
            const last_used_ns = self.prefix_last_used_ns;
            self.prefix_last_used_ns = now_ns;
            if (prefix_policy.cacheExpired(now_ns, last_used_ns, prefix_idle_ns)) {
                self.invalidate_prefix_cache();
            }
            const common = prefix_policy.commonPrefix(self.prefix_session_tokens[0..self.prefix_session_len], prompt);
            const side_request = self.prefix_session_len >= 1024 and common < 512 and prompt_len + max_new_tokens + 16 <= 4096;
            if (side_request) {
                update_session = false;
                self.engines[0].reset();
                self.engines[1].reset();
            } else {
                for (&self.prefix_checkpoints) |*ckpt| {
                    if (ckpt.valid and ckpt.pos > common) ckpt.valid = false;
                }
                var positions: [prefix_checkpoint_count]u32 = @splat(0);
                var valid: [prefix_checkpoint_count]bool = @splat(false);
                for (&self.prefix_checkpoints, 0..) |ckpt, slot| {
                    positions[slot] = ckpt.pos;
                    valid[slot] = ckpt.valid;
                }
                self.engines[0].reset();
                self.engines[1].reset();
                if (prefix_policy.bestCheckpoint(positions, valid, common)) |slot| {
                    start_pos = self.restore_prefix_checkpoint(slot);
                    stats.cached_tokens = start_pos;
                } else if (common == 0) {
                    self.invalidate_prefix_cache();
                }
            }
        } else {
            self.engines[0].reset();
            self.engines[1].reset();
        }
        current_position = @intCast(start_pos);

        // The final GPU owns the LM head and sampling state.
        const cfg_h: cuda.CSampleConfig = .{
            .inv_temp = if (self.sample_params.temperature > 0.0) 1.0 / self.sample_params.temperature else 0.0,
            .top_p = self.sample_params.top_p,
            .top_k = self.sample_params.top_k,
            .pad = 0,
            .seed = self.sample_params.seed,
        };
        tiger.assert_cuda(cuda.squid_cuda_set_device(1));
        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(
            @ptrCast(self.engines[1].d_sample_cfg),
            @ptrCast(&cfg_h),
            @sizeOf(cuda.CSampleConfig),
            self.engines[1].stream,
        ));

        const targets = prefix_policy.checkpointTargets(prompt_len, system_prefix_hint);
        var first_tok: i32 = 0;
        var pi: u32 = start_pos;
        while (pi < prompt_len) {
            const remaining: u32 = prompt_len - pi;
            const is_final_chunk: bool = remaining <= constants.mtp_block_size_max;
            var batch: u32 = if (is_final_chunk) remaining else constants.mtp_block_size_max;
            if (self.prefix_cache_enabled and update_session) {
                for (targets) |target| {
                    if (target > pi and target < prompt_len and target - pi < batch) batch = target - pi;
                }
            }
            tiger.assert(batch > 0);
            const chunk_start_ns: u64 = if (observe_prefill) tiger.clock_monotonic_ns() else 0;
            self.prepare_batch_inputs(prompt[pi .. pi + batch], current_position);
            self.run_forward(@intCast(batch), is_final_chunk);
            if (observe_prefill) {
                // The chunk is only finished once GPU1's final segment (and the
                // GPU0 copies feeding it) have completed. Syncing both streams
                // attributes every kernel and peer copy of this chunk to it,
                // instead of letting the host run ahead into the next chunk.
                tiger.assert_cuda(cuda.squid_cuda_set_device(0));
                tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.engines[0].stream));
                tiger.assert_cuda(cuda.squid_cuda_set_device(1));
                tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.engines[1].stream));
                const chunk_ns: u64 = tiger.clock_monotonic_ns() - chunk_start_ns;
                if (!self.report_prefill_chunk(batch, pi + batch, chunk_ns)) {
                    stats.prefill_ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - prefill_start_ns)) / 1_000_000.0;
                    stats.ttft_ms = stats.prefill_ms;
                    return stats;
                }
            }

            if (is_final_chunk) {
                tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(
                    @ptrCast(&first_tok),
                    @ptrCast(&self.engines[1].d_next_tokens[batch - 1]),
                    @sizeOf(i32),
                    self.engines[1].stream,
                ));
                tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.engines[1].stream));
            }
            pi += batch;
            current_position += @intCast(batch);
            if (self.prefix_cache_enabled and update_session) {
                for (targets, 0..) |target, slot| {
                    if (target > 0 and target == pi and target < prompt_len) self.save_prefix_checkpoint(slot, pi);
                }
            }
        }
        if (self.prefix_cache_enabled and update_session) {
            @memcpy(self.prefix_session_tokens[start_pos..prompt_len], prompt[start_pos..prompt_len]);
            self.prefix_session_len = prompt_len;
        }
        stats.prefill_ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - prefill_start_ns)) / 1_000_000.0;
        stats.ttft_ms = stats.prefill_ms;

        if (out_tokens.len > 0) out_tokens[0] = first_tok;
        stats.generated_tokens = 1;
        stats.last_token_id = first_tok;
        if (update_session) self.append_prefix_token(first_tok);
        if (on_token) |cb| {
            if (!cb(callback_context.?, first_tok)) return stats;
        }
        if (first_tok == constants.eos_token_id or stats.generated_tokens >= max_new_tokens) return stats;

        const decode_start_ns: u64 = tiger.clock_monotonic_ns();
        var first_step_ns: u64 = 0;
        var fed_tok: i32 = first_tok;
        while (stats.generated_tokens < max_new_tokens) {
            self.prepare_inputs(fed_tok, current_position);
            self.run_forward(1, true);

            var next_tok: i32 = 0;
            tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(
                @ptrCast(&next_tok),
                @ptrCast(&self.engines[1].d_next_tokens[0]),
                @sizeOf(i32),
                self.engines[1].stream,
            ));
            tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.engines[1].stream));
            if (first_step_ns == 0) first_step_ns = tiger.clock_monotonic_ns();

            fed_tok = next_tok;
            current_position += 1;
            if (out_tokens.len > 0) out_tokens[stats.generated_tokens] = next_tok;
            stats.generated_tokens += 1;
            stats.last_token_id = next_tok;
            if (update_session) self.append_prefix_token(next_tok);
            if (on_token) |cb| {
                if (!cb(callback_context.?, next_tok)) break;
            }
            if (next_tok == constants.eos_token_id) break;
        }
        stats.decode_ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - decode_start_ns)) / 1_000_000.0;
        // TTFT = prefill + the first decode step. When no decode step ran (EOS on
        // token 1, or max_tokens == 1) the first token's prefill is the whole cost.
        if (first_step_ns != 0) {
            stats.ttft_ms += @as(f64, @floatFromInt(first_step_ns - decode_start_ns)) / 1_000_000.0;
        }
        return stats;
    }

    /// Teacher-force `tokens` and record the top-k next-token distribution at
    /// `steps` consecutive positions. Every fed token comes from `tokens`, so two
    /// layouts score exactly the same sequence: no sampling, nothing to align.
    ///
    /// The LM-head kernel only materialises the full logits vector when
    /// inv_temp > 0 (`write_logits` in cuda/kernels_gemv.cu), so this uploads an
    /// effectively-greedy sampler config of its own. The sampled token is never
    /// used here; the config exists only to turn the logits write back on.
    pub fn capture_kld(
        self: *PP2Engine,
        tokens: []const i32,
        steps: u32,
        topk: u32,
        dst: []kld.Step,
        logits_host: []f32,
    ) usize {
        tiger.assert(self.initialized);
        tiger.assert(steps > 0 and steps <= kld.steps_max);
        tiger.assert(dst.len >= steps);
        tiger.assert(tokens.len >= steps + 1);
        tiger.assert(topk >= 1 and topk <= kld.topk_max);
        const vocab: u32 = constants.vocab_unpadded_count;
        tiger.assert(logits_host.len >= vocab);

        self.reset_context();

        const cfg_h: cuda.CSampleConfig = .{
            .inv_temp = 10_000.0,
            .top_p = 1.0,
            .top_k = 0,
            .pad = 0,
            .seed = 1,
        };
        tiger.assert_cuda(cuda.squid_cuda_set_device(1));
        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(
            @ptrCast(self.engines[1].d_sample_cfg),
            @ptrCast(&cfg_h),
            @sizeOf(cuda.CSampleConfig),
            self.engines[1].stream,
        ));
        tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.engines[1].stream));

        // Prefill everything before the window we score. The last prefill chunk
        // computes the LM head for its own rows (discarded) so the KV/ring state
        // matches what a normal generate would have at this position.
        const prefill_len: u32 = @intCast(tokens.len - steps);
        var pi: u32 = 0;
        while (pi < prefill_len) {
            const batch: u32 = @min(prefill_len - pi, constants.mtp_block_size_max);
            self.prepare_batch_inputs(tokens[pi .. pi + batch], @intCast(pi));
            self.run_forward(@intCast(batch), true);
            pi += batch;
        }

        var k: u32 = 0;
        while (k < steps) : (k += 1) {
            const position: u32 = prefill_len + k;
            self.prepare_inputs(tokens[position], @intCast(position));
            self.run_forward(1, true);
            tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(
                @ptrCast(logits_host.ptr),
                @ptrCast(self.engines[1].lm_logits),
                @as(usize, vocab) * @sizeOf(f32),
                self.engines[1].stream,
            ));
            tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.engines[1].stream));
            kld.computeStep(logits_host[0..vocab], k, position, topk, &dst[k]);
        }
        return steps;
    }

    /// Cold context for a fresh measurement: both devices' KV rings and positions
    /// are zeroed and the prefix-cache session is dropped. Weights, streams and
    /// captured graphs are untouched, so this is cheap enough to call in `bench`.
    pub fn reset_context(self: *PP2Engine) void {
        tiger.assert(self.initialized);
        self.engines[0].reset();
        self.engines[1].reset();
        self.invalidate_prefix_cache();
    }

    /// Bytes per device needed to snapshot the whole filled context at `tokens`
    /// (local recurrent state + global-KV prefix), for `saveContext` /
    /// `restoreContext`. This is host RAM, not VRAM, and equals exactly what
    /// `Engine.prefix_checkpoint_bytes` reports.
    pub fn snapshotBytes(self: *PP2Engine, tokens: u32) [2]usize {
        return .{
            self.engines[0].prefix_checkpoint_bytes(tokens),
            self.engines[1].prefix_checkpoint_bytes(tokens),
        };
    }

    /// Snapshot the context at `position` into host buffers. Uses the same
    /// save path as the server's cross-GPU prefix cache: local recurrent state
    /// plus the global-KV prefix, per device. No VRAM is allocated.
    pub fn saveContext(self: *PP2Engine, snapshot_gpu0: []u8, snapshot_gpu1: []u8, position: u32) void {
        tiger.assert(self.initialized and position > 0 and position <= self.context_tokens_max);
        tiger.assert(snapshot_gpu0.len >= self.engines[0].prefix_checkpoint_bytes(position));
        tiger.assert(snapshot_gpu1.len >= self.engines[1].prefix_checkpoint_bytes(position));
        self.engines[0].save_prefix_checkpoint(snapshot_gpu0, position);
        self.engines[1].save_prefix_checkpoint(snapshot_gpu1, position);
        var device: u32 = 0;
        while (device < pp2.device_count) : (device += 1) {
            tiger.assert_cuda(cuda.squid_cuda_set_device(@intCast(device)));
            tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.engines[device].stream));
        }
    }

    /// Restore a snapshot written by `saveContext` and put both position
    /// counters back at `position`, so the next forward starts exactly where
    /// the snapshot was taken. This is the branch point for recall queries:
    /// every query sees the same filled context and none of them inherit the
    /// previous query's tokens.
    pub fn restoreContext(self: *PP2Engine, snapshot_gpu0: []const u8, snapshot_gpu1: []const u8, position: u32) void {
        tiger.assert(self.initialized and position > 0 and position <= self.context_tokens_max);
        tiger.assert(snapshot_gpu0.len >= self.engines[0].prefix_checkpoint_bytes(position));
        tiger.assert(snapshot_gpu1.len >= self.engines[1].prefix_checkpoint_bytes(position));
        self.engines[0].restore_prefix_checkpoint(snapshot_gpu0, position);
        self.engines[1].restore_prefix_checkpoint(snapshot_gpu1, position);
        var device: u32 = 0;
        while (device < pp2.device_count) : (device += 1) {
            const eng = &self.engines[device];
            eng.current_position = @intCast(position);
            tiger.assert_cuda(cuda.squid_cuda_set_device(@intCast(device)));
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(eng.d_pos), @ptrCast(&eng.current_position), @sizeOf(i32), eng.stream));
            tiger.assert_cuda(cuda.squid_cuda_stream_sync(eng.stream));
        }
    }

    /// Per-visit KV-population diagnostics, GPU0's visits then GPU1's.
    /// `position` is the prompt length the caller filled to; the engine's own
    /// `current_position` field is not advanced by the generate loop, so it
    /// cannot be used for this.
    pub fn kvDiagnostics(self: *PP2Engine, out: []engine_mod.Engine.KvVisitDiagnostic, position: u32) u32 {
        var count: u32 = 0;
        var device: u32 = 0;
        while (device < pp2.device_count and count < out.len) : (device += 1) {
            count += self.engines[device].kvDiagnostics(out[count..], position);
        }
        return count;
    }

    /// Prefill `tokens` at `position` after restoring a context snapshot, then
    /// decode greedily up to `max_new_tokens_in`. The intentional difference
    /// from `generate_with_hint` is the missing `engines.reset()`: this is the
    /// only entry point that continues an existing KV context. Used by the
    /// `recall` verifier, never by serve/generate/bench.
    pub fn generate_from_snapshot(
        self: *PP2Engine,
        snapshot_gpu0: []const u8,
        snapshot_gpu1: []const u8,
        position: u32,
        tokens: []const i32,
        max_new_tokens_in: u32,
        out_tokens: []i32,
    ) engine_mod.GenerateStats {
        var stats: engine_mod.GenerateStats = .{ .prompt_tokens = @intCast(tokens.len) };
        tiger.assert(self.initialized and tokens.len > 0 and max_new_tokens_in > 0);
        tiger.assert(out_tokens.len > 0);
        const prompt_len: u32 = @intCast(tokens.len);
        if (position + prompt_len >= self.context_tokens_max) {
            tiger.print_stderr(
                "[pp2] ERROR snapshot_pos={d} + question_tokens={d} >= ctx={d}: the query cannot fit after the fill\n",
                .{ position, prompt_len, self.context_tokens_max },
            );
            stats.prompt_exceeds_context = true;
            return stats;
        }
        const prefill_start_ns: u64 = tiger.clock_monotonic_ns();
        self.restoreContext(snapshot_gpu0, snapshot_gpu1, position);

        const cfg_h: cuda.CSampleConfig = .{
            .inv_temp = if (self.sample_params.temperature > 0.0) 1.0 / self.sample_params.temperature else 0.0,
            .top_p = self.sample_params.top_p,
            .top_k = self.sample_params.top_k,
            .pad = 0,
            .seed = self.sample_params.seed,
        };
        tiger.assert_cuda(cuda.squid_cuda_set_device(1));
        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(
            @ptrCast(self.engines[1].d_sample_cfg),
            @ptrCast(&cfg_h),
            @sizeOf(cuda.CSampleConfig),
            self.engines[1].stream,
        ));

        var current_position: i32 = @intCast(position);
        var first_tok: i32 = 0;
        var pi: u32 = 0;
        while (pi < prompt_len) {
            const remaining: u32 = prompt_len - pi;
            const is_final_chunk: bool = remaining <= constants.mtp_block_size_max;
            const batch: u32 = if (is_final_chunk) remaining else constants.mtp_block_size_max;
            self.prepare_batch_inputs(tokens[pi .. pi + batch], current_position);
            self.run_forward(@intCast(batch), is_final_chunk);
            if (is_final_chunk) {
                tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(
                    @ptrCast(&first_tok),
                    @ptrCast(&self.engines[1].d_next_tokens[batch - 1]),
                    @sizeOf(i32),
                    self.engines[1].stream,
                ));
                tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.engines[1].stream));
            }
            pi += batch;
            current_position += @intCast(batch);
        }
        stats.prefill_ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - prefill_start_ns)) / 1_000_000.0;
        stats.ttft_ms = stats.prefill_ms;

        var max_new_tokens: u32 = max_new_tokens_in;
        const room: u32 = self.context_tokens_max - @as(u32, @intCast(current_position));
        if (max_new_tokens > room) max_new_tokens = room;
        if (max_new_tokens > out_tokens.len) max_new_tokens = @intCast(out_tokens.len);
        out_tokens[0] = first_tok;
        stats.generated_tokens = 1;
        stats.last_token_id = first_tok;
        if (first_tok == constants.eos_token_id or stats.generated_tokens >= max_new_tokens) return stats;

        const decode_start_ns: u64 = tiger.clock_monotonic_ns();
        var fed_tok: i32 = first_tok;
        while (stats.generated_tokens < max_new_tokens) {
            self.prepare_inputs(fed_tok, current_position);
            self.run_forward(1, true);
            var next_tok: i32 = 0;
            tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(
                @ptrCast(&next_tok),
                @ptrCast(&self.engines[1].d_next_tokens[0]),
                @sizeOf(i32),
                self.engines[1].stream,
            ));
            tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.engines[1].stream));
            fed_tok = next_tok;
            current_position += 1;
            out_tokens[stats.generated_tokens] = next_tok;
            stats.generated_tokens += 1;
            stats.last_token_id = next_tok;
            if (next_tok == constants.eos_token_id) break;
        }
        stats.decode_ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - decode_start_ns)) / 1_000_000.0;
        return stats;
    }

    /// Whole-device free/total bytes for one PP2 device, via cudaMemGetInfo.
    /// Returns the CUDA runtime status (0 == ok). Public so `longctx --pp2`
    /// can do a preflight headroom check before it fills anything.
    pub fn queryDeviceVram(self: *PP2Engine, device: u32, free_bytes: *u64, total_bytes: *u64) i32 {
        tiger.assert(self.initialized and device < pp2.device_count);
        tiger.assert_cuda(cuda.squid_cuda_set_device(@intCast(device)));
        var free: usize = 0;
        var total: usize = 0;
        const rc = cuda.squid_cuda_mem_get_info(&free, &total);
        if (rc == 0) {
            free_bytes.* = free;
            total_bytes.* = total;
        }
        return rc;
    }

    /// Sample both cards and hand the finished chunk to the observer. Returns
    /// false when the caller must stop: either the driver refused the VRAM
    /// query (recorded with chunk + device in the prefill_abort_* fields) or
    /// the observer itself asked to abort. Never panics on those paths.
    fn report_prefill_chunk(self: *PP2Engine, tokens: u32, cumulative: u32, chunk_ns: u64) bool {
        const observer = self.prefill_observer orelse return true;
        var used: [2]u64 = .{ 0, 0 };
        var total: [2]u64 = .{ 0, 0 };
        var device: u32 = 0;
        while (device < pp2.device_count) : (device += 1) {
            var free_bytes: u64 = 0;
            const rc = self.queryDeviceVram(device, &free_bytes, &total[device]);
            if (rc != 0) {
                self.prefill_aborted = true;
                self.prefill_abort_chunk = self.prefill_chunks;
                self.prefill_abort_device = device;
                self.prefill_abort_rc = rc;
                tiger.print_stderr(
                    "[pp2] VRAM query failed while sampling prefill chunk={d} gpu={d} rc={d}; aborting the fill at that chunk\n",
                    .{ self.prefill_chunks, device, rc },
                );
                return false;
            }
            used[device] = total[device] - free_bytes;
        }
        const sample: PrefillChunkSample = .{
            .index = self.prefill_chunks,
            .tokens = tokens,
            .cumulative = cumulative,
            .chunk_ms = @as(f64, @floatFromInt(chunk_ns)) / 1_000_000.0,
            .used_bytes = used,
            .total_bytes = total,
            .path = if (tokens <= constants.mtp_block_size_max) .per_eight else .batched,
        };
        self.prefill_chunks += 1;
        if (observer.on_chunk) |on_chunk| {
            if (!on_chunk(observer.context, sample)) {
                self.prefill_aborted = true;
                self.prefill_abort_chunk = sample.index;
                self.prefill_abort_device = 0;
                self.prefill_abort_rc = 0;
                return false;
            }
        }
        return true;
    }

    fn prepare_inputs(self: *PP2Engine, token: i32, position: i32) void {
        self.h_token = token;
        self.h_pos = position;

        var device: u32 = 0;
        while (device < pp2.device_count) : (device += 1) {
            const eng = &self.engines[device];
            tiger.assert_cuda(cuda.squid_cuda_set_device(@intCast(device)));
            // Back-pressure: no forward-N work (H2D, kernels, peer copies) may
            // start before GPU1 finished the previous forward's final segment.
            tiger.assert_cuda(cuda.squid_cuda_stream_wait_event(eng.stream, self.release_event));
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(
                @ptrCast(&eng.d_tokens[0]),
                @ptrCast(&self.h_token),
                @sizeOf(i32),
                eng.stream,
            ));
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(
                @ptrCast(eng.d_pos),
                @ptrCast(&self.h_pos),
                @sizeOf(i32),
                eng.stream,
            ));
        }
    }

    fn prepare_batch_inputs(self: *PP2Engine, tokens: []const i32, position: i32) void {
        tiger.assert(tokens.len > 0 and tokens.len <= constants.mtp_block_size_max);
        self.h_pos = position;

        var device: u32 = 0;
        while (device < pp2.device_count) : (device += 1) {
            const eng = &self.engines[device];
            tiger.assert_cuda(cuda.squid_cuda_set_device(@intCast(device)));
            // Back-pressure: no forward-N work (H2D, kernels, peer copies) may
            // start before GPU1 finished the previous forward's final segment.
            tiger.assert_cuda(cuda.squid_cuda_stream_wait_event(eng.stream, self.release_event));
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(
                @ptrCast(&eng.d_tokens[0]),
                @ptrCast(tokens.ptr),
                tokens.len * @sizeOf(i32),
                eng.stream,
            ));
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(
                @ptrCast(eng.d_pos),
                @ptrCast(&self.h_pos),
                @sizeOf(i32),
                eng.stream,
            ));
        }
    }

    fn run_forward(self: *PP2Engine, batch_size: i32, compute_lm_head: bool) void {
        const ranges = pp2.segment_ranges(&self.engines[0].schedule);
        // Feed the drafter on every forward once it is enabled. This has to be
        // decoupled from the LM head: PP2 prefills in <=8-token chunks and only
        // the final chunk carries the LM head, so tying the commit to it leaves
        // the drafter's ctx ring holding one row per prefill (audit a1-mtp Q3.3).
        const mtp: bool = self.num_drafts > 0 and self.engines[1].drafter_ready();
        var ri: usize = 0;
        while (ri < ranges.len) : (ri += 1) {
            const range = ranges.items[ri];
            const eng = &self.engines[range.device];
            tiger.assert_cuda(cuda.squid_cuda_set_device(@intCast(eng.device_id)));
            const is_last_range: bool = (ri + 1 == ranges.len);

            // The reverse 6/12/6 middle segment is entirely device-local and
            // has fixed B=1 decode shapes. Replay it as one graph; prefill
            // batches still use the ordinary per-visit path.
            //
            // Never take this branch while MTP is on: the captured graph was
            // recorded with capture_taps=false, so its 36 visits would neither
            // write taps 1/2 nor arm the drafter (re-capturing per verify width
            // is audit a1-mtp C5, not done yet).
            const graph_segment = self.use_graphs and batch_size == 1 and
                !mtp and
                pp2.getLayout() == .middle12_reverse and
                range.device == 0 and range.begin == 6 and range.end == 42;
            if (graph_segment) {
                eng.ensure_segment_graph(range.begin, range.end, false);
                eng.launch_segment_graph();
            } else {
                // Every segment captures its own taps (visit 5 on GPU1, visits
                // 23/41 on GPU0); only the last segment runs the commit, because
                // that is the one holding tap 3 and the drafter's buffers.
                _ = eng.record_segment(
                    batch_size,
                    range.begin,
                    range.end,
                    mtp,
                    mtp and is_last_range,
                    compute_lm_head and is_last_range,
                );
            }

            if (!is_last_range) {
                const next_range = ranges.items[ri + 1];
                self.transfer_state(
                    eng,
                    &self.engines[next_range.device],
                    batch_size,
                    next_range.begin,
                    ri,
                );
            }
        }

        // Back-pressure signal: GPU1's final segment has now been enqueued;
        // the next forward's work on both streams waits on this record before
        // overwriting any buffers this segment still reads.
        tiger.assert_cuda(cuda.squid_cuda_set_device(1));
        tiger.assert_cuda(cuda.squid_cuda_event_record(self.release_event, self.engines[1].stream));
    }

    fn transfer_state(
        self: *PP2Engine,
        src: *engine_mod.Engine,
        dst: *engine_mod.Engine,
        batch_size: i32,
        next_begin: u32,
        transition_index: usize,
    ) void {
        tiger.assert(transition_index < self.transition_count);
        const batch: usize = @intCast(batch_size);
        const state_bytes: usize = batch * constants.hidden_dim * 4;
        const half_bytes: usize = batch * constants.hidden_dim * 2;
        const block_bytes: usize = batch * 4 * constants.hidden_dim * 4;
        // Only meaningful when the receiving engine can actually be fed; a
        // drafter-less GPU1 must not be sent tap rows it will never read.
        const mtp: bool = self.num_drafts > 0 and dst.drafter_ready();

        const event: ?*anyopaque = self.transition_events[transition_index];
        // Peer copies ride the SOURCE stream, ordered after the segment-end
        // fused kernel. The source's next forward is enqueued behind them on
        // the same stream, so it can never overwrite these buffers before the
        // copies read them. (Copies previously rode the destination stream and
        // raced the source's next-forward kernels; only forced per-transition
        // syncs hid it.)
        tiger.assert_cuda(cuda.squid_cuda_set_device(@intCast(src.device_id)));
        const dst_device: i32 = @intCast(dst.device_id);
        const src_device: i32 = @intCast(src.device_id);
        const stream = src.stream;
        self.peer_copy(dst.hidden, src.hidden, state_bytes, dst_device, src_device, stream);

        // Cross-pass controller state rides every GPU0 -> GPU1 transition:
        // begins 24/36 consume it immediately; begin 12 ignores stale values.
        if (src_device == 0) {
            self.peer_copy(dst.saved, src.saved, state_bytes, dst_device, src_device, stream);
            self.peer_copy(dst.prior_last, src.prior_last, state_bytes, dst_device, src_device, stream);
        }
        // MTP taps, and the only transfer path for them.
        //
        // Where each of the four taps is produced:
        //   tap 0 — visit 5 (physical layer 5, GPU1): engine.zig:2259-2261,
        //           pre_tap_out of squid_launch_mega_mlp_post_next_depth_norm
        //           runs inside segment 0, i.e. already on GPU1.
        //   tap 1 — visit 23 (physical layer 11, GPU0): engine.zig:2262-2263.
        //   tap 2 — visit 41 (physical layer 17, GPU0): engine.zig:2264-2265.
        //   tap 3 — post-final_norm end of model, GPU1: engine.zig:2721.
        // Both GPU0 taps are written before visit 42 begins, so they ride the
        // existing GPU0->GPU1 transition that is already event-ordered after
        // this segment: ONE contiguous copy of taps[1..2] (2*B*HIDDEN*4 bytes
        // = 36,864 B at B=2, 147,456 B at B=8), no second transfer path and no
        // extra synchronisation. Source and destination share the
        // [4, B, HIDDEN] layout, so this lands straight into dst.taps + 1 row.
        if (mtp and src_device == 0 and next_begin == 42) {
            self.peer_copy(
                dst.taps + batch * constants.hidden_dim,
                src.taps + batch * constants.hidden_dim,
                2 * state_bytes,
                dst_device,
                src_device,
                stream,
            );
        }
        self.peer_copy(dst.blocks, src.blocks, block_bytes, dst_device, src_device, stream);
        self.peer_copy(dst.residual, src.residual, state_bytes, dst_device, src_device, stream);

        // Boundary depth-norm outputs from the source device's segment-end
        // fused kernel. Segment begins 6/12/42 consume attn_in; begins 24/36
        // consume mlp_in. Partial rides along for the block-start attention
        // post.
        if (next_begin == 6 or next_begin == 12 or next_begin == 42) {
            self.peer_copy(dst.attn_in[0], src.attn_in[0], state_bytes, dst_device, src_device, stream);
            self.peer_copy(dst.attn_in_h[0], src.attn_in_h[0], half_bytes, dst_device, src_device, stream);
            self.peer_copy(dst.partial, src.partial, state_bytes, dst_device, src_device, stream);
        } else if (next_begin == 24 or next_begin == 36) {
            self.peer_copy(dst.mlp_in, src.mlp_in, state_bytes, dst_device, src_device, stream);
            self.peer_copy(dst.partial, src.partial, state_bytes, dst_device, src_device, stream);
        }

        // Signal the destination only after every copy is enqueued on the
        // source stream; the destination segment then starts post-copy.
        tiger.assert_cuda(cuda.squid_cuda_event_record(event, stream));
        tiger.assert_cuda(cuda.squid_cuda_set_device(@intCast(dst.device_id)));
        tiger.assert_cuda(cuda.squid_cuda_stream_wait_event(dst.stream, event));
    }

    fn peer_copy(
        self: *PP2Engine,
        dst: anytype,
        src: anytype,
        bytes: usize,
        dst_device: i32,
        src_device: i32,
        stream: ?*anyopaque,
    ) void {
        _ = self;
        tiger.assert_cuda(cuda.squid_cuda_memcpy_peer_async(
            @ptrCast(dst),
            dst_device,
            @ptrCast(src),
            src_device,
            bytes,
            stream,
        ));
    }
};

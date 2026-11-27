// Two-device pipeline-parallel Inkling-2-Mini engine.
//
// Two ownership layouts are supported (see pp2.zig):
//   split_12_12:      GPU0 layers 0..11, GPU1 12..23 (six segments)
//   middle12_reverse: GPU0 6..17, GPU1 0..5 and 18..23 (three segments)
//
// Every visit's KV cache and short-convolution rings stay on the device that
// executes that visit. Only small recurrent activation state crosses PCIe at
// the ownership transitions. In the reverse layout the whole 36-visit repeated
// block is GPU0-local and can be replayed as one CUDA graph. MTP is
// intentionally disabled in this prototype.

const constants = @import("constants.zig");
const cuda = @import("cuda.zig");
const engine_mod = @import("engine.zig");
const pp2 = @import("pp2.zig");
const prefix_policy = @import("prefix_policy.zig");
const std = @import("std");
const tiger = @import("tiger.zig");
const weights_mod = @import("weights.zig");

const transition_event_count: usize = 5;
const pp2_prefill_batch_max: u32 = 2048;
/// Verified-correct ceiling for the batched prefill path (see docs/PREFILL-FINDING.md).
const pp2_prefill_batched_max_prompt: u32 = 8192;
const prefix_checkpoint_count: usize = prefix_policy.checkpoint_slots;
const prefix_idle_ns: u64 = prefix_policy.cache_idle_ns;

/// Bytes one batched-prefill segment boundary moves: p_hidden + p_residual
/// (hidden_dim f32 rows) plus the 4-plane depth-attention block history.
pub fn prefill_boundary_bytes(batch_size: u32) usize {
    const batch: usize = batch_size;
    return 2 * batch * constants.hidden_dim * 4 + batch * 4 * constants.hidden_dim * 4;
}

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
    sample_params: engine_mod.SampleParams = .{},
    initialized: bool = false,
    h_pos: i32 = 0,
    h_token: i32 = 0,

    prefix_cache_enabled: bool = false,
    prefix_session_tokens: []i32 = &.{},
    prefix_session_len: u32 = 0,
    prefix_last_used_ns: u64 = 0,
    prefix_checkpoints: [prefix_checkpoint_count]PP2PrefixCheckpoint = @splat(.{}),

    pub fn init(
        self: *PP2Engine,
        model_directory: []const u8,
        quant_mode: constants.QuantMode,
        context_tokens_max: u32,
        kv_format: constants.KVFormat,
        embed_on_host: bool,
        use_graphs: bool,
    ) bool {
        tiger.assert(context_tokens_max >= 64);
        tiger.assert(quant_mode == .nvfp4);
        self.context_tokens_max = context_tokens_max;
        self.kv_format = kv_format;
        self.use_graphs = use_graphs;

        var device: u32 = 0;
        while (device < pp2.device_count) : (device += 1) {
            tiger.assert_cuda(cuda.squid_cuda_set_device(@intCast(device)));
            if (!self.weights[device].load(model_directory, quant_mode, false, embed_on_host, "", device)) {
                tiger.print_stderr("[pp2] Failed to load weights on GPU{d}\n", .{device});
                return false;
            }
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

        var warm_device: u32 = 0;
        while (warm_device < pp2.device_count) : (warm_device += 1) {
            self.engines[warm_device].warmup_prefill_cublas();
        }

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
            "[pp2] devices=0,1 layout={s} ctx={d} kv={s} mtp=off graphs={s}\n",
            .{ pp2.getLayout().name(), context_tokens_max, kv_format.name(), if (use_graphs) "on" else "off" },
        );
        return true;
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
        return self.generate_with_hint(prompt, 0, max_new_tokens_in, 0, out_tokens, on_token, callback_context);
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
        _ = num_drafts_in;
        var stats: engine_mod.GenerateStats = .{ .prompt_tokens = @intCast(prompt.len) };
        tiger.assert(self.initialized);
        if (prompt.len == 0 or max_new_tokens_in == 0) return stats;
        if (prompt.len >= self.context_tokens_max) return stats;

        var max_new_tokens: u32 = max_new_tokens_in;
        const room: u32 = self.context_tokens_max - @as(u32, @intCast(prompt.len));
        if (max_new_tokens > room) max_new_tokens = room;
        if (out_tokens.len > 0 and max_new_tokens > out_tokens.len) max_new_tokens = @intCast(out_tokens.len);

        const prompt_len: u32 = @intCast(prompt.len);
        var current_position: i32 = 0;
        var start_pos: u32 = 0;
        var update_session = true;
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

            // Fast Tensor Core / multi-token MoE prefill across both owners.
            // Leave at least one token for the exact LM-head chunk.
            if (tiger.getenv("SQUID_NO_TC_PREFILL") == null and remaining > 32) {
                var chunk: u32 = @min(pp2_prefill_batch_max, (remaining - 1) & ~@as(u32, 7));
                // DIAGNOSTIC 2: an 8-token retreat did NOT fix it (chunk 752 fails at n=768 yet
                // passes at n=760), so the defect is not the remainder residue. This variant forces
                // every batched chunk to be a whole number of 256-token groups - the only shape in
                // which the TM=128 tiling is unambiguously exercised - and pushes everything else
                // through the exact per-8 path. Correctness probe first; speed is secondary.
                chunk &= ~@as(u32, 255);
                if (chunk < 256) chunk = 0;
                // SAFETY GATE: batched prefill is verified correct only up to 8,192 prompt
                // tokens. Above that a second, unresolved defect corrupts the context (at 65,536
                // it repeats one token forever). Until that is fixed, long prompts take the exact
                // per-8 path: slow, but correct. A wrong answer is worse than a slow one.
                if (prompt_len > pp2_prefill_batched_max_prompt) chunk = 0;
                if (self.prefix_cache_enabled and update_session) {
                    for (targets) |target| {
                        if (target > pi and target < prompt_len and target - pi < chunk) {
                            const until_target = target - pi;
                            chunk = if (until_target >= 32 and until_target % 8 == 0) until_target else 0;
                        }
                    }
                }
                if (chunk >= 32) {
                    self.run_prefill_chunk_batched(prompt[pi .. pi + chunk], current_position, chunk);
                    pi += chunk;
                    current_position += @intCast(chunk);
                    if (self.prefix_cache_enabled and update_session) {
                        for (targets, 0..) |target, slot| {
                            if (target > 0 and target == pi and target < prompt_len) self.save_prefix_checkpoint(slot, pi);
                        }
                    }
                    continue;
                }
            }

            const is_final_chunk: bool = remaining <= constants.mtp_block_size_max;
            var batch: u32 = if (is_final_chunk) remaining else constants.mtp_block_size_max;
            if (self.prefix_cache_enabled and update_session) {
                for (targets) |target| {
                    if (target > pi and target < prompt_len and target - pi < batch) batch = target - pi;
                }
            }
            tiger.assert(batch > 0);
            self.prepare_batch_inputs(prompt[pi .. pi + batch], current_position);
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

        if (out_tokens.len > 0) out_tokens[0] = first_tok;
        stats.generated_tokens = 1;
        stats.last_token_id = first_tok;
        if (update_session) self.append_prefix_token(first_tok);
        if (on_token) |cb| {
            if (!cb(callback_context.?, first_tok)) return stats;
        }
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
        return stats;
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
        var ri: usize = 0;
        while (ri < ranges.len) : (ri += 1) {
            const range = ranges.items[ri];
            const eng = &self.engines[range.device];
            tiger.assert_cuda(cuda.squid_cuda_set_device(@intCast(eng.device_id)));
            const is_last_range: bool = (ri + 1 == ranges.len);

            // The reverse 6/12/6 middle segment is entirely device-local and
            // has fixed B=1 decode shapes. Replay it as one graph; prefill
            // batches still use the ordinary per-visit path.
            const graph_segment = self.use_graphs and batch_size == 1 and
                pp2.getLayout() == .middle12_reverse and
                range.device == 0 and range.begin == 6 and range.end == 42;
            if (graph_segment) {
                eng.ensure_segment_graph(range.begin, range.end);
                eng.launch_segment_graph();
            } else {
                _ = eng.record_segment(
                    batch_size,
                    range.begin,
                    range.end,
                    false,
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

    fn run_prefill_chunk_batched(
        self: *PP2Engine,
        prompt_chunk: []const i32,
        position: i32,
        batch_size: u32,
    ) void {
        tiger.assert(prompt_chunk.len >= batch_size and batch_size >= 32 and batch_size <= pp2_prefill_batch_max);
        tiger.assert(batch_size % 8 == 0);
        const ranges = pp2.segment_ranges(&self.engines[0].schedule);

        var device: u32 = 0;
        while (device < pp2.device_count) : (device += 1) {
            tiger.assert_cuda(cuda.squid_cuda_set_device(@intCast(device)));
            tiger.assert_cuda(cuda.squid_cuda_stream_wait_event(self.engines[device].stream, self.release_event));
        }

        var ri: usize = 0;
        while (ri < ranges.len) : (ri += 1) {
            const range = ranges.items[ri];
            const eng = &self.engines[range.device];
            tiger.assert_cuda(cuda.squid_cuda_set_device(@intCast(eng.device_id)));
            eng.current_position = position;
            eng.prefill_chunk_batched_segment(
                prompt_chunk,
                0,
                batch_size,
                false,
                range.begin,
                range.end,
            );

            if (ri + 1 < ranges.len) {
                const next_range = ranges.items[ri + 1];
                self.transfer_prefill_state(
                    eng,
                    &self.engines[next_range.device],
                    batch_size,
                    ri,
                );
            }
        }

        if (tiger.getenv("SQUID_PP2_XFER_LOG") != null) {
            const per_boundary = prefill_boundary_bytes(batch_size);
            const boundaries = ranges.len - 1;
            std.debug.print("[pp2-xfer] chunk={d} boundaries={d} per_boundary={d}B per_chunk={d}B (hidden+blocks+residual)\n", .{ batch_size, boundaries, per_boundary, per_boundary * boundaries });
        }

        // Final segment is on GPU1. Gate the next chunk / decode pass until it
        // has finished reading the shared prefill buffers.
        tiger.assert_cuda(cuda.squid_cuda_set_device(1));
        tiger.assert_cuda(cuda.squid_cuda_event_record(self.release_event, self.engines[1].stream));
    }

    fn transfer_prefill_state(
        self: *PP2Engine,
        src: *engine_mod.Engine,
        dst: *engine_mod.Engine,
        batch_size: u32,
        transition_index: usize,
    ) void {
        tiger.assert(transition_index < self.transition_count);
        const batch: usize = @intCast(batch_size);
        const state_bytes: usize = batch * constants.hidden_dim * 4;
        const block_bytes: usize = batch * 4 * constants.hidden_dim * 4;

        const event: ?*anyopaque = self.transition_events[transition_index];
        tiger.assert_cuda(cuda.squid_cuda_set_device(@intCast(src.device_id)));
        const dst_device: i32 = @intCast(dst.device_id);
        const src_device: i32 = @intCast(src.device_id);
        const stream = src.stream;

        // The source closed the pending MLP post at its segment end, so the
        // consumer only needs the recurrent prefill state that its own entry
        // depth-norm and attention post read: the residual stream (`p_hidden`
        // already carries the closed post) and the depth-attention block
        // history. `p_residual` is the addend of the next visit's attention
        // post. Nothing else is device-crossing:
        //   * p_moe_slot_out  - consumed by the post, which no longer runs here
        //   * p_saved / p_prior_last - derived on-device at the loop re-entry
        //     (visit 18: extract_block(p_blocks) + rmsnorm(p_hidden))
        //   * conv rings / mlp_sconv_w - per-visit, always on the owning device
        self.peer_copy(dst.p_hidden, src.p_hidden, state_bytes, dst_device, src_device, stream);
        self.peer_copy(dst.p_residual, src.p_residual, state_bytes, dst_device, src_device, stream);
        self.peer_copy(dst.p_blocks, src.p_blocks, block_bytes, dst_device, src_device, stream);

        tiger.assert_cuda(cuda.squid_cuda_event_record(event, stream));
        tiger.assert_cuda(cuda.squid_cuda_set_device(@intCast(dst.device_id)));
        tiger.assert_cuda(cuda.squid_cuda_stream_wait_event(dst.stream, event));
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
        const rc = cuda.squid_cuda_memcpy_peer_async(
            @ptrCast(dst),
            dst_device,
            @ptrCast(src),
            src_device,
            bytes,
            stream,
        );
        if (rc != 0) {
            std.debug.print("peer_copy failed rc={d} dst_dev={d} src_dev={d} bytes={d}\n", .{ rc, dst_device, src_device, bytes });
        }
        tiger.assert_cuda(rc);
    }
};

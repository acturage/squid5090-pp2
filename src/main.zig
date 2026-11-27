// squid5090-zig — TigerStyle Zig + Blackwell sm_120a CUDA Inference Engine & OpenAI Server.
// Zero dynamic allocations post-init(), single-arena VRAM weights & runtime, always-on assertions.

const std = @import("std");
const constants = @import("constants.zig");
const cuda = @import("cuda.zig");
const engine_mod = @import("engine.zig");
const kld = @import("kld.zig");
const pp2 = @import("pp2.zig");
const pp2_engine_mod = @import("pp2_engine.zig");
const server_mod = @import("server.zig");
const tiger = @import("tiger.zig");
const tokenizer_mod = @import("tokenizer.zig");
const weights_mod = @import("weights.zig");

const bench_runs_max: usize = 64;
const cli_tokens_max: usize = 1_048_576;
/// Hard ceiling for a `--tokens-file` payload. A full 1M-token CSV is ~8 MiB, so
/// this only stops absurd inputs; the buffer itself is sized from the file.
const tokens_file_bytes_max: usize = 64 * 1024 * 1024;

// --- longctx --pp2: per-chunk fill telemetry -------------------------------
//
// PP2 has no synthetic "decode at position N" benchmark: what a long-context
// fill costs depends on the accumulated KV, so the only meaningful measurement
// is a real prefill of the token stream. `longctx --pp2` therefore drives the
// production prefill loop (PP2Engine.generate_with_hint with max_new_tokens=1,
// which stops after the first token) and reports every chunk through this
// observer. The observer only logs; it never touches the prefill kernels.

const longctx_mib_bytes: u64 = 1024 * 1024;
/// Refuse to start a fill when a card has less than this free at chunk 0: the
/// per-device arenas are one cudaMalloc at init, so a fill that starts with no
/// headroom is the run that dies inside the driver instead of at a chunk line.
const longctx_min_free_bytes: u64 = 32 * 1024 * 1024;

const LongctxPp2State = struct {
    chunks: u32 = 0,
    cumulative: u32 = 0,
    total_ms: f64 = 0.0,
    first_tok_s: f64 = 0.0,
    last_tok_s: f64 = 0.0,
    chunk_tokens_min: u32 = std.math.maxInt(u32),
    chunk_tokens_max: u32 = 0,
    /// bit 0: per-8 chunk observed, bit 1: batched chunk observed.
    path_mask: u8 = 0,
    peak_used_bytes: [2]u64 = .{ 0, 0 },
    total_bytes: [2]u64 = .{ 0, 0 },
    /// longctx prints every chunk; recall prints a progress line every 4096.
    print_chunks: bool = true,
};

fn longctxMib(bytes: u64) u64 {
    return bytes / longctx_mib_bytes;
}

fn longctxPp2OnChunk(raw_context: ?*anyopaque, sample: pp2_engine_mod.PrefillChunkSample) bool {
    const state: *LongctxPp2State = @ptrCast(@alignCast(raw_context.?));
    const tok_s: f64 = if (sample.chunk_ms > 0.0)
        (@as(f64, @floatFromInt(sample.tokens)) * 1000.0) / sample.chunk_ms
    else
        0.0;

    if (state.chunks == 0) state.first_tok_s = tok_s;
    state.last_tok_s = tok_s;
    state.chunks += 1;
    state.cumulative = sample.cumulative;
    state.total_ms += sample.chunk_ms;
    state.chunk_tokens_min = @min(state.chunk_tokens_min, sample.tokens);
    state.chunk_tokens_max = @max(state.chunk_tokens_max, sample.tokens);
    switch (sample.path) {
        .per_eight => state.path_mask |= 1,
        .batched => state.path_mask |= 2,
    }
    var device: u32 = 0;
    while (device < 2) : (device += 1) {
        state.peak_used_bytes[device] = @max(state.peak_used_bytes[device], sample.used_bytes[device]);
        state.total_bytes[device] = sample.total_bytes[device];
    }

    if (!state.print_chunks) {
        if (sample.index % 4096 == 0) {
            tiger.print_stdout("[recall] fill progress chunk={d} tokens={d}\n", .{ sample.index, sample.cumulative });
        }
        return true;
    }
    tiger.print_stdout(
        "[longctx] chunk={d} tokens={d} cumulative={d} chunk_ms={d:.3} chunk_tok_s={d:.1} vram_gpu0={d}MiB vram_gpu1={d}MiB path={s}\n",
        .{
            sample.index,
            sample.tokens,
            sample.cumulative,
            sample.chunk_ms,
            tok_s,
            longctxMib(sample.used_bytes[0]),
            longctxMib(sample.used_bytes[1]),
            pp2_engine_mod.prefillPathName(sample.path),
        },
    );
    // Machine-readable twin of the line above, same run, always on.
    tiger.print_stdout(
        "{{\"chunk\":{d},\"tokens\":{d},\"cumulative\":{d},\"ms\":{d:.3},\"tok_s\":{d:.2},\"vram_mib\":[{d},{d}],\"path\":\"{s}\"}}\n",
        .{
            sample.index,
            sample.tokens,
            sample.cumulative,
            sample.chunk_ms,
            tok_s,
            longctxMib(sample.used_bytes[0]),
            longctxMib(sample.used_bytes[1]),
            pp2_engine_mod.prefillPathName(sample.path),
        },
    );
    return true;
}

/// Deterministic filler for a synthetic fill. Ids stay well inside the padded
/// vocabulary (200,058), so the tokenizer is not needed and every id is legal;
/// the cycle of 997 keeps the MoE routing from collapsing to one expert.
fn longctxFillSynthetic(ids: []i32, count: usize) void {
    tiger.assert(count <= ids.len);
    for (ids[0..count], 0..) |*id, i| {
        id.* = 1000 + @as(i32, @intCast(i % 997));
    }
}

fn longctxPathName(mask: u8) []const u8 {
    return switch (mask) {
        1 => "per-8",
        2 => "batched",
        3 => "mixed",
        else => "none",
    };
}

// --- recall: planted-marker retrieval verification -------------------------

const recall_depths_max: usize = 16;
const recall_marker_tokens_max: usize = 24;
const recall_question_tokens_max: usize = 96;
const recall_answer_bytes_max: usize = 512;
const recall_margin_tokens: u32 = 2048;

const RecallMarker = struct {
    target_depth: u32 = 0,
    realised_depth: u32 = 0,
    hex: [8]u8 = .{ '0', '0', '0', '0', '0', '0', '0', '0' },
    marker_ids: [recall_marker_tokens_max]i32 = @splat(0),
    marker_len: u32 = 0,
    question_ids: [recall_question_tokens_max]i32 = @splat(0),
    question_len: u32 = 0,
    hit: bool = false,
    answer_bytes: [recall_answer_bytes_max]u8 = undefined,
    answer_len: usize = 0,
};

fn recallHex8(value: u32) [8]u8 {
    const digits = "0123456789abcdef";
    var out: [8]u8 = undefined;
    var v: u32 = value;
    var i: usize = 8;
    while (i > 0) {
        i -= 1;
        out[i] = digits[v & 0xf];
        v >>= 4;
    }
    return out;
}

/// `--depths 1024,65536,...` -> sorted, de-duplicated ascending list.
fn recallParseDepths(text: []const u8, out: []u32) usize {
    var count: usize = 0;
    var it = std.mem.splitScalar(u8, text, ',');
    while (it.next()) |piece_raw| {
        const piece = std.mem.trim(u8, piece_raw, " \t");
        if (piece.len == 0) continue;
        const value = std.fmt.parseInt(u32, piece, 10) catch return 0;
        if (value == 0) return 0;
        if (count >= out.len) return 0;
        out[count] = value;
        count += 1;
    }
    // insertion sort + de-dupe
    var i: usize = 1;
    while (i < count) : (i += 1) {
        const v = out[i];
        var j: usize = i;
        while (j > 0 and out[j - 1] > v) : (j -= 1) out[j] = out[j - 1];
        out[j] = v;
    }
    var w: usize = 1;
    var r: usize = 1;
    while (r < count) : (r += 1) {
        if (out[r] != out[w - 1]) {
            out[w] = out[r];
            w += 1;
        }
    }
    return if (count == 0) 0 else w;
}

/// First index of `needle` in `haystack`, or null.
fn recallFindIds(haystack: []const i32, needle: []const i32) ?u32 {
    if (needle.len == 0 or haystack.len < needle.len) return null;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (haystack[i] == needle[0] and std.mem.eql(i32, haystack[i .. i + needle.len], needle)) {
            return @intCast(i);
        }
    }
    return null;
}

fn recallSanitise(dst: []u8, src: []const u8) []const u8 {
    var n: usize = 0;
    for (src) |byte| {
        if (n >= dst.len) break;
        dst[n] = if (byte >= 0x20 and byte < 0x7f and byte != '"' and byte != '\\') byte else '.';
        n += 1;
    }
    return dst[0..n];
}

fn recallDecodeAnswer(tok: *const tokenizer_mod.Tokenizer, ids: []const i32, out: []u8) usize {
    var n: usize = 0;
    for (ids) |id| {
        const bytes = tok.decode_token_bytes(id, true);
        for (bytes) |byte| {
            if (n >= out.len) return n;
            out[n] = byte;
            n += 1;
        }
    }
    return n;
}



pub fn main(init: std.process.Init.Minimal) u8 {
    const argv = init.args.vector;
    if (argv.len < 3) {
        print_usage();
        return 1;
    }

    const command = std.mem.span(argv[1]);
    const model_directory = std.mem.span(argv[2]);

    var tokens_csv: []const u8 = "1,2,3";
    var tokens_file: []const u8 = "";
    var prompt_text: []const u8 = "";
    var mode_str: []const u8 = if (std.mem.eql(u8, command, "serve")) "nvfp4" else "exact";
    var kv_str: []const u8 = "auto";
    var host: []const u8 = "0.0.0.0";
    var model_name: []const u8 = "inkling-2-mini";
    var model_name_explicit: bool = false;
    var ablation_path: []const u8 = "";
    var effort: []const u8 = "none";
    var api_key: []const u8 = "";
    var kld_out: []const u8 = "";
    var kld_ref: []const u8 = "";
    var kld_steps: u32 = 32;
    var kld_topk: u32 = 32;
    var recall_depths: []const u8 = "";
    var recall_markers_out: []const u8 = "recall-markers.jsonl";
    var recall_refill: bool = false;
    if (tiger.getenv("SQUID_API_KEY")) |env_key| api_key = std.mem.span(env_key);

    var port: u16 = 8000;
    var mtp: u32 = if (std.mem.eql(u8, command, "serve")) 7 else 0;
    var spec_threshold: f32 = 0.80;
    var temperature: f32 = if (std.mem.eql(u8, command, "serve")) 1.0 else 0.0;
    var top_p: f32 = 0.95;
    var top_k: i32 = 0;
    var seed: u64 = 0;
    var max_tokens: u32 = 128;
    var runs: u32 = 6;
    var ctx: u32 = if (std.mem.eql(u8, command, "serve")) 65536 else 8192;
    var use_graphs: bool = true;
    var use_prompt_lookup: bool = true;
    var pp2_enabled: bool = false;
    var pp2_layout: pp2.Layout = .split_12_12;
    var embed_on_host: bool = false;
    var raw_prompt: bool = false;
    var raw_thinking: bool = false;
    var keep_history_thinking: bool = false;
    var has_tokens_arg: bool = false;

    var arg_i: usize = 3;
    while (arg_i < argv.len) : (arg_i += 1) {
        const arg = std.mem.span(argv[arg_i]);
        if (std.mem.eql(u8, arg, "--tokens") and arg_i + 1 < argv.len) {
            arg_i += 1;
            tokens_csv = std.mem.span(argv[arg_i]);
            has_tokens_arg = true;
        } else if (std.mem.eql(u8, arg, "--tokens-file") and arg_i + 1 < argv.len) {
            arg_i += 1;
            tokens_file = std.mem.span(argv[arg_i]);
            has_tokens_arg = true;
        } else if (std.mem.eql(u8, arg, "--prompt") and arg_i + 1 < argv.len) {
            arg_i += 1;
            prompt_text = std.mem.span(argv[arg_i]);
        } else if (std.mem.eql(u8, arg, "--mode") and arg_i + 1 < argv.len) {
            arg_i += 1;
            mode_str = std.mem.span(argv[arg_i]);
        } else if (std.mem.eql(u8, arg, "--kv") and arg_i + 1 < argv.len) {
            arg_i += 1;
            kv_str = std.mem.span(argv[arg_i]);
        } else if (std.mem.eql(u8, arg, "--host") and arg_i + 1 < argv.len) {
            arg_i += 1;
            host = std.mem.span(argv[arg_i]);
        } else if (std.mem.eql(u8, arg, "--port") and arg_i + 1 < argv.len) {
            arg_i += 1;
            port = std.fmt.parseInt(u16, std.mem.span(argv[arg_i]), 10) catch 8000;
        } else if (std.mem.eql(u8, arg, "--model-name") and arg_i + 1 < argv.len) {
            arg_i += 1;
            model_name = std.mem.span(argv[arg_i]);
            model_name_explicit = true;
        } else if (std.mem.eql(u8, arg, "--ablation") and arg_i + 1 < argv.len) {
            arg_i += 1;
            ablation_path = std.mem.span(argv[arg_i]);
        } else if (std.mem.eql(u8, arg, "--effort") and arg_i + 1 < argv.len) {
            arg_i += 1;
            effort = std.mem.span(argv[arg_i]);
        } else if (std.mem.eql(u8, arg, "--api-key") and arg_i + 1 < argv.len) {
            arg_i += 1;
            api_key = std.mem.span(argv[arg_i]);
        } else if (std.mem.eql(u8, arg, "--mtp") and arg_i + 1 < argv.len) {
            arg_i += 1;
            mtp = std.fmt.parseInt(u32, std.mem.span(argv[arg_i]), 10) catch 0;
        } else if (std.mem.eql(u8, arg, "--spec-threshold") and arg_i + 1 < argv.len) {
            arg_i += 1;
            spec_threshold = std.fmt.parseFloat(f32, std.mem.span(argv[arg_i])) catch 0.80;
        } else if (std.mem.eql(u8, arg, "--temp") and arg_i + 1 < argv.len) {
            arg_i += 1;
            temperature = std.fmt.parseFloat(f32, std.mem.span(argv[arg_i])) catch 0.0;
        } else if (std.mem.eql(u8, arg, "--top-p") and arg_i + 1 < argv.len) {
            arg_i += 1;
            top_p = std.fmt.parseFloat(f32, std.mem.span(argv[arg_i])) catch 0.95;
        } else if (std.mem.eql(u8, arg, "--top-k") and arg_i + 1 < argv.len) {
            arg_i += 1;
            top_k = std.fmt.parseInt(i32, std.mem.span(argv[arg_i]), 10) catch 0;
        } else if (std.mem.eql(u8, arg, "--seed") and arg_i + 1 < argv.len) {
            arg_i += 1;
            seed = std.fmt.parseInt(u64, std.mem.span(argv[arg_i]), 10) catch 0;
        } else if (std.mem.eql(u8, arg, "--max-tokens") and arg_i + 1 < argv.len) {
            arg_i += 1;
            max_tokens = std.fmt.parseInt(u32, std.mem.span(argv[arg_i]), 10) catch 128;
        } else if (std.mem.eql(u8, arg, "--runs") and arg_i + 1 < argv.len) {
            arg_i += 1;
            runs = std.fmt.parseInt(u32, std.mem.span(argv[arg_i]), 10) catch 6;
        } else if (std.mem.eql(u8, arg, "--ctx") and arg_i + 1 < argv.len) {
            arg_i += 1;
            ctx = std.fmt.parseInt(u32, std.mem.span(argv[arg_i]), 10) catch 8192;
        } else if (std.mem.eql(u8, arg, "--embed-host")) {
            embed_on_host = true;
        } else if (std.mem.eql(u8, arg, "--no-graph")) {
            use_graphs = false;
        } else if (std.mem.eql(u8, arg, "--pp2")) {
            pp2_enabled = true;
        } else if (std.mem.eql(u8, arg, "--pp2-layout") and arg_i + 1 < argv.len) {
            arg_i += 1;
            const layout_arg = std.mem.span(argv[arg_i]);
            if (std.mem.eql(u8, layout_arg, "12:12") or std.mem.eql(u8, layout_arg, "12-12")) {
                pp2_layout = .split_12_12;
            } else if (std.mem.eql(u8, layout_arg, "reverse") or
                std.mem.eql(u8, layout_arg, "6:12:6") or
                std.mem.eql(u8, layout_arg, "middle12_reverse"))
            {
                pp2_layout = .middle12_reverse;
            } else {
                tiger.print_stderr("--pp2-layout expects 12:12 or reverse\n", .{});
                return 1;
            }
        } else if (std.mem.eql(u8, arg, "--kld-out") and arg_i + 1 < argv.len) {
            arg_i += 1;
            kld_out = std.mem.span(argv[arg_i]);
        } else if (std.mem.eql(u8, arg, "--kld-ref") and arg_i + 1 < argv.len) {
            arg_i += 1;
            kld_ref = std.mem.span(argv[arg_i]);
        } else if (std.mem.eql(u8, arg, "--kld-steps") and arg_i + 1 < argv.len) {
            arg_i += 1;
            kld_steps = std.fmt.parseInt(u32, std.mem.span(argv[arg_i]), 10) catch 32;
        } else if (std.mem.eql(u8, arg, "--kld-topk") and arg_i + 1 < argv.len) {
            arg_i += 1;
            kld_topk = std.fmt.parseInt(u32, std.mem.span(argv[arg_i]), 10) catch 32;
        } else if (std.mem.eql(u8, arg, "--no-prompt-lookup")) {
            use_prompt_lookup = false;
        } else if (std.mem.eql(u8, arg, "--depths") and arg_i + 1 < argv.len) {
            arg_i += 1;
            recall_depths = std.mem.span(argv[arg_i]);
        } else if (std.mem.eql(u8, arg, "--markers-out") and arg_i + 1 < argv.len) {
            arg_i += 1;
            recall_markers_out = std.mem.span(argv[arg_i]);
        } else if (std.mem.eql(u8, arg, "--refill")) {
            recall_refill = true;
        } else if (std.mem.eql(u8, arg, "--raw")) {
            raw_prompt = true;
        } else if (std.mem.eql(u8, arg, "--raw-thinking")) {
            raw_thinking = true;
        } else if (std.mem.eql(u8, arg, "--keep-history-thinking")) {
            keep_history_thinking = true;
        }
    }

    // Hardware discovery only: no weights, no VRAM, works while the box is busy.
    if (std.mem.eql(u8, command, "gpuid")) {
        var device_count: i32 = 0;
        tiger.assert_cuda(cuda.squid_cuda_device_count(&device_count));
        tiger.print_stdout("[gpuid] visible_devices={d}\n", .{device_count});
        var dev: i32 = 0;
        while (dev < device_count) : (dev += 1) engine_mod.Engine.logGpuProfileFor(@intCast(dev));
        return 0;
    }

    // Fast tokenizer-only diagnostic & benchmark command (no GPU required)
    if (std.mem.eql(u8, command, "tokenize")) {
        var tok: tokenizer_mod.Tokenizer = .{};
        if (!tok.load(model_directory)) return 1;
        defer tok.deinit();

        var scratch = tokenizer_mod.TokenizerScratch.init();
        defer scratch.deinit();

        const render_buf = tiger.alloc_host_zeroed(u8, 4 * 1024 * 1024);
        defer tiger.free_host_slice(u8, render_buf);
        const ids_buf = tiger.alloc_host_zeroed(i32, cli_tokens_max);
        defer tiger.free_host_slice(i32, ids_buf);

        var input_slice: []const u8 = prompt_text;
        if (!raw_prompt) {
            var rw = tiger.ByteWriter.init(render_buf);
            tokenizer_mod.Tokenizer.render_single_user_prompt(&rw, prompt_text, effort);
            input_slice = rw.slice();
        }
        const t0 = tiger.clock_monotonic_ns();
        const count = tok.encode_into(input_slice, true, &scratch, ids_buf);
        const enc_us: f64 = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t0)) / 1000.0;
        tiger.print_stdout("[tokenize] count={d} encode_us={d:.1}\n", .{ count, enc_us });
        print_token_csv("IDS:", ids_buf[0..count]);
        return 0;
    }

    const need_tokenizer: bool = std.mem.eql(u8, command, "serve") or
        std.mem.eql(u8, command, "recall") or
        prompt_text.len > 0;
    var tokenizer: tokenizer_mod.Tokenizer = .{};
    if (need_tokenizer) {
        if (!tokenizer.load(model_directory)) return 1;
    }
    defer if (need_tokenizer) tokenizer.deinit();

    const quant_mode: constants.QuantMode = parse_mode(mode_str);
    const kv_format: constants.KVFormat = if (std.mem.eql(u8, kv_str, "bf16"))
        .bf16
    else if (std.mem.eql(u8, kv_str, "fp8"))
        .fp8
    else if (std.mem.eql(u8, kv_str, "q4"))
        .q4
    else if (quant_mode == .exact)
        .bf16
    else if (ctx > 458_752)
        .q4
    else
        .fp8;

    if (ctx > 524_288 and quant_mode != .exact) {
        embed_on_host = true;
    }

    const prompt_ids_buf = tiger.alloc_host_zeroed(i32, cli_tokens_max);
    defer tiger.free_host_slice(i32, prompt_ids_buf);
    var prompt_len: usize = 0;
    var token_overflow: bool = false;

    if (prompt_text.len > 0 and !has_tokens_arg) {
        var scratch = tokenizer_mod.TokenizerScratch.init();
        defer scratch.deinit();
        const render_buf = tiger.alloc_host_zeroed(u8, 4 * 1024 * 1024);
        defer tiger.free_host_slice(u8, render_buf);

        var input_slice: []const u8 = prompt_text;
        if (!raw_prompt) {
            var rw = tiger.ByteWriter.init(render_buf);
            tokenizer_mod.Tokenizer.render_single_user_prompt(&rw, prompt_text, effort);
            input_slice = rw.slice();
        }
        prompt_len = tokenizer.encode_into(input_slice, true, &scratch, prompt_ids_buf);
    } else {
        if (tokens_file.len > 0) {
            // Size the read buffer from the file itself: a fixed buffer used to
            // drop the tail of any token CSV over its length, silently.
            const file_bytes = file_size_bytes(tokens_file) orelse {
                tiger.print_stderr("Failed to open --tokens-file '{s}'\n", .{tokens_file});
                return 1;
            };
            if (file_bytes == 0) {
                tiger.print_stderr("--tokens-file '{s}' is empty\n", .{tokens_file});
                return 1;
            }
            if (file_bytes > tokens_file_bytes_max) {
                tiger.print_stderr(
                    "--tokens-file '{s}' is {d} bytes; the ceiling is {d} bytes (~{d} tokens)\n",
                    .{ tokens_file, file_bytes, tokens_file_bytes_max, cli_tokens_max },
                );
                return 1;
            }
            const file_buf = tiger.alloc_host_zeroed(u8, file_bytes);
            defer tiger.free_host_slice(u8, file_buf);
            const loaded = read_file_into(tokens_file, file_buf) orelse {
                tiger.print_stderr("Failed to read --tokens-file '{s}'\n", .{tokens_file});
                return 1;
            };
            if (loaded.len != file_bytes) {
                tiger.print_stderr(
                    "--tokens-file '{s}' changed while reading ({d} of {d} bytes); refusing to use a partial token list\n",
                    .{ tokens_file, loaded.len, file_bytes },
                );
                return 1;
            }
            prompt_len = parse_csv_tokens(loaded, prompt_ids_buf, &token_overflow);
        } else {
            prompt_len = parse_csv_tokens(tokens_csv, prompt_ids_buf, &token_overflow);
        }
    }

    if (token_overflow) {
        tiger.print_stderr(
            "Token list exceeds the {d}-token CLI buffer; refusing to truncate the prompt\n",
            .{cli_tokens_max},
        );
        return 1;
    }

    // A prompt >= ctx cannot generate even one token; every engine path would
    // otherwise return empty stats, which reads as a successful zero-token run.
    if (prompt_len >= ctx) {
        tiger.print_stderr(
            "prompt_tokens={d} does not fit in --ctx={d}; prefill needs prompt_tokens < ctx\n",
            .{ prompt_len, ctx },
        );
        return 1;
    }

    if (ablation_path.len > 0 and !model_name_explicit) {
        model_name = "inkling-2-mini-abliterated";
    }

    const kld_steps_clamped: u32 = @min(@max(kld_steps, 1), @as(u32, kld.steps_max));
    const kld_topk_clamped: u32 = @min(@max(kld_topk, 1), @as(u32, kld.topk_max));

    if (std.mem.eql(u8, command, "kld")) {
        // Reject the impossible forms before spending any VRAM on weights.
        if (!pp2_enabled) {
            tiger.print_stderr(
                "kld requires --pp2: this fork has no single-GPU reference path (no `logits` command, and exact weights do not fit one 16 GiB card)\n",
                .{},
            );
            return 1;
        }
        if (kld_out.len == 0 and kld_ref.len == 0) {
            tiger.print_stderr("kld needs --kld-out PATH (record a reference) and/or --kld-ref PATH (score against one)\n", .{});
            return 1;
        }
        if (kld_out.len > 0 and std.mem.eql(u8, kld_out, kld_ref)) {
            tiger.print_stderr("kld: --kld-out and --kld-ref are the same path ('{s}')\n", .{kld_out});
            return 1;
        }
        if (prompt_len < kld_steps_clamped + 1) {
            tiger.print_stderr(
                "kld needs at least --kld-steps+1 = {d} prompt tokens but the prompt has {d}; lower --kld-steps or pass a longer token CSV\n",
                .{ kld_steps_clamped + 1, prompt_len },
            );
            return 1;
        }
    }

    if (pp2_enabled) {
        if (ablation_path.len > 0) {
            tiger.print_stderr("--pp2 does not support --ablation in the first prototype\n", .{});
            return 1;
        }
        if (quant_mode != .nvfp4) {
            tiger.print_stderr("--pp2 requires --mode nvfp4\n", .{});
            return 1;
        }
        if (mtp > 0) {
            // MTP is still not a usable PP2 mode: the drafter can now be fed
            // (taps + cross-device commit) but PP2 has no verify path, no
            // per-width segment graphs and no rejection sampler, so switching
            // it on would change nothing but cost. See
            // .audit/impl-mtp/SUMMARY.md for the remaining steps.
            tiger.print_stdout("[pp2] MTP disabled for the correctness prototype (requested {d})\n", .{mtp});
            mtp = 0;
        }
        pp2.setLayout(pp2_layout);
        // 12/12 has six ownership segments and no device-local repeat block;
        // only the reverse middle-12 layout captures the 36-visit graph.
        use_graphs = use_graphs and pp2_layout == .middle12_reverse;
        embed_on_host = true;
    }

    var model_weights: weights_mod.ModelWeights = .{};
    var engine: engine_mod.Engine = .{};
    var pp2_engine: pp2_engine_mod.PP2Engine = .{};

    if (pp2_enabled) {
        if (!pp2_engine.init(model_directory, quant_mode, ctx, kv_format, embed_on_host, use_graphs, if (mtp > 0) mtp else 0)) return 1;
        pp2_engine.sample_params = .{
            .temperature = temperature,
            .top_p = top_p,
            .top_k = top_k,
            .seed = if (seed != 0) seed else tiger.clock_monotonic_ns(),
        };
    } else {
        const load_mtp: bool = (mtp > 0 or std.mem.eql(u8, command, "bench") or std.mem.eql(u8, command, "longctx") or std.mem.eql(u8, command, "serve"));
        if (!model_weights.load(model_directory, quant_mode, load_mtp, embed_on_host, ablation_path, null)) return 1;
        engine.init(&model_weights, ctx, use_graphs, kv_format);
        engine.spec_threshold = spec_threshold;
        engine.use_prompt_lookup = use_prompt_lookup;
        engine.sample_params = .{
            .temperature = temperature,
            .top_p = top_p,
            .top_k = top_k,
            .seed = if (seed != 0) seed else tiger.clock_monotonic_ns(),
        };
    }

    defer {
        if (pp2_enabled) {
            pp2_engine.deinit();
        } else {
            engine.deinit();
            model_weights.deinit();
        }
    }

    if (std.mem.eql(u8, command, "serve")) {
        return if (pp2_enabled)
            server_mod.run_openai_server(pp2_engine_mod.PP2Engine, &pp2_engine, &tokenizer, .{
                .host = host,
                .port = port,
                .model_name = model_name,
                .api_key = api_key,
                .default_effort = effort,
                .default_mtp = 0,
                .default_temperature = temperature,
                .default_top_p = top_p,
                .default_top_k = top_k,
                .context_tokens_max = ctx,
                .raw_thinking = raw_thinking,
                .keep_history_thinking = keep_history_thinking,
            })
        else
            server_mod.run_openai_server(engine_mod.Engine, &engine, &tokenizer, .{
                .host = host,
                .port = port,
                .model_name = model_name,
                .api_key = api_key,
                .default_effort = effort,
                .default_mtp = mtp,
                .default_temperature = temperature,
                .default_top_p = top_p,
                .default_top_k = top_k,
                .context_tokens_max = ctx,
                .raw_thinking = raw_thinking,
                .keep_history_thinking = keep_history_thinking,
            });
    }

    if (std.mem.eql(u8, command, "longctx")) {
        if (pp2_enabled) {
            // Real fill, chunk by chunk. No prompt given -> synthesize one that
            // exactly fills --ctx, so `--ctx 1048576` measures a 1M prefill
            // instead of extrapolating from 8k.
            if (prompt_text.len == 0 and !has_tokens_arg) {
                if (ctx < 2) {
                    tiger.print_stderr("[longctx] --ctx={d} leaves no room for a prompt (need ctx >= 2)\n", .{ctx});
                    return 1;
                }
                const wanted: u64 = @as(u64, ctx) - 1;
                if (wanted > cli_tokens_max) {
                    tiger.print_stderr(
                        "[longctx] --ctx={d} needs {d} filler tokens but the CLI token buffer holds {d}; raise the buffer or lower --ctx\n",
                        .{ ctx, wanted, cli_tokens_max },
                    );
                    return 1;
                }
                prompt_len = @intCast(wanted);
                longctxFillSynthetic(prompt_ids_buf, prompt_len);
                tiger.print_stdout(
                    "[longctx] synthetic prompt: {d} filler tokens (no --prompt/--tokens/--tokens-file)\n",
                    .{prompt_len},
                );
            }
            if (prompt_len == 0) {
                tiger.print_stderr("[longctx] prompt is empty; pass --prompt, --tokens or --tokens-file\n", .{});
                return 1;
            }
            // Same contract as the generate path: a prompt that fills the ring
            // cannot prefill, and returning zeroed stats would read as a pass.
            if (prompt_len >= ctx) {
                tiger.print_stderr(
                    "[longctx] prompt_tokens={d} does not fit in --ctx={d}; prefill needs prompt_tokens < ctx\n",
                    .{ prompt_len, ctx },
                );
                return 1;
            }

            var headroom_ok: bool = true;
            var dev: u32 = 0;
            while (dev < 2) : (dev += 1) {
                var free_bytes: u64 = 0;
                var total_bytes: u64 = 0;
                const rc = pp2_engine.queryDeviceVram(dev, &free_bytes, &total_bytes);
                if (rc != 0) {
                    tiger.print_stderr(
                        "[longctx] VRAM query failed gpu={d} rc={d} at chunk=0; refusing to start the fill\n",
                        .{ dev, rc },
                    );
                    return 1;
                }
                tiger.print_stdout(
                    "[longctx] preflight gpu={d} free={d}MiB total={d}MiB\n",
                    .{ dev, longctxMib(free_bytes), longctxMib(total_bytes) },
                );
                if (free_bytes < longctx_min_free_bytes) {
                    tiger.print_stderr(
                        "[longctx] gpu={d} has {d}MiB free at chunk=0; a fill starting there would fail mid-run (need >= {d}MiB)\n",
                        .{ dev, longctxMib(free_bytes), longctxMib(longctx_min_free_bytes) },
                    );
                    headroom_ok = false;
                }
            }
            if (!headroom_ok) return 1;

            var state: LongctxPp2State = .{};
            var first_token: [1]i32 = .{0};
            pp2_engine.prefill_observer = .{
                .context = @ptrCast(&state),
                .on_chunk = longctxPp2OnChunk,
            };
            // max_new_tokens=1: prefill runs in full, then generate_with_hint
            // returns before the decode loop, so nothing but prefill is timed.
            const stats = pp2_engine.generate_pp2(prompt_ids_buf[0..prompt_len], 1, first_token[0..], null, null);
            pp2_engine.prefill_observer = null;

            if (pp2_engine.prefill_aborted) {
                tiger.print_stderr(
                    "[longctx] fill aborted at chunk={d} gpu={d} rc={d}: {d} of {d} prompt tokens reached the KV ring\n",
                    .{
                        pp2_engine.prefill_abort_chunk,
                        pp2_engine.prefill_abort_device,
                        pp2_engine.prefill_abort_rc,
                        state.cumulative,
                        prompt_len,
                    },
                );
                return 1;
            }
            if (stats.prompt_exceeds_context) {
                tiger.print_stderr(
                    "[longctx] prompt_tokens={d} does not fit in --ctx={d}; prefill needs prompt_tokens < ctx\n",
                    .{ prompt_len, ctx },
                );
                return 1;
            }
            if (state.chunks == 0) {
                tiger.print_stderr("[longctx] prefill reported no chunks; nothing was measured\n", .{});
                return 1;
            }

            const overall_tok_s: f64 = if (state.total_ms > 0.0)
                (@as(f64, @floatFromInt(state.cumulative)) * 1000.0) / state.total_ms
            else
                0.0;
            const last_first_ratio: f64 = if (state.first_tok_s > 0.0) state.last_tok_s / state.first_tok_s else 0.0;
            const path_name = longctxPathName(state.path_mask);
            tiger.print_stdout("=== LONGCTX PP2 SUMMARY ===\n", .{});
            tiger.print_stdout(
                "  layout={s} kv={s} ctx={d} prompt_tokens={d}\n",
                .{ pp2.getLayout().name(), kv_format.name(), ctx, prompt_len },
            );
            tiger.print_stdout(
                "  chunks={d} tokens_filled={d} chunk_tokens={d} (min={d} max={d}) path={s} SQUID_NO_TC_PREFILL={s}\n",
                .{
                    state.chunks,
                    state.cumulative,
                    state.chunk_tokens_max,
                    state.chunk_tokens_min,
                    state.chunk_tokens_max,
                    path_name,
                    if (tiger.getenv("SQUID_NO_TC_PREFILL") != null) "set" else "unset",
                },
            );
            tiger.print_stdout(
                "  total_ms={d:.1} overall_tok_s={d:.2}\n",
                .{ state.total_ms, overall_tok_s },
            );
            tiger.print_stdout(
                "  first_chunk_tok_s={d:.2} last_chunk_tok_s={d:.2} last/first={d:.3}\n",
                .{ state.first_tok_s, state.last_tok_s, last_first_ratio },
            );
            tiger.print_stdout(
                "  peak_vram_gpu0={d}MiB peak_vram_gpu1={d}MiB\n",
                .{ longctxMib(state.peak_used_bytes[0]), longctxMib(state.peak_used_bytes[1]) },
            );
            tiger.print_stdout(
                "  engine_prefill_ms={d:.1} (context reset + first-token copyback included)\n",
                .{stats.prefill_ms},
            );
            tiger.print_stdout(
                "{{\"longctx_summary\":{{\"layout\":\"{s}\",\"kv\":\"{s}\",\"ctx\":{d},\"prompt_tokens\":{d},\"chunks\":{d},\"path\":\"{s}\",\"chunk_tokens_min\":{d},\"chunk_tokens_max\":{d},\"total_ms\":{d:.3},\"overall_tok_s\":{d:.2},\"first_chunk_tok_s\":{d:.2},\"last_chunk_tok_s\":{d:.2},\"peak_vram_gpu0_mib\":{d},\"peak_vram_gpu1_mib\":{d}}}}}\n",
                .{
                    pp2.getLayout().name(),
                    kv_format.name(),
                    ctx,
                    prompt_len,
                    state.chunks,
                    path_name,
                    state.chunk_tokens_min,
                    state.chunk_tokens_max,
                    state.total_ms,
                    overall_tok_s,
                    state.first_tok_s,
                    state.last_tok_s,
                    longctxMib(state.peak_used_bytes[0]),
                    longctxMib(state.peak_used_bytes[1]),
                },
            );
            return 0;
        }
        const test_positions = [_]u32{ 1024, 16384, 32768, 65536, 131072, 262144, 393216, 524288, 786432, 1048000 };
        const total_vram_gib: f64 = @as(f64, @floatFromInt(model_weights.arena.capacity_bytes + engine.arena.capacity_bytes)) / (1024.0 * 1024.0 * 1024.0);
        tiger.print_stdout(
            "=== LONG-CONTEXT SCALING (zig, mode={s}, kv={s}, max_ctx={d}, total_VRAM={d:.2} GiB) ===\n",
            .{ quant_mode.name(), kv_format.name(), ctx, total_vram_gib },
        );
        tiger.print_stdout("  {s:>9} | {s:>11} | {s:>11} | {s:>11} | {s:>13}\n", .{ "pos", "B=1 ms/tok", "B=1 tok/s", "B=4 ms/step", "B=4 @dl=2.5" });
        for (test_positions) |pos_val| {
            if (pos_val + 256 >= ctx) continue;
            const ms1 = engine.bench_step_at_pos(@intCast(pos_val), 0, 24);
            const ms4 = engine.bench_step_at_pos(@intCast(pos_val), 3, 24);
            tiger.print_stdout(
                "  {d:>9} | {d:>8.2} ms | {d:>7.1} t/s | {d:>8.2} ms | {d:>9.1} t/s\n",
                .{ pos_val, ms1, 1000.0 / ms1, ms4, 2500.0 / ms4 },
            );
        }
        return 0;
    }

    if (std.mem.eql(u8, command, "recall")) {
        if (!pp2_enabled) {
            tiger.print_stderr("recall requires --pp2 (it verifies the two-GPU KV path)\n", .{});
            return 1;
        }
        if (quant_mode != .nvfp4) {
            tiger.print_stderr("recall requires --mode nvfp4\n", .{});
            return 1;
        }
        if (ctx < 4096) {
            tiger.print_stderr("recall needs --ctx >= 4096 (got {d})\n", .{ctx});
            return 1;
        }

        var depth_list: [recall_depths_max]u32 = undefined;
        var depth_count: usize = 0;
        if (recall_depths.len > 0) {
            depth_count = recallParseDepths(recall_depths, &depth_list);
            if (depth_count == 0) {
                tiger.print_stderr("--depths expects a comma list like 1024,65536,262144 (all > 0, max {d})\n", .{recall_depths_max});
                return 1;
            }
        } else {
            const last_depth: u32 = if (ctx > recall_margin_tokens) ctx - recall_margin_tokens else 1024;
            const defaults = [_]u32{ 1024, 65536, 262144, 524288, 786432, last_depth };
            for (defaults) |d| {
                var dup = false;
                for (depth_list[0..depth_count]) |existing| {
                    if (existing == d) dup = true;
                }
                if (!dup and depth_count < recall_depths_max) {
                    depth_list[depth_count] = d;
                    depth_count += 1;
                }
            }
        }

        // Leave room for the question and the answer: the fill is ctx-limited,
        // and a query appended at ctx-1 could not even prefill (the same guard
        // generate enforces). Reserving 161 tokens still leaves the 1M marker
        // at ctx-2048 well inside the haystack.
        const question_reserve: u32 = 96;
        const answer_reserve: u32 = 64;
        const reserve: u32 = question_reserve + answer_reserve + 1;
        if (ctx < reserve + 64) {
            tiger.print_stderr("--ctx={d} is too small for recall (need >= {d})\n", .{ ctx, reserve + 64 });
            return 1;
        }
        const hay_len: u32 = ctx - reserve;
        if (hay_len > cli_tokens_max) {
            tiger.print_stderr(
                "recall haystack needs {d} tokens but the CLI token buffer holds {d}; lower --ctx\n",
                .{ hay_len, cli_tokens_max },
            );
            return 1;
        }

        var markers: [recall_depths_max]RecallMarker = @splat(.{});
        var marker_count: usize = 0;
        for (depth_list[0..depth_count]) |d| {
            if (d == 0 or d >= hay_len or hay_len - d < 8) {
                tiger.print_stdout("[recall] skipping depth {d}: outside a {d}-token haystack\n", .{ d, hay_len });
                continue;
            }
            markers[marker_count].target_depth = d;
            marker_count += 1;
        }
        if (marker_count == 0) {
            tiger.print_stderr("[recall] no requested depth fits in a {d}-token haystack\n", .{hay_len});
            return 1;
        }

        var scratch = tokenizer_mod.TokenizerScratch.init();
        defer scratch.deinit();

        // Markers: unique per depth, generated at build time here and written
        // to the sidecar so the ground truth survives outside this process.
        for (markers[0..marker_count], 0..) |*m, idx| {
            const mixed = tiger.hash_pair_u64(0x5245434f4c4c5f31 +% @as(u64, idx) *% 0x9e3779b97f4a7c15);
            m.hex = recallHex8(@truncate(mixed ^ (mixed >> 32)));
            var mbuf: [96]u8 = undefined;
            var mw = tiger.ByteWriter.init(&mbuf);
            mw.append_fmt("\nRECALL-{d}-{s}\n", .{ m.target_depth, m.hex[0..] });
            const marker_text = mw.slice();
            const n = tokenizer.encode_into(marker_text, false, &scratch, m.marker_ids[0..]);
            if (n == 0 or n >= recall_marker_tokens_max) {
                tiger.print_stderr("[recall] marker '{s}' tokenized to {d} ids (cap {d})\n", .{ marker_text, n, recall_marker_tokens_max });
                return 1;
            }
            m.marker_len = @intCast(n);
            var decoded: [96]u8 = undefined;
            const dn = recallDecodeAnswer(&tokenizer, m.marker_ids[0..m.marker_len], &decoded);
            if (!std.mem.eql(u8, decoded[0..dn], marker_text)) {
                tiger.print_stderr(
                    "[recall] marker does not round-trip through the tokenizer: '{s}' -> '{s}'\n",
                    .{ marker_text, decoded[0..dn] },
                );
                return 1;
            }

            var qbuf: [512]u8 = undefined;
            var qw = tiger.ByteWriter.init(&qbuf);
            qw.append_fmt("\n\nQuestion: what code is tagged RECALL-{d}? Reply with the full code only.\nAnswer:", .{m.target_depth});
            const qn = tokenizer.encode_into(qw.slice(), false, &scratch, m.question_ids[0..]);
            if (qn == 0 or qn >= recall_question_tokens_max) {
                tiger.print_stderr("[recall] question for depth {d} tokenized to {d} ids (cap {d})\n", .{ m.target_depth, qn, recall_question_tokens_max });
                return 1;
            }
            m.question_len = @intCast(qn);
        }

        // Token-dense filler: tokenize sentence blocks until the haystack is
        // long enough, then splice the markers in token space so their depths
        // are exact and the tokenizer is still doing the tokenizing.
        const filler_ids = tiger.alloc_host_zeroed(i32, cli_tokens_max);
        defer tiger.free_host_slice(i32, filler_ids);
        var produced: usize = 0;
        var record: u64 = 0;
        var block_buf: [16384]u8 = undefined;
        while (produced < hay_len) {
            var bw = tiger.ByteWriter.init(&block_buf);
            var s: u32 = 0;
            while (s < 64) : (s += 1) {
                bw.append_fmt(
                    "Record {d}: the pump house was inspected on day {d} by shift {c} and reported within tolerance; readings were logged in appendix {d} section {d} and countersigned by the duty engineer before the end of the watch.\n",
                    .{ record, record % 365, "ABCD"[@as(usize, @intCast(record % 4))], record % 97, record % 13 },
                );
                record += 1;
            }
            const take: usize = @min(@as(usize, 4096), filler_ids.len - produced);
            if (take == 0) break;
            const n = tokenizer.encode_into(bw.slice(), false, &scratch, filler_ids[produced .. produced + take]);
            if (n == 0) {
                tiger.print_stderr("[recall] filler block tokenized to zero ids\n", .{});
                return 1;
            }
            produced += n;
        }
        if (produced < hay_len) {
            tiger.print_stderr(
                "[recall] filler produced only {d} tokens, need {d}; this is a bug in the haystack builder\n",
                .{ produced, hay_len },
            );
            return 1;
        }

        var base_i: usize = 0;
        var out_i: usize = 0;
        var marker_tokens_total: u32 = 0;
        for (markers[0..marker_count]) |*m| {
            const insert_at: usize = @as(usize, m.target_depth - marker_tokens_total);
            tiger.assert(insert_at >= base_i and insert_at <= produced);
            @memcpy(prompt_ids_buf[out_i .. out_i + (insert_at - base_i)], filler_ids[base_i..insert_at]);
            out_i += insert_at - base_i;
            base_i = insert_at;
            const marker_len_usize: usize = @intCast(m.marker_len);
            @memcpy(prompt_ids_buf[out_i .. out_i + marker_len_usize], m.marker_ids[0..m.marker_len]);
            m.realised_depth = @intCast(out_i);
            out_i += marker_len_usize;
            marker_tokens_total += m.marker_len;
        }
        const hay_len_usize: usize = @intCast(hay_len);
        while (out_i < hay_len_usize) : (out_i += 1) {
            prompt_ids_buf[out_i] = filler_ids[base_i];
            base_i += 1;
        }
        const haystack = prompt_ids_buf[0..hay_len_usize];

        // Realised depth: search the final token stream for each marker, which
        // is what a delta would come from if padding had shifted anything.
        for (markers[0..marker_count]) |*m| {
            const found = recallFindIds(haystack, m.marker_ids[0..m.marker_len]) orelse {
                tiger.print_stderr(
                    "RECALL FAIL: marker RECALL-{d}-{s} is not present in the {d}-token haystack\n",
                    .{ m.target_depth, m.hex[0..], hay_len },
                );
                return 1;
            };
            const delta: i64 = @as(i64, @intCast(found)) - @as(i64, @intCast(m.target_depth));
            m.realised_depth = found;
            if (delta != 0) {
                tiger.print_stdout("[recall] depth {d} realised at {d} (delta {d})\n", .{ m.target_depth, found, delta });
            }
        }

        tiger.print_stdout(
            "[recall] haystack={d} tokens (ctx={d}) markers={d} mode={s}\n",
            .{ hay_len, ctx, marker_count, if (recall_refill) "refill-per-query" else "fill-once+snapshot" },
        );

        // Same headroom contract as longctx: name the device before the driver
        // does, because the arenas are one cudaMalloc per device at init.
        var fill_dev: u32 = 0;
        while (fill_dev < 2) : (fill_dev += 1) {
            var free_bytes: u64 = 0;
            var total_bytes: u64 = 0;
            const rc = pp2_engine.queryDeviceVram(fill_dev, &free_bytes, &total_bytes);
            if (rc != 0) {
                tiger.print_stderr("[recall] VRAM query failed gpu={d} rc={d} at chunk=0\n", .{ fill_dev, rc });
                return 1;
            }
            if (free_bytes < longctx_min_free_bytes) {
                tiger.print_stderr(
                    "[recall] gpu={d} has {d}MiB free at chunk=0; refusing a fill that will die mid-run (need >= {d}MiB)\n",
                    .{ fill_dev, longctxMib(free_bytes), longctxMib(longctx_min_free_bytes) },
                );
                return 1;
            }
        }

        var fill_state: LongctxPp2State = .{ .print_chunks = false };
        var first_token: [1]i32 = .{0};
        pp2_engine.prefill_observer = .{
            .context = @ptrCast(&fill_state),
            .on_chunk = longctxPp2OnChunk,
        };
        const fill_stats = pp2_engine.generate_pp2(haystack, 1, first_token[0..], null, null);
        pp2_engine.prefill_observer = null;
        if (pp2_engine.prefill_aborted) {
            tiger.print_stderr(
                "[recall] fill aborted at chunk={d} gpu={d} rc={d} after {d} of {d} tokens\n",
                .{ pp2_engine.prefill_abort_chunk, pp2_engine.prefill_abort_device, pp2_engine.prefill_abort_rc, fill_state.cumulative, hay_len },
            );
            return 1;
        }
        if (fill_stats.prompt_exceeds_context) {
            tiger.print_stderr("[recall] prompt_tokens={d} does not fit in --ctx={d}\n", .{ hay_len, ctx });
            return 1;
        }
        if (fill_state.cumulative != hay_len or fill_stats.prompt_tokens != hay_len) {
            tiger.print_stderr(
                "RECALL FAIL: fill consumed {d} tokens (engine reports {d}) but the haystack is {d}\n",
                .{ fill_state.cumulative, fill_stats.prompt_tokens, hay_len },
            );
            return 1;
        }
        tiger.print_stdout(
            "[recall] fill ok: tokens={d} chunks={d} path={s} chunk_tokens={d} total_ms={d:.1} overall_tok_s={d:.2}\n",
            .{
                fill_state.cumulative,
                fill_state.chunks,
                longctxPathName(fill_state.path_mask),
                fill_state.chunk_tokens_max,
                fill_state.total_ms,
                if (fill_state.total_ms > 0.0) (@as(f64, @floatFromInt(fill_state.cumulative)) * 1000.0) / fill_state.total_ms else 0.0,
            },
        );

        // Populated KV positions: global visits must cover the whole haystack;
        // local (sliding-window) visits hold exactly one window and report it.
        var kv_ok = true;
        var kv_diags: [64]engine_mod.Engine.KvVisitDiagnostic = undefined;
        const kv_count = pp2_engine.kvDiagnostics(&kv_diags, hay_len);
        var di: usize = 0;
        while (di < kv_count) : (di += 1) {
            const dg = kv_diags[di];
            if (dg.is_global) {
                tiger.print_stdout(
                    "[recall-kv] gpu={d} visit={d} global populated={d}/{d} kv_cap={d}\n",
                    .{ dg.device, dg.visit, dg.positions_written, ctx, dg.kv_cap },
                );
                if (dg.positions_written != hay_len or dg.kv_cap < hay_len) {
                    tiger.print_stderr(
                        "RECALL FAIL: gpu={d} visit={d} global KV populated {d} positions but the haystack is {d} (kv_cap={d})\n",
                        .{ dg.device, dg.visit, dg.positions_written, hay_len, dg.kv_cap },
                    );
                    kv_ok = false;
                }
            } else {
                const expected_live: u32 = @min(hay_len, dg.kv_cap);
                tiger.print_stdout(
                    "[recall-kv] gpu={d} visit={d} local populated={d}/{d} window={d} ring_head={d} live_slots={d}\n",
                    .{ dg.device, dg.visit, dg.live_slots, ctx, dg.kv_cap, dg.ring_head, dg.live_slots },
                );
                if (dg.live_slots != expected_live or dg.ring_head != @mod(hay_len, dg.kv_cap)) {
                    tiger.print_stderr(
                        "RECALL FAIL: gpu={d} visit={d} local ring head/live mismatch (head={d} live={d}, expected head={d} live={d})\n",
                        .{ dg.device, dg.visit, dg.ring_head, dg.live_slots, @mod(hay_len, dg.kv_cap), expected_live },
                    );
                    kv_ok = false;
                }
            }
        }
        if (!kv_ok) tiger.print_stderr("RECALL FAIL: KV population is short; retrieval cannot be trusted\n", .{});

        var snap_raw0: ?*anyopaque = null;
        var snap_raw1: ?*anyopaque = null;
        var snap0: []u8 = &.{};
        var snap1: []u8 = &.{};
        defer {
            if (snap_raw0) |p| tiger.free(p);
        }
        defer {
            if (snap_raw1) |p| tiger.free(p);
        }
        if (!recall_refill) {
            const snap_sizes = pp2_engine.snapshotBytes(hay_len);
            const total_snap_mib = (@as(u64, snap_sizes[0]) + @as(u64, snap_sizes[1])) / longctx_mib_bytes;
            tiger.print_stdout(
                "[recall] snapshot host RAM: gpu0={d}MiB gpu1={d}MiB total={d}MiB\n",
                .{ @as(u64, snap_sizes[0]) / longctx_mib_bytes, @as(u64, snap_sizes[1]) / longctx_mib_bytes, total_snap_mib },
            );
            snap_raw0 = tiger.calloc(1, snap_sizes[0]);
            snap_raw1 = tiger.calloc(1, snap_sizes[1]);
            if (snap_raw0 == null or snap_raw1 == null) {
                tiger.print_stderr(
                    "[recall] cannot allocate {d}MiB of host RAM for the context snapshot; re-run with --refill (one fill per depth, correct but much slower) or a smaller --ctx\n",
                    .{total_snap_mib},
                );
                return 1;
            }
            snap0 = @as([*]u8, @ptrCast(snap_raw0.?))[0..snap_sizes[0]];
            snap1 = @as([*]u8, @ptrCast(snap_raw1.?))[0..snap_sizes[1]];
            pp2_engine.saveContext(snap0, snap1, hay_len);
        }

        const answer_max: u32 = @min(@max(max_tokens, 8), 64);
        const answer_ids = tiger.alloc_host_zeroed(i32, answer_max);
        defer tiger.free_host_slice(i32, answer_ids);
        var refill_prompt: []i32 = &.{};
        if (recall_refill) {
            const buf = tiger.alloc_host_zeroed(i32, cli_tokens_max);
            refill_prompt = buf;
        }
        defer {
            if (refill_prompt.len > 0) tiger.free_host_slice(i32, refill_prompt);
        }

        pp2_engine.sample_params.temperature = 0.0;
        pp2_engine.sample_params.top_p = 1.0;
        pp2_engine.sample_params.top_k = 0;

        const side_fd = open_truncate(recall_markers_out) orelse {
            tiger.print_stderr("[recall] cannot write sidecar '{s}'\n", .{recall_markers_out});
            return 1;
        };
        defer _ = tiger.close(side_fd);

        var hits: usize = 0;
        for (markers[0..marker_count]) |*m| {
            var qstats: engine_mod.GenerateStats = undefined;
            if (recall_refill) {
                @memcpy(refill_prompt[0..hay_len_usize], haystack);
                const q_end: usize = hay_len_usize + @as(usize, m.question_len);
                @memcpy(refill_prompt[hay_len_usize..q_end], m.question_ids[0..m.question_len]);
                qstats = pp2_engine.generate_pp2(refill_prompt[0..q_end], answer_max, answer_ids, null, null);
            } else {
                qstats = pp2_engine.generate_from_snapshot(snap0, snap1, hay_len, m.question_ids[0..m.question_len], answer_max, answer_ids);
            }
            if (qstats.prompt_exceeds_context or qstats.generated_tokens == 0) {
                m.answer_len = 0;
                m.hit = false;
            } else {
                m.answer_len = recallDecodeAnswer(&tokenizer, answer_ids[0..qstats.generated_tokens], &m.answer_bytes);
                m.hit = std.mem.indexOf(u8, m.answer_bytes[0..m.answer_len], m.hex[0..]) != null;
            }
            if (m.hit) hits += 1;

            var snippet_buf: [180]u8 = undefined;
            const snippet = recallSanitise(&snippet_buf, m.answer_bytes[0..@min(m.answer_len, 160)]);
            tiger.print_stdout(
                "[recall] depth={d} realised={d} marker=RECALL-{d}-{s} hit={s} answer=\"{s}\"\n",
                .{
                    m.target_depth,
                    m.realised_depth,
                    m.target_depth,
                    m.hex[0..],
                    if (m.hit) "YES" else "NO",
                    snippet,
                },
            );

            var line_buf: [1024]u8 = undefined;
            var lw = tiger.ByteWriter.init(&line_buf);
            lw.append_fmt(
                "{{\"depth\":{d},\"realised_depth\":{d},\"marker\":\"RECALL-{d}-{s}\",\"hex\":\"{s}\",\"hit\":{s},\"answer\":\"{s}\"}}\n",
                .{ m.target_depth, m.realised_depth, m.target_depth, m.hex[0..], m.hex[0..], if (m.hit) "true" else "false", snippet },
            );
            tiger.write_fd_all(side_fd, lw.slice());
        }

        const all_hit = hits == marker_count;
        tiger.print_stdout("=== RECALL SUMMARY ===\n", .{});
        tiger.print_stdout(
            "  layout={s} ctx={d} haystack={d} markers={d} hits={d}/{d} kv_population={s} fill={d:.1}ms path={s}\n",
            .{
                pp2.getLayout().name(),
                ctx,
                hay_len,
                marker_count,
                hits,
                marker_count,
                if (kv_ok) "ok" else "FAIL",
                fill_state.total_ms,
                longctxPathName(fill_state.path_mask),
            },
        );
        tiger.print_stdout(
            "{{\"recall_summary\":{{\"layout\":\"{s}\",\"ctx\":{d},\"haystack\":{d},\"markers\":{d},\"hits\":{d},\"kv_ok\":{s},\"fill_ms\":{d:.1},\"sidecar\":\"{s}\"}}}}\n",
            .{
                pp2.getLayout().name(),
                ctx,
                hay_len,
                marker_count,
                hits,
                if (kv_ok) "true" else "false",
                fill_state.total_ms,
                recall_markers_out,
            },
        );
        return if (all_hit and kv_ok) 0 else 1;
    }

    const out_tokens_buf = tiger.alloc_host_zeroed(i32, @max(max_tokens, 64));
    defer tiger.free_host_slice(i32, out_tokens_buf);

    if (std.mem.eql(u8, command, "generate")) {
        const st = if (pp2_enabled)
            pp2_engine.generate_pp2(prompt_ids_buf[0..prompt_len], max_tokens, out_tokens_buf, null, null)
        else
            engine.generate(prompt_ids_buf[0..prompt_len], max_tokens, mtp, out_tokens_buf, null, null);
        if (st.prompt_exceeds_context) return 1;
        const dec_toks: f64 = @floatFromInt(if (st.generated_tokens > 0) st.generated_tokens - 1 else 0);
        const tps: f64 = if (st.decode_ms > 0.0) (dec_toks * 1000.0 / st.decode_ms) else 0.0;
        const acc_pct: f64 = if (st.total_drafts > 0) (100.0 * @as(f64, @floatFromInt(st.total_accepted)) / @as(f64, @floatFromInt(st.total_drafts))) else 0.0;
        const dl: f64 = if (st.spec_steps > 0) (dec_toks / @as(f64, @floatFromInt(st.spec_steps))) else 1.0;

        tiger.print_stdout(
            "[gen] prompt={d} gen={d} prefill={d:.2}ms ttft={d:.2}ms decode={d:.2}ms speed={d:.2} tok/s | mtp={d} acc={d:.1}% dl={d:.2} lookup={d}/{d}\n",
            .{ st.prompt_tokens, st.generated_tokens, st.prefill_ms, st.ttft_ms, st.decode_ms, tps, mtp, acc_pct, dl, st.lookup_steps, st.spec_steps },
        );
        print_token_csv("TOKENS:", out_tokens_buf[0..st.generated_tokens]);
        if (need_tokenizer) print_decoded(&tokenizer, out_tokens_buf[0..st.generated_tokens]);
        return 0;
    }

    if (std.mem.eql(u8, command, "kld")) {
        const cur_steps = tiger.alloc_host_zeroed(kld.Step, kld.steps_max);
        defer tiger.free_host_slice(kld.Step, cur_steps);
        const ref_steps = tiger.alloc_host_zeroed(kld.Step, kld.steps_max);
        defer tiger.free_host_slice(kld.Step, ref_steps);
        const logits_buf = tiger.alloc_host_zeroed(f32, constants.vocab_unpadded_count);
        defer tiger.free_host_slice(f32, logits_buf);

        const got = pp2_engine.capture_kld(prompt_ids_buf[0..prompt_len], kld_steps_clamped, kld_topk_clamped, cur_steps, logits_buf);
        tiger.assert(got == kld_steps_clamped);

        tiger.print_stdout(
            "[kld] layout={s} steps={d} topk={d} vocab={d} prompt={d} teacher-forced=on\n",
            .{ pp2.getLayout().name(), got, kld_topk_clamped, constants.vocab_unpadded_count, prompt_len },
        );

        if (kld_out.len > 0) {
            const fd = open_truncate(kld_out) orelse {
                tiger.print_stderr("[kld] cannot open --kld-out '{s}' for writing\n", .{kld_out});
                return 1;
            };
            _ = kld.writeRef(fd, .{
                .topk = kld_topk_clamped,
                .vocab = constants.vocab_unpadded_count,
                .steps = @intCast(got),
                .layout = pp2.getLayout().name(),
            }, cur_steps[0..got]);
            _ = tiger.close(fd);
            tiger.print_stdout("[kld] wrote reference -> {s}\n", .{kld_out});
        }

        if (kld_ref.len > 0) {
            const ref_bytes = file_size_bytes(kld_ref) orelse {
                tiger.print_stderr("[kld] cannot open --kld-ref '{s}'\n", .{kld_ref});
                return 1;
            };
            if (ref_bytes == 0 or ref_bytes > tokens_file_bytes_max) {
                tiger.print_stderr("[kld] --kld-ref '{s}' is {d} bytes; expected 1..{d}\n", .{ kld_ref, ref_bytes, tokens_file_bytes_max });
                return 1;
            }
            const ref_buf = tiger.alloc_host_zeroed(u8, ref_bytes);
            defer tiger.free_host_slice(u8, ref_buf);
            const loaded = read_file_into(kld_ref, ref_buf) orelse {
                tiger.print_stderr("[kld] cannot read --kld-ref '{s}'\n", .{kld_ref});
                return 1;
            };
            if (loaded.len != ref_bytes) {
                tiger.print_stderr("[kld] --kld-ref '{s}' changed while reading\n", .{kld_ref});
                return 1;
            }
            var ref_header: kld.Header = .{};
            const ref_count = kld.parseRef(loaded, &ref_header, ref_steps) catch |err| {
                tiger.print_stderr("[kld] --kld-ref '{s}' is not a kld reference ({s})\n", .{ kld_ref, @errorName(err) });
                return 1;
            };
            if (ref_header.vocab != constants.vocab_unpadded_count) {
                tiger.print_stderr(
                    "[kld] --kld-ref vocab={d} but this binary's vocabulary is {d}; refusing to compare\n",
                    .{ ref_header.vocab, constants.vocab_unpadded_count },
                );
                return 1;
            }
            if (ref_count != got) {
                tiger.print_stderr(
                    "[kld] --kld-ref has {d} steps, this run has {d}; rerun with --kld-steps {d}\n",
                    .{ ref_count, got, ref_count },
                );
                return 1;
            }
            if (ref_header.topk != kld_topk_clamped) {
                tiger.print_stdout(
                    "[kld] note: ref topk={d} vs run topk={d}; the comparison uses each side's own top-k\n",
                    .{ ref_header.topk, kld_topk_clamped },
                );
            }

            const same_layout = std.mem.eql(u8, ref_header.layout, pp2.getLayout().name());
            if (same_layout) {
                tiger.print_stdout(
                    "[kld] WARNING ref layout == current layout ({s}): this measures run-to-run noise, not a layout difference\n",
                    .{ref_header.layout},
                );
            }
            const kl_scratch = tiger.alloc_host_zeroed(f64, kld.steps_max);
            defer tiger.free_host_slice(f64, kl_scratch);
            var summary = kld.compare(ref_steps[0..ref_count], cur_steps[0..got], constants.vocab_unpadded_count, kl_scratch);
            summary.same_layout = same_layout;
            tiger.print_stdout(
                "[kld] KLD(ref={s} || cur={s}) mean={d:.6} median={d:.6} p95={d:.6} max={d:.6} nats/token\n",
                .{ ref_header.layout, pp2.getLayout().name(), summary.kld_mean, summary.kld_median, summary.kld_p95, summary.kld_max },
            );
            tiger.print_stdout(
                "[kld] top-1 agreement={d}/{d} ({d:.2}%) | max mass outside both top-k sets={e:.2} | basis=PP2 layout vs PP2 layout (this fork has no BF16 reference)\n",
                .{ summary.top1_agree, summary.steps, summary.top1_agree_pct, summary.max_tail_mass },
            );
        }
        return 0;
    }

    if (std.mem.eql(u8, command, "bench")) {
        const clamped_runs: usize = @min(@max(runs, 1), bench_runs_max);
        // One throw-away warmup run, which is what captures the CUDA graph. Its
        // prefill must not be measured, and its leftover context must not make
        // run 1 look cheaper or dearer than the other runs: reset afterwards.
        if (pp2_enabled) {
            const warm = pp2_engine.generate_pp2(prompt_ids_buf[0..prompt_len], @min(32, max_tokens), out_tokens_buf, null, null);
            if (warm.prompt_exceeds_context) return 1;
            pp2_engine.reset_context();
        } else {
            const warm = engine.generate(prompt_ids_buf[0..prompt_len], @min(32, max_tokens), mtp, out_tokens_buf, null, null);
            if (warm.prompt_exceeds_context) return 1;
            engine.reset_context();
        }

        var speeds: [bench_runs_max]f64 = undefined;
        var prefills: [bench_runs_max]f64 = undefined;
        var last_acc: f64 = 0.0;
        var last_dl: f64 = 1.0;
        var sample_len: usize = 0;
        const sample_tokens = tiger.alloc_host_zeroed(i32, @max(max_tokens, 64));
        defer tiger.free_host_slice(i32, sample_tokens);

        var r: usize = 0;
        while (r < clamped_runs) : (r += 1) {
            const st = if (pp2_enabled)
                pp2_engine.generate_pp2(prompt_ids_buf[0..prompt_len], max_tokens, out_tokens_buf, null, null)
            else
                engine.generate(prompt_ids_buf[0..prompt_len], max_tokens, mtp, out_tokens_buf, null, null);
            if (st.prompt_exceeds_context) return 1;
            const dec_toks: f64 = @floatFromInt(if (st.generated_tokens > 0) st.generated_tokens - 1 else 0);
            const tps: f64 = if (st.decode_ms > 0.0) (dec_toks * 1000.0 / st.decode_ms) else 0.0;
            const acc: f64 = if (st.total_drafts > 0) (100.0 * @as(f64, @floatFromInt(st.total_accepted)) / @as(f64, @floatFromInt(st.total_drafts))) else 0.0;
            const dl: f64 = if (st.spec_steps > 0) (dec_toks / @as(f64, @floatFromInt(st.spec_steps))) else 1.0;
            speeds[r] = tps;
            prefills[r] = st.prefill_ms;
            last_acc = acc;
            last_dl = dl;
            if (r == 0) {
                sample_len = st.generated_tokens;
                @memcpy(sample_tokens[0..sample_len], out_tokens_buf[0..sample_len]);
            }
            tiger.print_stdout(
                "  run {d}/{d}: gen={d} prefill={d:.2}ms decode={d:.2}ms speed={d:.2} tok/s (acc={d:.1}% dl={d:.2})\n",
                .{ r + 1, clamped_runs, st.generated_tokens, st.prefill_ms, st.decode_ms, tps, acc, dl },
            );
        }

        const median: f64 = median_of(speeds[0..clamped_runs]);
        const prefill_median: f64 = median_of(prefills[0..clamped_runs]);
        var prefill_min: f64 = prefills[0];
        var prefill_max: f64 = prefills[0];
        for (prefills[0..clamped_runs]) |pf| {
            prefill_min = @min(prefill_min, pf);
            prefill_max = @max(prefill_max, pf);
        }

        tiger.print_stdout(
            "MEDIAN: {d:.2} tok/s | min={d:.2} max={d:.2} | prefill={d:.2}ms prefill_min={d:.2}ms prefill_max={d:.2}ms | acc={d:.1}% dl={d:.2} | mode={s} mtp={d} graph={d}\n",
            .{ median, speeds[0], speeds[clamped_runs - 1], prefill_median, prefill_min, prefill_max, last_acc, last_dl, quant_mode.name(), mtp, @as(u8, if (use_graphs) 1 else 0) },
        );
        print_token_csv("TOKENS:", sample_tokens[0..sample_len]);
        if (need_tokenizer) print_decoded(&tokenizer, sample_tokens[0..sample_len]);
        return 0;
    }

    tiger.print_stderr("Unknown command '{s}'\n", .{command});
    return 1;
}

/// Median of a small (<= bench_runs_max) sample. Sorts a copy, so callers keep
/// their run order; odd n takes the middle element, even n the mean of the two.
fn median_of(values: []f64) f64 {
    tiger.assert(values.len > 0);
    var sorted: [bench_runs_max]f64 = undefined;
    @memcpy(sorted[0..values.len], values);
    var si: usize = 1;
    while (si < values.len) : (si += 1) {
        const v = sorted[si];
        var sj: usize = si;
        while (sj > 0 and sorted[sj - 1] > v) : (sj -= 1) sorted[sj] = sorted[sj - 1];
        sorted[sj] = v;
    }
    return if (values.len % 2 == 1)
        sorted[values.len / 2]
    else
        0.5 * (sorted[values.len / 2 - 1] + sorted[values.len / 2]);
}

fn parse_mode(s: []const u8) constants.QuantMode {
    if (std.mem.eql(u8, s, "exact")) return .exact;
    if (std.mem.eql(u8, s, "fp8")) return .fp8;
    if (std.mem.eql(u8, s, "nvfp4")) return .nvfp4;
    tiger.print_stderr("Unknown mode '{s}' (expected exact|fp8|nvfp4)\n", .{s});
    @panic("Invalid quantization mode");
}

fn parse_csv_tokens(csv: []const u8, out: []i32, overflow: *bool) usize {
    overflow.* = false;
    var count: usize = 0;
    var pos: usize = 0;
    var digits: usize = 0;
    while (pos < csv.len) {
        while (pos < csv.len and (csv[pos] == ',' or csv[pos] == ' ' or csv[pos] == '\n' or csv[pos] == '\r' or csv[pos] == '\t')) : (pos += 1) {}
        if (pos >= csv.len) break;
        const start = pos;
        while (pos < csv.len and csv[pos] != ',' and csv[pos] != ' ' and csv[pos] != '\n' and csv[pos] != '\r' and csv[pos] != '\t') : (pos += 1) {}
        if (std.fmt.parseInt(i32, csv[start..pos], 10)) |v| {
            digits += 1;
            if (count < out.len) {
                out[count] = v;
                count += 1;
            }
        } else |_| {}
    }
    // Valid integers beyond the destination buffer mean the caller was about to
    // run a silently shortened prompt; report it instead of returning `count`.
    overflow.* = digits > out.len;
    return count;
}

/// Byte length of `path`, or null if it cannot be opened or seeked.
fn file_size_bytes(path: []const u8) ?usize {
    var pz: [1024]u8 = undefined;
    if (path.len == 0 or path.len >= pz.len) return null;
    @memcpy(pz[0..path.len], path);
    pz[path.len] = 0;
    const fd = tiger.open(@ptrCast(&pz), tiger.O_RDONLY);
    if (fd < 0) return null;
    defer _ = tiger.close(fd);
    const end = tiger.lseek(fd, 0, tiger.SEEK_END);
    if (end < 0) return null;
    return @intCast(end);
}

/// Create/truncate `path` for writing, or null when it cannot be opened.
fn open_truncate(path: []const u8) ?i32 {
    var pz: [1024]u8 = undefined;
    if (path.len == 0 or path.len >= pz.len) return null;
    @memcpy(pz[0..path.len], path);
    pz[path.len] = 0;
    const fd = tiger.open(@ptrCast(&pz), tiger.O_WRONLY | tiger.O_CREAT | tiger.O_TRUNC, @as(c_uint, 0o644));
    if (fd < 0) return null;
    return fd;
}

fn read_file_into(path: []const u8, buf: []u8) ?[]const u8 {
    var pz: [1024]u8 = undefined;
    if (path.len >= pz.len) return null;
    @memcpy(pz[0..path.len], path);
    pz[path.len] = 0;
    const fd = tiger.open(@ptrCast(&pz), tiger.O_RDONLY);
    if (fd < 0) return null;
    defer _ = tiger.close(fd);
    var total: usize = 0;
    var iter: u32 = 0;
    while (total < buf.len and iter < 4096) : (iter += 1) {
        const n = tiger.read(fd, buf[total..].ptr, buf.len - total);
        if (n <= 0) break;
        total += @intCast(n);
    }
    return buf[0..total];
}

fn print_token_csv(prefix: []const u8, tokens: []const i32) void {
    tiger.write_fd_all(1, prefix);
    var chunk: [4096]u8 = undefined;
    var w = tiger.ByteWriter.init(&chunk);
    for (tokens, 0..) |tok, idx| {
        if (w.remaining() < 24) {
            tiger.write_fd_all(1, w.slice());
            w.reset();
        }
        w.append_fmt("{s}{d}", .{ if (idx == 0) " " else ",", tok });
    }
    w.append_byte('\n');
    tiger.write_fd_all(1, w.slice());
}

fn print_decoded(tok: *const tokenizer_mod.Tokenizer, tokens: []const i32) void {
    tiger.write_fd_all(1, "\n--- DECODED OUTPUT ---\n");
    for (tokens) |tid| {
        const bytes = tok.decode_token_bytes(tid, false);
        if (bytes.len > 0) tiger.write_fd_all(1, bytes);
    }
    tiger.write_fd_all(1, "\n----------------------\n");
}

fn print_usage() void {
    tiger.write_fd_all(
        2,
        "squid5090 — TigerStyle Zig + Blackwell CUDA Inference Engine & OpenAI Server for Inkling-2-Mini\n\n" ++
            "Usage:\n" ++
            "  squid5090 serve    <model_dir> [--host 0.0.0.0] [--port 8000] [--mode nvfp4|fp8|exact] [--kv auto|bf16|fp8|q4] [--ctx 65536] [--mtp 7] [--spec-threshold 0.80] [--temp 1.0] [--top-p 0.95] [--top-k 0] [--keep-history-thinking] [--ablation PATH] [--model-name inkling-2-mini] [--effort none] [--api-key KEY] [--pp2]\n" ++
            "  squid5090 generate <model_dir> (--prompt TEXT | --tokens CSV | --tokens-file PATH) [--mode nvfp4] [--kv auto] [--mtp 7] [--spec-threshold 0.80] [--temp 0.0] [--top-p 0.95] [--top-k 0] [--seed N] [--ablation PATH] [--max-tokens 512] [--ctx 8192] [--pp2]\n" ++
            "  squid5090 bench    <model_dir> (--prompt TEXT | --tokens CSV | --tokens-file PATH) [--mode nvfp4] [--kv auto] [--mtp 7] [--spec-threshold 0.80] [--ablation PATH] [--max-tokens 512] [--runs 6] [--ctx 8192] [--pp2]\n" ++
            "  squid5090 kld      <model_dir> (--tokens CSV | --tokens-file PATH) --pp2 [--pp2-layout reverse|12:12] [--kld-steps 32] [--kld-topk 32] (--kld-out PATH | --kld-ref PATH | both)\n" ++
            "      Records (--kld-out) or scores (--kld-ref) the top-k next-token distribution at every\n" ++
            "      position of the token list, teacher-forced with the CSV's own tokens, and reports\n" ++
            "      mean/median/p95 KLD plus top-1 agreement. NOTE: this fork cannot produce the upstream\n" ++
            "      single-GPU BF16 reference (the `logits`/`kld` commands were dropped, and exact weights\n" ++
            "      do not fit in one 16 GiB card), so a --kld-ref file is recorded by the same binary in\n" ++
            "      the OTHER PP2 layout (default: record on 12:12, score on reverse). The number is\n" ++
            "      layout-vs-layout divergence, not quantised-vs-BF16 loss. KLD is exact over the union\n" ++
            "      of both top-k sets and treats the rest of the vocabulary as one bin whose weight is\n" ++
            "      printed as `max mass outside both top-k sets`.\n" ++
            "      Requires at least --kld-steps+1 prompt tokens; --ctx must exceed the token count.\n" ++
            "  squid5090 longctx  <model_dir> [--mode nvfp4] [--kv fp8|q4|bf16] [--ctx 1048576] [--pp2 [--pp2-layout 12:12|reverse]] [--prompt TEXT|--tokens CSV|--tokens-file PATH]\n" ++
            "      Without --pp2: decode-at-position scaling table (single GPU). With --pp2: prefill-only fill of\n" ++
            "      prompt tokens (or a synthetic filler of --ctx-1 tokens), one line + one JSON object per chunk,\n" ++
            "      then a summary with total and first/last-chunk tok/s, peak VRAM per GPU and the prefill path.\n" ++
            "  squid5090 recall   <model_dir> --pp2 [--pp2-layout 12:12|reverse] [--ctx 1048576] [--depths 1024,65536,...] [--refill] [--markers-out PATH] [--max-tokens 24]\n" ++
            "      Long-context retrieval check: fills a token-dense haystack with one unique RECALL-<depth>-<hex>\n" ++
            "      marker per requested token depth, verifies each device/visit KV population, then queries every\n" ++
            "      marker separately (greedy) and prints per-depth hit/miss plus the ground truth sidecar.\n" ++
            "  squid5090 tokenize <model_dir> --prompt TEXT [--raw]\n" ++
            "  squid5090 gpuid    <model_dir|->\n",
    );
}

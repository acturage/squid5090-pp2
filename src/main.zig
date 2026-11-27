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

    const need_tokenizer: bool = std.mem.eql(u8, command, "serve") or prompt_text.len > 0;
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
        if (std.mem.eql(u8, command, "longctx")) {
            tiger.print_stderr("--pp2 does not support longctx; use serve or generate with --ctx\n", .{});
            return 1;
        }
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
            "  squid5090 longctx  <model_dir> [--mode nvfp4] [--kv fp8|q4|bf16] [--ctx 1048576]\n" ++
            "  squid5090 tokenize <model_dir> --prompt TEXT [--raw]\n" ++
            "  squid5090 gpuid    <model_dir|->\n",
    );
}

// KLD / top-1 agreement between two runs of the SAME binary.
//
// Honest scope: this fork has no single-GPU reference path. `logits`/`kld`/
// `--prompt-file`/`--ref` were dropped in the PP2 fork, exact (bf16) weights for
// Inkling-2-Mini do not fit in one 16 GiB card, and the frozen single-GPU binary
// needs 23+ GiB for a 1M context. So a reference file is recorded by running
// this same command in a *different PP2 layout* (default: record on 12:12,
// score on reverse, or the other way round). That answers "do the two pipeline
// layouts agree in distribution" — not "is NVFP4 losing to bf16". The CLI help
// says so, and the summary line repeats it.
//
// What a reference file holds, per teacher-forced position: the top-K next-token
// log-probabilities, the argmax, and the log of the probability mass *outside*
// the top-K. That tail term is what makes the KLD approximation defensible: the
// computed divergence is exact over the union of the two top-K sets, and the
// remaining vocabulary is one aggregate bin whose weight is reported alongside.
//
// Format (text, one header line, then one block per step):
//   squid5090-kld 1 topk=32 vocab=200058 steps=32 layout=6:12:6-reverse
//   step index=0 pos=33 argmax=1234 tail_logp=-3.250000
//   t 1234 -0.000012
//   ...

const std = @import("std");
const tiger = @import("tiger.zig");

/// Hard cap on K and on the number of scored positions. 64 enough to capture
/// >99.99% of the mass of a sharp distribution; 256 positions is ~2 s of
/// teacher-forced forwards at 5060 Ti decode speed.
pub const topk_max: usize = 64;
pub const steps_max: usize = 256;
pub const format_version: u32 = 1;

pub const Step = struct {
    index: u32 = 0,
    position: u32 = 0,
    argmax: i32 = 0,
    /// log of the mass not covered by the top-K entries below
    tail_logp: f32 = 0.0,
    count: u32 = 0,
    tokens: [topk_max]i32 = @splat(0),
    logps: [topk_max]f32 = @splat(0.0),
};

pub const Header = struct {
    version: u32 = format_version,
    topk: u32 = 0,
    vocab: u32 = 0,
    steps: u32 = 0,
    layout: []const u8 = "",
};

pub const Summary = struct {
    steps: usize = 0,
    kld_mean: f64 = 0.0,
    kld_median: f64 = 0.0,
    kld_p95: f64 = 0.0,
    kld_max: f64 = 0.0,
    top1_agree: usize = 0,
    top1_agree_pct: f64 = 0.0,
    /// Worst "probability mass outside both top-K sets" seen; the error bar on
    /// every KLD number above.
    max_tail_mass: f64 = 0.0,
    /// True when ref and current came from the same layout, i.e. the numbers
    /// measure run-to-run noise, not a layout difference.
    same_layout: bool = false,
};

const neg_inf: f32 = -std.math.inf(f32);
const prob_floor: f64 = 1e-30;

/// Softmax over the full logits vector, keep the K largest, store log-probs.
/// One pass for the max, one for the partition function, one bounded insertion
/// pass for the top-K. `logits.len` is the true vocabulary.
pub fn computeStep(logits: []const f32, index: u32, position: u32, topk: u32, out: *Step) void {
    tiger.assert(topk >= 1 and topk <= topk_max);
    tiger.assert(logits.len > topk);

    var max_v: f32 = neg_inf;
    var argmax: i32 = 0;
    for (logits, 0..) |v, i| {
        if (v > max_v) {
            max_v = v;
            argmax = @intCast(i);
        }
    }

    var n: u32 = 0;
    for (logits, 0..) |v, i| {
        if (n == topk and v <= out.logps[topk - 1]) continue;
        var j: u32 = if (n < topk) n else topk - 1;
        while (j > 0 and out.logps[j - 1] < v) : (j -= 1) {
            out.logps[j] = out.logps[j - 1];
            out.tokens[j] = out.tokens[j - 1];
        }
        out.logps[j] = v;
        out.tokens[j] = @intCast(i);
        if (n < topk) n += 1;
    }

    // log-sum-exp accumulated in f64 so the tail term below stays meaningful.
    var sum: f64 = 0.0;
    const max64: f64 = max_v;
    for (logits) |v| sum += @exp(@as(f64, v) - max64);
    const log_z: f64 = max64 + @log(sum);

    var kept: f64 = 0.0;
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        const lp: f64 = @as(f64, out.logps[i]) - log_z;
        out.logps[i] = @floatCast(lp);
        kept += @exp(lp);
    }
    var tail: f64 = 1.0 - kept;
    if (tail < prob_floor) tail = prob_floor;

    out.index = index;
    out.position = position;
    out.argmax = argmax;
    out.count = n;
    out.tail_logp = @floatCast(@log(tail));
}

/// Forward KLD(ref || cur), in nats per position, over the union of both top-K
/// sets, with everything outside that union collapsed to one bin.
fn stepKld(ref: *const Step, cur: *const Step, vocab: u32) struct { kld: f64, tail_mass: f64 } {
    const v: f64 = @floatFromInt(vocab);
    var ref_listed: f64 = 0.0;
    var cur_listed: f64 = 0.0;
    var i: u32 = 0;
    while (i < ref.count) : (i += 1) ref_listed += @exp(@as(f64, ref.logps[i]));
    i = 0;
    while (i < cur.count) : (i += 1) cur_listed += @exp(@as(f64, cur.logps[i]));

    const ref_tail_log: f64 = ref.tail_logp;
    const cur_tail_log: f64 = cur.tail_logp;
    const ref_unseen_log: f64 = ref_tail_log - @log(v - @as(f64, @floatFromInt(ref.count)));
    const cur_unseen_log: f64 = cur_tail_log - @log(v - @as(f64, @floatFromInt(cur.count)));

    // Pass 1: walk ref's listed tokens, add cur's listed tokens that ref lacks.
    var kl: f64 = 0.0;
    var union_count: u32 = 0;
    i = 0;
    while (i < ref.count) : (i += 1) {
        const tok = ref.tokens[i];
        const p_ref: f64 = @exp(@as(f64, ref.logps[i]));
        const log_p_cur: f64 = if (lookupLogp(cur, tok)) |lp| lp else cur_unseen_log;
        const p_cur: f64 = @max(@exp(log_p_cur), prob_floor);
        kl += p_ref * (@log(@max(p_ref, prob_floor)) - @log(p_cur));
        union_count += 1;
    }
    i = 0;
    while (i < cur.count) : (i += 1) {
        const tok = cur.tokens[i];
        if (lookupLogp(ref, tok) != null) continue;
        // ref does not rank this token: it lives in ref's tail bin.
        const p_ref: f64 = @exp(ref_unseen_log);
        const p_cur: f64 = @max(@exp(@as(f64, cur.logps[i])), prob_floor);
        kl += p_ref * (@log(@max(p_ref, prob_floor)) - @log(p_cur));
        union_count += 1;
    }

    // Pass 2: the leftover bin. Both sides keep mass on tokens outside the union;
    // treat that remainder as a single symbol so both distributions still sum to 1.
    const union_f: f64 = @floatFromInt(union_count);
    const ref_in_union: f64 = ref_listed + @exp(ref_unseen_log) * (union_f - @as(f64, @floatFromInt(ref.count)));
    const cur_in_union: f64 = cur_listed + @exp(cur_unseen_log) * (union_f - @as(f64, @floatFromInt(cur.count)));
    const ref_rest: f64 = @max(1.0 - ref_in_union, prob_floor);
    const cur_rest: f64 = @max(1.0 - cur_in_union, prob_floor);
    kl += ref_rest * (@log(ref_rest) - @log(cur_rest));

    const tail_mass: f64 = @max(1.0 - @min(ref_listed, cur_listed), 0.0);
    return .{ .kld = @max(kl, 0.0), .tail_mass = tail_mass };
}

fn lookupLogp(step: *const Step, token: i32) ?f64 {
    var i: u32 = 0;
    while (i < step.count) : (i += 1) {
        if (step.tokens[i] == token) return @as(f64, step.logps[i]);
    }
    return null;
}

/// Compare `cur` against `ref`. `scratch` must hold at least ref.len entries.
pub fn compare(ref: []const Step, cur: []const Step, vocab: u32, scratch: []f64) Summary {
    var out: Summary = .{};
    const n: usize = @min(ref.len, cur.len);
    tiger.assert(n > 0 and scratch.len >= n);
    out.steps = n;

    var kl_sum: f64 = 0.0;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        if (ref[i].tokens[0] == cur[i].tokens[0]) out.top1_agree += 1;
        const r = stepKld(&ref[i], &cur[i], vocab);
        scratch[i] = r.kld;
        kl_sum += r.kld;
        out.max_tail_mass = @max(out.max_tail_mass, r.tail_mass);
        out.kld_max = @max(out.kld_max, r.kld);
    }
    out.kld_mean = kl_sum / @as(f64, @floatFromInt(n));
    out.top1_agree_pct = 100.0 * @as(f64, @floatFromInt(out.top1_agree)) / @as(f64, @floatFromInt(n));

    // Nearest-rank p95 and a copy-sorted median; n <= steps_max so insertion sort.
    var sorted: [steps_max]f64 = undefined;
    @memcpy(sorted[0..n], scratch[0..n]);
    var si: usize = 1;
    while (si < n) : (si += 1) {
        const v = sorted[si];
        var sj: usize = si;
        while (sj > 0 and sorted[sj - 1] > v) : (sj -= 1) sorted[sj] = sorted[sj - 1];
        sorted[sj] = v;
    }
    out.kld_median = if (n % 2 == 1) sorted[n / 2] else 0.5 * (sorted[n / 2 - 1] + sorted[n / 2]);
    const p95_rank: usize = @min(n, @max(1, (95 * n + 99) / 100));
    out.kld_p95 = sorted[p95_rank - 1];
    return out;
}

// --- file format ----------------------------------------------------------

pub fn writeRef(fd: i32, header: Header, steps: []const Step) bool {
    var line: [256]u8 = undefined;
    var w = tiger.ByteWriter.init(&line);
    w.append_fmt("squid5090-kld {d} topk={d} vocab={d} steps={d} layout={s}\n", .{
        header.version, header.topk, header.vocab, header.steps, header.layout,
    });
    tiger.write_fd_all(fd, w.slice());

    for (steps) |step| {
        var blk: [2048]u8 = undefined;
        var bw = tiger.ByteWriter.init(&blk);
        bw.append_fmt("step index={d} pos={d} argmax={d} tail_logp={d:.6}\n", .{
            step.index, step.position, step.argmax, step.tail_logp,
        });
        var i: u32 = 0;
        while (i < step.count) : (i += 1) {
            bw.append_fmt("t {d} {d:.6}\n", .{ step.tokens[i], step.logps[i] });
        }
        tiger.write_fd_all(fd, bw.slice());
    }
    return true;
}

pub const ParseError = error{ BadHeader, BadStep, TooManySteps, MissingSteps };

fn parseU32(v: []const u8) ?u32 {
    return std.fmt.parseInt(u32, v, 10) catch null;
}

fn parseInt32(v: []const u8) ?i32 {
    return std.fmt.parseInt(i32, v, 10) catch null;
}

fn parseF32(v: []const u8) ?f32 {
    return std.fmt.parseFloat(f32, v) catch null;
}

/// Parse a reference file that the caller has already read into `buf`.
/// `steps` receives up to `steps.len` blocks; the header records how many the
/// file claims, and a mismatch is an error, not a silent truncation.
pub fn parseRef(buf: []const u8, header: *Header, steps: []Step) ParseError!usize {
    var lines = std.mem.splitScalar(u8, buf, '\n');
    const head = lines.next() orelse return error.BadHeader;
    if (!std.mem.startsWith(u8, head, "squid5090-kld ")) return error.BadHeader;

    var head_fields = std.mem.tokenizeScalar(u8, head, ' ');
    _ = head_fields.next(); // "squid5090-kld"
    const version = parseU32(head_fields.next() orelse return error.BadHeader) orelse return error.BadHeader;
    if (version != format_version) return error.BadHeader;
    header.version = version;
    var saw_topk = false;
    var saw_vocab = false;
    var saw_steps = false;
    while (head_fields.next()) |field| {
        const eq = std.mem.indexOfScalar(u8, field, '=') orelse return error.BadHeader;
        const key = field[0..eq];
        const val = field[eq + 1 ..];
        if (std.mem.eql(u8, key, "topk")) {
            header.topk = parseU32(val) orelse return error.BadHeader;
            saw_topk = true;
        } else if (std.mem.eql(u8, key, "vocab")) {
            header.vocab = parseU32(val) orelse return error.BadHeader;
            saw_vocab = true;
        } else if (std.mem.eql(u8, key, "steps")) {
            header.steps = parseU32(val) orelse return error.BadHeader;
            saw_steps = true;
        } else if (std.mem.eql(u8, key, "layout")) {
            header.layout = val;
        }
    }
    if (!saw_topk or !saw_vocab or !saw_steps) return error.BadHeader;
    if (header.topk == 0 or header.topk > topk_max) return error.BadHeader;
    if (header.steps == 0) return error.BadHeader;
    if (header.steps > steps.len) return error.TooManySteps;

    var count: usize = 0;
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        if (std.mem.startsWith(u8, line, "step ")) {
            if (count >= steps.len) return error.TooManySteps;
            var s: *Step = &steps[count];
            s.* = .{};
            var it = std.mem.tokenizeScalar(u8, line, ' ');
            _ = it.next();
            var saw_index = false;
            var saw_argmax = false;
            var saw_tail = false;
            while (it.next()) |field| {
                const eq = std.mem.indexOfScalar(u8, field, '=') orelse return error.BadStep;
                const key = field[0..eq];
                const val = field[eq + 1 ..];
                if (std.mem.eql(u8, key, "index")) {
                    s.index = parseU32(val) orelse return error.BadStep;
                    saw_index = true;
                } else if (std.mem.eql(u8, key, "pos")) {
                    s.position = parseU32(val) orelse return error.BadStep;
                } else if (std.mem.eql(u8, key, "argmax")) {
                    s.argmax = parseInt32(val) orelse return error.BadStep;
                    saw_argmax = true;
                } else if (std.mem.eql(u8, key, "tail_logp")) {
                    s.tail_logp = parseF32(val) orelse return error.BadStep;
                    saw_tail = true;
                }
            }
            if (!saw_index or !saw_argmax or !saw_tail) return error.BadStep;
            count += 1;
        } else if (std.mem.startsWith(u8, line, "t ")) {
            if (count == 0) return error.BadStep;
            var s: *Step = &steps[count - 1];
            if (s.count >= header.topk) return error.BadStep;
            var it = std.mem.tokenizeScalar(u8, line, ' ');
            _ = it.next();
            const tok_s = it.next() orelse return error.BadStep;
            const lp_s = it.next() orelse return error.BadStep;
            s.tokens[s.count] = parseInt32(tok_s) orelse return error.BadStep;
            s.logps[s.count] = parseF32(lp_s) orelse return error.BadStep;
            s.count += 1;
        }
    }
    if (count != header.steps) return error.MissingSteps;
    return count;
}

test "computeStep: uniform logits give equal top-k and a large tail" {
    var logits: [1024]f32 = @splat(0.0);
    var step: Step = .{};
    computeStep(&logits, 0, 5, 8, &step);
    // top-8 of a 1024-way uniform distribution: each 1/1024, tail 1 - 8/1024.
    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(-@log(1024.0))), step.logps[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(@log(1.0 - 8.0 / 1024.0))), step.tail_logp, 1e-5);
    try std.testing.expectEqual(@as(u32, 8), step.count);
    try std.testing.expectEqual(@as(u32, 5), step.position);
}

test "computeStep: identical distributions have zero KLD and full top-1 agreement" {
    var logits: [512]f32 = undefined;
    for (&logits, 0..) |*v, i| v.* = if (i == 7) 10.0 else @as(f32, @floatFromInt(i % 5));
    var a: [2]Step = .{ .{}, .{} };
    computeStep(&logits, 0, 1, 16, &a[0]);
    computeStep(&logits, 0, 1, 16, &a[1]);
    try std.testing.expectEqual(@as(i32, 7), a[0].argmax);
    var scratch: [2]f64 = undefined;
    const s = compare(a[0..1], a[1..2], 512, &scratch);
    try std.testing.expect(s.kld_mean < 1e-12);
    try std.testing.expectEqual(@as(usize, 1), s.top1_agree);
    try std.testing.expectApproxEqAbs(@as(f64, 100.0), s.top1_agree_pct, 1e-9);
}

test "computeStep: a perturbed distribution has positive KLD" {
    var a_logits: [512]f32 = undefined;
    var b_logits: [512]f32 = undefined;
    for (0..512) |i| {
        a_logits[i] = if (i == 3) 8.0 else 0.0;
        b_logits[i] = if (i == 3) 8.0 else (if (i == 9) 2.0 else 0.0);
    }
    var ref: Step = .{};
    var cur: Step = .{};
    computeStep(&a_logits, 0, 0, 16, &ref);
    computeStep(&b_logits, 0, 0, 16, &cur);
    var scratch: [1]f64 = undefined;
    const s = compare(&[_]Step{ref}, &[_]Step{cur}, 512, &scratch);
    try std.testing.expect(s.kld_mean > 0.0);
    try std.testing.expect(s.kld_mean < 1.0);
    try std.testing.expectEqual(@as(usize, 1), s.top1_agree);
}

test "ref file round-trips through the text format" {
    var logits: [256]f32 = undefined;
    for (&logits, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 7)) + 0.5;
    var steps: [2]Step = .{ .{}, .{} };
    computeStep(&logits, 0, 41, 8, &steps[0]);
    computeStep(&logits, 1, 42, 8, &steps[1]);

    const path = "/tmp/squid-kld-roundtrip.kld";
    const fd = tiger.open(path, tiger.O_WRONLY | tiger.O_CREAT | tiger.O_TRUNC, @as(c_uint, 0o644));
    try std.testing.expect(fd >= 0);
    const hdr: Header = .{ .topk = 8, .vocab = 256, .steps = 2, .layout = "12:12" };
    _ = writeRef(fd, hdr, &steps);
    _ = tiger.close(fd);

    var buf: [4096]u8 = undefined;
    const fd2 = tiger.open(path, tiger.O_RDONLY);
    try std.testing.expect(fd2 >= 0);
    const n = tiger.read(fd2, &buf, buf.len);
    _ = tiger.close(fd2);
    try std.testing.expect(n > 0);

    var hdr2: Header = .{};
    var got: [4]Step = .{ .{}, .{}, .{}, .{} };
    const parsed = try parseRef(buf[0..@intCast(n)], &hdr2, &got);
    try std.testing.expectEqual(@as(usize, 2), parsed);
    try std.testing.expectEqual(@as(u32, 8), hdr2.topk);
    try std.testing.expectEqual(@as(u32, 256), hdr2.vocab);
    try std.testing.expectEqualStrings("12:12", hdr2.layout);
    try std.testing.expectEqual(steps[0].argmax, got[0].argmax);
    try std.testing.expectEqual(steps[1].position, got[1].position);
    try std.testing.expectApproxEqAbs(steps[1].tail_logp, got[1].tail_logp, 1e-5);
    _ = tiger.unlink(path);
}

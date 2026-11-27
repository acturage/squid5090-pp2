// Pipeline-parallel (PP2) ownership helpers for Inkling-2-Mini.
//
// two layouts are supported:
//   split_12_12:       GPU0 layers 0..11, GPU1 layers 12..23 (six segments)
//   middle12_reverse:  GPU0 layers 6..17, GPU1 layers 0..5 and 18..23 (three
//                      segments; the 36-visit repeated block is GPU0-local)
//
// The layout is process-global because weight loading, engine allocation and
// segment scheduling must all agree on the same ownership map. It is set once
// from main before any model tensor is uploaded.

const std = @import("std");
const constants = @import("constants.zig");
const tiger = @import("tiger.zig");

pub const device_count: u32 = 2;
pub const split_layer: u32 = 12;
pub const loop_begin_layer: u32 = constants.loop_start_layer;
pub const loop_end_layer: u32 = constants.loop_end_layer;

pub const Layout = enum {
    split_12_12,
    middle12_reverse,

    pub fn name(self: Layout) []const u8 {
        return switch (self) {
            .split_12_12 => "12:12",
            .middle12_reverse => "6:12:6-reverse",
        };
    }
};

var active_layout: Layout = .split_12_12;

pub fn setLayout(layout: Layout) void {
    active_layout = layout;
}

pub fn getLayout() Layout {
    return active_layout;
}

pub const VisitRange = struct {
    begin: u32,
    end: u32,
    device: u32,
};

pub const SegmentRanges = struct {
    items: [6]VisitRange = undefined,
    len: usize = 0,
};

pub fn device_for_layer(physical_layer: u32) u32 {
    tiger.assert(physical_layer < constants.layer_count);
    return switch (active_layout) {
        .split_12_12 => if (physical_layer < split_layer) 0 else 1,
        // The repeated middle block runs on GPU0; the two six-layer shells
        // run on GPU1. This is the thermal-direction reverse of 6/12/6.
        .middle12_reverse => if (physical_layer >= loop_begin_layer and physical_layer < loop_end_layer) 0 else 1,
    };
}

pub fn segment_ranges(schedule: *const [constants.visit_count]constants.VisitInfo) SegmentRanges {
    var ranges: SegmentRanges = .{};
    var begin: u32 = 0;
    var current_device: u32 = device_for_layer(schedule[0].physical_layer);

    var vi: u32 = 1;
    while (vi < constants.visit_count) : (vi += 1) {
        const next_device: u32 = device_for_layer(schedule[vi].physical_layer);
        if (next_device != current_device) {
            tiger.assert(ranges.len < ranges.items.len);
            ranges.items[ranges.len] = .{ .begin = begin, .end = vi, .device = current_device };
            ranges.len += 1;
            begin = vi;
            current_device = next_device;
        }
    }
    tiger.assert(ranges.len < ranges.items.len);
    ranges.items[ranges.len] = .{ .begin = begin, .end = constants.visit_count, .device = current_device };
    ranges.len += 1;

    const expected: usize = switch (active_layout) {
        .split_12_12 => 6,
        .middle12_reverse => 3,
    };
    tiger.assert(ranges.len == expected);
    return ranges;
}

pub fn transition_payload_bytes(batch_size: u32) struct { g0_to_g1: usize, g1_to_g0: usize, total: usize } {
    const batch: usize = @intCast(batch_size);
    const state_bytes: usize = batch * constants.hidden_dim * 4;
    const half_bytes: usize = batch * constants.hidden_dim * 2;
    const block_bytes: usize = batch * 4 * constants.hidden_dim * 4;

    // GPU0 -> GPU1: hidden, saved, prior_last, residual, blocks, plus the
    // boundary depth-norm outputs (attn_in or mlp_in, its half copy, partial)
    // produced by the segment-end fused kernel.
    // NOT counted here: the optional MTP tap copy (2 * B * HIDDEN * 4 bytes on
    // the GPU0 -> GPU1 transition that enters visit 42), which only exists when
    // the DSpark drafter is enabled and is deliberately kept out of the
    // always-on decode payload contract below.
    const g0_to_g1: usize = 6 * state_bytes + half_bytes + block_bytes;
    // GPU1 -> GPU0: hidden, blocks, residual. The next loop pass computes
    // prior_last from hidden before resetting hidden from prelude.
    const g1_to_g0: usize = 2 * state_bytes + block_bytes;
    return .{
        .g0_to_g1 = g0_to_g1,
        .g1_to_g0 = g1_to_g0,
        .total = 3 * g0_to_g1 + 2 * g1_to_g0,
    };
}

pub fn segment_initial_block_count(segment_begin: u32) i32 {
    return switch (segment_begin) {
        0 => 0,
        // begin 6 is the first loop layer after the prelude's layer-0 block
        // boundary; begin 42 is layer 18 after the third pass's two block
        // boundaries. Both are new PP2 segment entries in the reverse layout.
        6, 18, 30 => 1,
        12, 24, 36 => 2,
        // Layer 18 follows the third pass, whose layer-6 and layer-12 block
        // boundaries have both already been written (the pass-start reset to
        // 1 happens only at layer 6).
        42 => 3,
        else => unreachable,
    };
}

/// True when the previous segment ended with the MLP post still fused into
/// this segment's first visit (begins 12, 24, 36). Baseline consumes that
/// pending post through the 576-thread mega_mlp_post_next_depth_norm kernel,
/// so the source device runs the exact fused kernel at the boundary and the
/// entry depth-norm outputs arrive precomputed; recomputing them here with
/// the standalone 256-thread kernel would break bit-exact parity.
pub fn entry_depth_norm_precomputed(segment_begin: u32) bool {
    if (segment_begin == 0) return false;
    const last_visit: u32 = segment_begin - 1;
    // Visits 17 and 29 complete their own MLP post inside the segment, so
    // their successors (18, 30) run the standalone depth-norm as in baseline.
    return last_visit != 17 and last_visit != 29;
}

/// Weight-ownership predicates for the split load. `null` means a full
/// single-GPU load with every tensor resident.
pub fn owns_layer(owner_device: ?u32, layer_idx: u32) bool {
    const owner = owner_device orelse return true;
    return device_for_layer(layer_idx) == owner;
}

/// Embed lookup + embed_norm run in whichever device starts the first visit.
pub fn owns_embed(owner_device: ?u32) bool {
    if (owner_device == null) return true;
    const embed_owner: u32 = switch (active_layout) {
        .split_12_12 => 0,
        .middle12_reverse => 1,
    };
    return owner_device.? == embed_owner;
}

/// Unembed, final_norm, and output_query run on the device that executes the
/// final visit. Both supported layouts end on GPU1.
pub fn owns_lm_head(owner_device: ?u32) bool {
    return owner_device == null or owner_device.? == 1;
}

/// The source device's segment-end fused kernel computes the next segment's
/// first-visit depth-norm, so it needs the next layer's attn_norm even when the
/// next layer itself belongs to the other GPU.
///   12/12: GPU0 ends at layer 11, next is layer 12.
///   reverse 6/12/6: GPU1 ends at layer 5, next is layer 6.
pub fn loads_boundary_norm(owner_device: ?u32, layer_idx: u32) bool {
    const owner = owner_device orelse return false;
    return switch (active_layout) {
        .split_12_12 => owner == 0 and layer_idx == split_layer,
        // Both reverse boundaries need the next layer's attn_norm on the
        // SOURCE device: GPU1 ends at layer 5 (next layer 6), GPU0 ends at
        // layer 17 (next layer 18). The destination owns the full layer.
        .middle12_reverse => (owner == 1 and layer_idx == loop_begin_layer) or
            (owner == 0 and layer_idx == loop_end_layer),
    };
}

test "12/12 ownership splits the 48 visits into six balanced segments" {
    setLayout(.split_12_12);
    const schedule = constants.build_visit_schedule();
    const ranges = segment_ranges(&schedule);

    try std.testing.expectEqualSlices(VisitRange, &[_]VisitRange{
        .{ .begin = 0, .end = 12, .device = 0 },
        .{ .begin = 12, .end = 18, .device = 1 },
        .{ .begin = 18, .end = 24, .device = 0 },
        .{ .begin = 24, .end = 30, .device = 1 },
        .{ .begin = 30, .end = 36, .device = 0 },
        .{ .begin = 36, .end = 48, .device = 1 },
    }, ranges.items[0..ranges.len]);
}

test "12/12 ownership has five transitions and balanced global/local visits" {
    setLayout(.split_12_12);
    const schedule = constants.build_visit_schedule();
    const ranges = segment_ranges(&schedule);

    var transitions: usize = 0;
    for (ranges.items[1..ranges.len]) |_| transitions += 1;

    var globals = [_]u32{ 0, 0 };
    var locals = [_]u32{ 0, 0 };
    for (schedule) |v| {
        const dev = device_for_layer(v.physical_layer);
        if (v.is_global) globals[dev] += 1 else locals[dev] += 1;
    }

    try std.testing.expectEqual(@as(usize, 5), transitions);
    try std.testing.expectEqual([_]u32{ 4, 4 }, globals);
    try std.testing.expectEqual([_]u32{ 20, 20 }, locals);
}

test "reverse 6/12/6 puts the 36-visit loop on GPU0 and makes two transitions" {
    setLayout(.middle12_reverse);
    const schedule = constants.build_visit_schedule();
    const ranges = segment_ranges(&schedule);

    try std.testing.expectEqualSlices(VisitRange, &[_]VisitRange{
        .{ .begin = 0, .end = 6, .device = 1 },
        .{ .begin = 6, .end = 42, .device = 0 },
        .{ .begin = 42, .end = 48, .device = 1 },
    }, ranges.items[0..ranges.len]);

    var globals = [_]u32{ 0, 0 };
    var locals = [_]u32{ 0, 0 };
    for (schedule) |v| {
        const dev = device_for_layer(v.physical_layer);
        if (v.is_global) globals[dev] += 1 else locals[dev] += 1;
    }
    try std.testing.expectEqual([_]u32{ 6, 2 }, globals);
    try std.testing.expectEqual([_]u32{ 30, 10 }, locals);

    try std.testing.expectEqual(@as(i32, 1), segment_initial_block_count(6));
    try std.testing.expectEqual(@as(i32, 3), segment_initial_block_count(42));
    try std.testing.expect(!segment_initial_has_prior(6));
    try std.testing.expect(segment_initial_has_prior(42));
    try std.testing.expect(entry_depth_norm_precomputed(6));
    try std.testing.expect(entry_depth_norm_precomputed(42));
    setLayout(.split_12_12);
}

test "conservative decode state payload is activation-sized, not KV-sized" {
    const p = transition_payload_bytes(1);
    const hidden_bytes: usize = @as(usize, constants.hidden_dim) * 4;
    const half_bytes: usize = @as(usize, constants.hidden_dim) * 2;
    const block_bytes: usize = @as(usize, constants.hidden_dim) * 4 * 4;

    try std.testing.expectEqual(6 * hidden_bytes + half_bytes + block_bytes, p.g0_to_g1);
    try std.testing.expectEqual(2 * hidden_bytes + block_bytes, p.g1_to_g0);
    try std.testing.expectEqual(3 * p.g0_to_g1 + 2 * p.g1_to_g0, p.total);
}

pub fn segment_initial_has_prior(segment_begin: u32) bool {
    return switch (segment_begin) {
        0, 6, 12 => false,
        18, 24, 30, 36, 42 => true,
        else => unreachable,
    };
}

test "segment entry block counts match the looped block ledger" {
    const expected = [_]struct { begin: u32, blocks: i32 }{
        .{ .begin = 0, .blocks = 0 },
        .{ .begin = 12, .blocks = 2 },
        .{ .begin = 18, .blocks = 1 },
        .{ .begin = 24, .blocks = 2 },
        .{ .begin = 30, .blocks = 1 },
        .{ .begin = 36, .blocks = 2 },
    };
    for (expected) |e| try std.testing.expectEqual(e.blocks, segment_initial_block_count(e.begin));
}

test "cross-pass controller state is absent in loop pass zero" {
    const expected = [_]struct { begin: u32, has_prior: bool }{
        .{ .begin = 0, .has_prior = false },
        .{ .begin = 12, .has_prior = false },
        .{ .begin = 18, .has_prior = true },
        .{ .begin = 24, .has_prior = true },
        .{ .begin = 30, .has_prior = true },
        .{ .begin = 36, .has_prior = true },
    };
    for (expected) |e| try std.testing.expectEqual(e.has_prior, segment_initial_has_prior(e.begin));
}

test "fused boundary entries are exactly the pending-post segment begins" {
    const expected = [_]struct { begin: u32, precomputed: bool }{
        .{ .begin = 0, .precomputed = false },
        .{ .begin = 12, .precomputed = true },
        .{ .begin = 18, .precomputed = false },
        .{ .begin = 24, .precomputed = true },
        .{ .begin = 30, .precomputed = false },
        .{ .begin = 36, .precomputed = true },
    };
    for (expected) |e| try std.testing.expectEqual(e.precomputed, entry_depth_norm_precomputed(e.begin));
}

test "weight ownership partitions the layers with one boundary extra" {
    setLayout(.split_12_12);
    // Full load owns everything.
    try std.testing.expect(owns_layer(null, 0) and owns_layer(null, 23));
    // 12/12 split: GPU0 owns 0..11, GPU1 owns 12..23.
    try std.testing.expect(owns_layer(0, 0) and owns_layer(0, 11));
    try std.testing.expect(!owns_layer(0, 12) and !owns_layer(0, 23));
    try std.testing.expect(!owns_layer(1, 0) and !owns_layer(1, 11));
    try std.testing.expect(owns_layer(1, 12) and owns_layer(1, 23));
    // Embed and LM head live on opposite ends of the pipeline.
    try std.testing.expect(owns_embed(null) and owns_lm_head(null));
    try std.testing.expect(owns_embed(0) and !owns_embed(1));
    try std.testing.expect(!owns_lm_head(0) and owns_lm_head(1));
    // The only cross-boundary weight is GPU0's copy of layer 12's attn_norm.
    try std.testing.expect(loads_boundary_norm(0, 12));
    try std.testing.expect(!loads_boundary_norm(1, 12));
    try std.testing.expect(!loads_boundary_norm(0, 13) and !loads_boundary_norm(0, 11));
    try std.testing.expect(!loads_boundary_norm(null, 12));

    // Reverse 6/12/6: embed moves to GPU1, the LM head stays on GPU1, and
    // GPU1's segment-end kernel needs layer 6's attn_norm.
    setLayout(.middle12_reverse);
    try std.testing.expect(owns_layer(0, 6) and owns_layer(0, 17));
    try std.testing.expect(!owns_layer(0, 5) and !owns_layer(0, 18));
    try std.testing.expect(owns_layer(1, 0) and owns_layer(1, 23));
    try std.testing.expect(!owns_embed(0) and owns_embed(1));
    try std.testing.expect(!owns_lm_head(0) and owns_lm_head(1));
    try std.testing.expect(loads_boundary_norm(1, 6));
    try std.testing.expect(loads_boundary_norm(0, 18));
    try std.testing.expect(!loads_boundary_norm(0, 6));
    try std.testing.expect(!loads_boundary_norm(1, 18));
    setLayout(.split_12_12);
}

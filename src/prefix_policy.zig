const std = @import("std");

pub const checkpoint_stride: u32 = 2048;
pub const checkpoint_margin: u32 = 256;
pub const checkpoint_alignment: u32 = 8;
pub const checkpoint_slots: usize = 4;
pub const cache_idle_ns: u64 = 600 * std.time.ns_per_s;

pub fn commonPrefix(previous: []const i32, prompt: []const i32) u32 {
    const limit = @min(previous.len, if (prompt.len > 0) prompt.len - 1 else 0);
    var i: usize = 0;
    while (i < limit and previous[i] == prompt[i]) : (i += 1) {}
    return @intCast(i);
}

pub fn checkpointTargets(prompt_len: u32, system_prefix: u32) [checkpoint_slots]u32 {
    var out: [checkpoint_slots]u32 = @splat(0);
    const aligned_system = (system_prefix / checkpoint_alignment) * checkpoint_alignment;
    if (aligned_system >= 128 and aligned_system < prompt_len) out[0] = aligned_system;
    if (prompt_len <= checkpoint_margin) return out;
    var pos = ((prompt_len - checkpoint_margin) / checkpoint_stride) * checkpoint_stride;
    var slot: usize = 1;
    while (slot < out.len and pos >= checkpoint_stride) : (slot += 1) {
        if (pos != out[0]) out[slot] = pos;
        if (pos < checkpoint_stride) break;
        pos -= checkpoint_stride;
    }
    return out;
}

pub fn bestCheckpoint(positions: [checkpoint_slots]u32, valid: [checkpoint_slots]bool, common: u32) ?usize {
    var best: ?usize = null;
    var best_pos: u32 = 0;
    for (positions, 0..) |pos, slot| {
        if (valid[slot] and pos > 0 and pos <= common and pos > best_pos) {
            best = slot;
            best_pos = pos;
        }
    }
    return best;
}

pub fn cacheExpired(now_ns: u64, last_used_ns: u64, idle_ns: u64) bool {
    return last_used_ns != 0 and now_ns - last_used_ns >= idle_ns;
}

test "common prefix handles append-only history and divergence" {
    const previous = [_]i32{ 10, 11, 12, 13, 14 };
    const appended = [_]i32{ 10, 11, 12, 13, 14, 15, 16 };
    const diverged = [_]i32{ 10, 11, 99, 13, 14, 15 };
    try std.testing.expectEqual(@as(u32, 5), commonPrefix(&previous, &appended));
    try std.testing.expectEqual(@as(u32, 2), commonPrefix(&previous, &diverged));
}

test "checkpoint targets keep system prefix and recent safe boundaries" {
    const targets = checkpointTargets(25_000, 700);
    try std.testing.expectEqual(@as(u32, 696), targets[0]);
    try std.testing.expectEqual(@as(u32, 24_576), targets[1]);
    try std.testing.expectEqual(@as(u32, 22_528), targets[2]);
    try std.testing.expectEqual(@as(u32, 20_480), targets[3]);
}

test "best checkpoint is newest valid position inside common prefix" {
    const positions = [_]u32{ 700, 24_576, 22_528, 20_480 };
    const valid = [_]bool{ true, true, false, true };
    try std.testing.expectEqual(@as(?usize, null), bestCheckpoint(positions, valid, 600));
    try std.testing.expectEqual(@as(?usize, 3), bestCheckpoint(positions, valid, 23_000));
    try std.testing.expectEqual(@as(?usize, 1), bestCheckpoint(positions, valid, 25_000));
}

test "cache stays warm for at least ten minutes" {
    const idle = cache_idle_ns;
    const last: u64 = std.time.ns_per_s;
    try std.testing.expect(!cacheExpired(last + 599 * std.time.ns_per_s, last, idle));
    try std.testing.expect(cacheExpired(last + 600 * std.time.ns_per_s, last, idle));
}

//! Vision & OCR preprocessing / postprocessing primitives for `zig-ocr` and detection models:
//! - `rgbU8ToChwF32` (ImageNet / CLIP / PP-OCR HWC u8 -> normalized CHW f32)
//! - `rgbToGrayscaleU8` (BT.601 fixed-point luma)
//! - `Box`, `boxIou`, and greedy `nmsBoxes` (class-aware or class-agnostic)
//! - `thresholdMask` and `connectedComponentsBboxes` (DBNet OCR text-box extraction)
const std = @import("std");

pub const Box = struct {
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    score: f32 = 1.0,
    class_id: u32 = 0,
};

pub inline fn boxArea(b: Box) f32 {
    return @max(0.0, b.x2 - b.x1) * @max(0.0, b.y2 - b.y1);
}

/// Intersection-over-Union of two axis-aligned bounding boxes in `[0, 1]`.
pub fn boxIou(a: Box, b: Box) f32 {
    const ix1 = @max(a.x1, b.x1);
    const iy1 = @max(a.y1, b.y1);
    const ix2 = @min(a.x2, b.x2);
    const iy2 = @min(a.y2, b.y2);
    const inter = @max(0.0, ix2 - ix1) * @max(0.0, iy2 - iy1);
    if (inter <= 0.0) return 0.0;
    const union_area = boxArea(a) + boxArea(b) - inter;
    if (union_area <= 0.0) return 0.0;
    return inter / union_area;
}

const IndexedScore = struct {
    idx: usize,
    score: f32,

    fn greaterThan(_: void, a: IndexedScore, b: IndexedScore) bool {
        return a.score > b.score;
    }
};

/// Greedy Non-Maximum Suppression. Returns owned indices into `boxes` sorted by descending score.
/// Set `max_keep == 0` for unlimited detections.
pub fn nmsBoxes(
    allocator: std.mem.Allocator,
    boxes: []const Box,
    iou_threshold: f32,
    score_threshold: f32,
    class_agnostic: bool,
    max_keep: usize,
) ![]usize {
    var order: std.ArrayList(IndexedScore) = .empty;
    defer order.deinit(allocator);
    for (boxes, 0..) |b, i| {
        if (b.score >= score_threshold and boxArea(b) > 0.0) {
            try order.append(allocator, .{ .idx = i, .score = b.score });
        }
    }
    std.mem.sort(IndexedScore, order.items, {}, IndexedScore.greaterThan);

    var kept: std.ArrayList(usize) = .empty;
    errdefer kept.deinit(allocator);
    for (order.items) |cand| {
        const cb = boxes[cand.idx];
        var suppressed = false;
        for (kept.items) |ki| {
            const kb = boxes[ki];
            if (!class_agnostic and kb.class_id != cb.class_id) continue;
            if (boxIou(kb, cb) > iou_threshold) {
                suppressed = true;
                break;
            }
        }
        if (!suppressed) {
            try kept.append(allocator, cand.idx);
            if (max_keep > 0 and kept.items.len >= max_keep) break;
        }
    }
    return kept.toOwnedSlice(allocator);
}

/// Convert interleaved HWC `u8` RGB `[height, width, 3]` to normalized CHW `f32` `[3, height, width]`:
/// `out[c, y, x] = (rgb[y, x, c] / 255.0 - mean[c]) / std_dev[c]`.
pub fn rgbU8ToChwF32(
    rgb: []const u8,
    height: usize,
    width: usize,
    mean: [3]f32,
    std_dev: [3]f32,
    out: []f32,
) void {
    const hw = height * width;
    if (hw == 0) return;
    std.debug.assert(rgb.len >= hw * 3 and out.len >= hw * 3);
    const scale = [3]f32{
        1.0 / (255.0 * std_dev[0]),
        1.0 / (255.0 * std_dev[1]),
        1.0 / (255.0 * std_dev[2]),
    };
    const bias = [3]f32{
        -mean[0] / std_dev[0],
        -mean[1] / std_dev[1],
        -mean[2] / std_dev[2],
    };
    const dst_r = out[0..hw];
    const dst_g = out[hw .. 2 * hw];
    const dst_b = out[2 * hw .. 3 * hw];
    for (0..hw) |i| {
        const base = i * 3;
        dst_r[i] = @as(f32, @floatFromInt(rgb[base + 0])) * scale[0] + bias[0];
        dst_g[i] = @as(f32, @floatFromInt(rgb[base + 1])) * scale[1] + bias[1];
        dst_b[i] = @as(f32, @floatFromInt(rgb[base + 2])) * scale[2] + bias[2];
    }
}

/// Convert HWC `u8` RGB `[pixels * 3]` to ITU-R BT.601 grayscale `u8` `[pixels]`.
pub fn rgbToGrayscaleU8(rgb: []const u8, out: []u8) void {
    const n = @min(out.len, rgb.len / 3);
    for (0..n) |i| {
        const r: u32 = rgb[i * 3 + 0];
        const g: u32 = rgb[i * 3 + 1];
        const b: u32 = rgb[i * 3 + 2];
        out[i] = @intCast((77 * r + 150 * g + 29 * b + 128) >> 8);
    }
}

/// Binarize a probability heatmap into `{0, 1}` mask bytes.
pub fn thresholdMask(probs: []const f32, threshold: f32, out_mask: []u8) void {
    const n = @min(probs.len, out_mask.len);
    for (0..n) |i| out_mask[i] = if (probs[i] >= threshold) 1 else 0;
}

/// Extract axis-aligned bounding boxes of 4-connected foreground regions from a binary mask
/// `[height, width]` (DBNet OCR text detection). If `probs_opt` is provided, each box's `score`
/// is set to the mean probability inside the component; otherwise `score` is the pixel count.
pub fn connectedComponentsBboxes(
    allocator: std.mem.Allocator,
    mask: []const u8,
    probs_opt: ?[]const f32,
    height: usize,
    width: usize,
    min_area: usize,
) ![]Box {
    const hw = try std.math.mul(usize, height, width);
    if (mask.len < hw) return error.InvalidArgument;
    if (probs_opt) |p| if (p.len < hw) return error.InvalidArgument;

    const visited = try allocator.alloc(u8, hw);
    defer allocator.free(visited);
    @memset(visited, 0);

    var queue: std.ArrayList(usize) = .empty;
    defer queue.deinit(allocator);
    var boxes: std.ArrayList(Box) = .empty;
    errdefer boxes.deinit(allocator);

    for (0..height) |sy| {
        for (0..width) |sx| {
            const start = sy * width + sx;
            if (mask[start] == 0 or visited[start] != 0) continue;

            visited[start] = 1;
            queue.clearRetainingCapacity();
            try queue.append(allocator, start);

            var min_x = sx;
            var max_x = sx;
            var min_y = sy;
            var max_y = sy;
            var area: usize = 0;
            var prob_sum: f64 = 0.0;
            var head: usize = 0;

            while (head < queue.items.len) : (head += 1) {
                const idx = queue.items[head];
                const y = idx / width;
                const x = idx % width;
                area += 1;
                if (probs_opt) |p| prob_sum += p[idx];
                if (x < min_x) min_x = x;
                if (x > max_x) max_x = x;
                if (y < min_y) min_y = y;
                if (y > max_y) max_y = y;

                if (x > 0 and mask[idx - 1] != 0 and visited[idx - 1] == 0) {
                    visited[idx - 1] = 1;
                    try queue.append(allocator, idx - 1);
                }
                if (x + 1 < width and mask[idx + 1] != 0 and visited[idx + 1] == 0) {
                    visited[idx + 1] = 1;
                    try queue.append(allocator, idx + 1);
                }
                if (y > 0 and mask[idx - width] != 0 and visited[idx - width] == 0) {
                    visited[idx - width] = 1;
                    try queue.append(allocator, idx - width);
                }
                if (y + 1 < height and mask[idx + width] != 0 and visited[idx + width] == 0) {
                    visited[idx + width] = 1;
                    try queue.append(allocator, idx + width);
                }
            }

            if (area >= min_area) {
                const score: f32 = if (probs_opt != null)
                    @floatCast(prob_sum / @as(f64, @floatFromInt(area)))
                else
                    @floatFromInt(area);
                try boxes.append(allocator, .{
                    .x1 = @floatFromInt(min_x),
                    .y1 = @floatFromInt(min_y),
                    .x2 = @floatFromInt(max_x + 1),
                    .y2 = @floatFromInt(max_y + 1),
                    .score = score,
                    .class_id = 0,
                });
            }
        }
    }
    return boxes.toOwnedSlice(allocator);
}

test "boxIou, nmsBoxes, rgbU8ToChwF32, grayscale, and connectedComponentsBboxes" {
    const a = std.testing.allocator;

    const b0 = Box{ .x1 = 0, .y1 = 0, .x2 = 10, .y2 = 10, .score = 0.9, .class_id = 0 };
    const b1 = Box{ .x1 = 1, .y1 = 1, .x2 = 11, .y2 = 11, .score = 0.8, .class_id = 0 };
    const b2 = Box{ .x1 = 1, .y1 = 1, .x2 = 11, .y2 = 11, .score = 0.85, .class_id = 1 };
    const b3 = Box{ .x1 = 50, .y1 = 50, .x2 = 60, .y2 = 60, .score = 0.7, .class_id = 0 };
    try std.testing.expectApproxEqAbs(@as(f32, 81.0 / 119.0), boxIou(b0, b1), 1e-4);

    // Class-aware NMS keeps b0, b2 (different class), and b3; suppresses b1
    const kept = try nmsBoxes(a, &.{ b0, b1, b2, b3 }, 0.5, 0.5, false, 0);
    defer a.free(kept);
    try std.testing.expectEqualSlices(usize, &.{ 0, 2, 3 }, kept);

    // Class-agnostic NMS suppresses both b2 and b1
    const kept_ag = try nmsBoxes(a, &.{ b0, b1, b2, b3 }, 0.5, 0.5, true, 0);
    defer a.free(kept_ag);
    try std.testing.expectEqualSlices(usize, &.{ 0, 3 }, kept_ag);

    // RGB HWC -> CHW normalized & grayscale
    const rgb = [_]u8{ 255, 0, 128, 0, 255, 0 }; // 1x2 image
    var chw: [6]f32 = undefined;
    rgbU8ToChwF32(&rgb, 1, 2, .{ 0.5, 0.5, 0.5 }, .{ 0.5, 0.5, 0.5 }, &chw);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), chw[0], 1e-4); // R[0]=255 -> (1-0.5)/0.5 = 1
    try std.testing.expectApproxEqAbs(@as(f32, -1.0), chw[1], 1e-4); // R[1]=0 -> -1
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), chw[3], 1e-4); // G[1]=255 -> 1

    var gray: [2]u8 = undefined;
    rgbToGrayscaleU8(&rgb, &gray);
    try std.testing.expect(gray[0] > 80 and gray[1] > 140);

    // Connected-component bounding boxes on 4x5 heatmap with 2 disjoint blobs
    const probs = [_]f32{
        0.9, 0.8, 0.1, 0.0, 0.0,
        0.7, 0.9, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.8, 0.8,
        0.0, 0.0, 0.0, 0.8, 0.0,
    };
    var mask: [20]u8 = undefined;
    thresholdMask(&probs, 0.5, &mask);
    const blobs = try connectedComponentsBboxes(a, &mask, &probs, 4, 5, 2);
    defer a.free(blobs);
    try std.testing.expectEqual(@as(usize, 2), blobs.len);
    try std.testing.expectEqual(@as(f32, 0), blobs[0].x1);
    try std.testing.expectEqual(@as(f32, 2), blobs[0].x2);
    try std.testing.expectEqual(@as(f32, 2), blobs[0].y2);
    try std.testing.expectApproxEqAbs(@as(f32, 0.825), blobs[0].score, 1e-4);
    try std.testing.expectEqual(@as(f32, 3), blobs[1].x1);
    try std.testing.expectEqual(@as(f32, 2), blobs[1].y1);
    try std.testing.expectEqual(@as(f32, 5), blobs[1].x2);
    try std.testing.expectEqual(@as(f32, 4), blobs[1].y2);
}

//! Vulkan LP64/LLP64 layout checks shared by the loader and compute runtime.
const std = @import("std");

pub fn expect(comptime T: type, size: usize, alignment: usize, comptime stype: ?u32, comptime offsets: anytype) !void {
    const info = @typeInfo(T).@"struct";
    try std.testing.expectEqual(size, @sizeOf(T));
    try std.testing.expectEqual(alignment, @alignOf(T));
    try std.testing.expectEqual(info.field_names.len, @typeInfo(@TypeOf(offsets)).@"struct".field_names.len);
    inline for (info.field_names) |name| {
        try std.testing.expectEqual(@as(usize, @field(offsets, name)), @offsetOf(T, name));
    }
    if (stype) |value| {
        try std.testing.expectEqual(value, info.field_attrs[0].defaultValue(u32).?);
    } else try std.testing.expect(!@hasField(T, "sType"));
}

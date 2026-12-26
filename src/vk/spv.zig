//! Pure-Zig SPIR-V 1.5 compute shader emitter.
//!
//! Produces valid SPIR-V `[]u32` binaries directly in memory with zero external compilers (no glslc, no shaderc,
//! no Vulkan SDK). Emits `StorageBuffer` (u32/f32) and `PushConstant` interfaces plus `GLSL.std.450` math
//! (`UnpackHalf2x16`, `Exp`, `Sqrt`, `Tanh`, `FMax`, `FMin`, `FAbs`) so FP16 weights run on every Vulkan 1.1+ GPU.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Id = u32;

pub const MAGIC: u32 = 0x07230203;
pub const VERSION_1_5: u32 = 0x00010500;

pub const StorageClass = enum(u32) {
    input = 1,
    uniform = 2,
    workgroup = 4,
    function = 7,
    push_constant = 9,
    storage_buffer = 12,
};

pub const Decoration = enum(u32) {
    block = 2,
    array_stride = 6,
    built_in = 11,
    binding = 33,
    descriptor_set = 34,
    offset = 35,
    no_contraction = 42,
};

pub const BuiltIn = enum(u32) {
    workgroup_id = 26,
    local_invocation_id = 27,
    global_invocation_id = 28,
    local_invocation_index = 29,
};

pub const GlslExt = enum(u32) {
    round_even = 2,
    f_abs = 4,
    sin = 13,
    cos = 14,
    tanh = 21,
    pow = 26,
    exp = 27,
    log = 28,
    sqrt = 31,
    f_min = 37,
    f_max = 40,
    unpack_half_2x16 = 62,
};

pub const Op = struct {
    pub const capability: u16 = 17;
    pub const ext_inst_import: u16 = 11;
    pub const ext_inst: u16 = 12;
    pub const memory_model: u16 = 14;
    pub const entry_point: u16 = 15;
    pub const execution_mode: u16 = 16;
    pub const type_void: u16 = 19;
    pub const type_bool: u16 = 20;
    pub const type_int: u16 = 21;
    pub const type_float: u16 = 22;
    pub const type_vector: u16 = 23;
    pub const type_array: u16 = 28;
    pub const type_runtime_array: u16 = 29;
    pub const type_struct: u16 = 30;
    pub const type_pointer: u16 = 32;
    pub const type_function: u16 = 33;
    pub const constant: u16 = 43;
    pub const constant_false: u16 = 42;
    pub const constant_true: u16 = 41;
    pub const function: u16 = 54;
    pub const function_end: u16 = 56;
    pub const variable: u16 = 59;
    pub const load: u16 = 61;
    pub const store: u16 = 62;
    pub const access_chain: u16 = 65;
    pub const decorate: u16 = 71;
    pub const member_decorate: u16 = 72;
    pub const composite_extract: u16 = 81;
    pub const convert_f_to_u: u16 = 109;
    pub const convert_s_to_f: u16 = 111;
    pub const convert_u_to_f: u16 = 112;
    pub const bitcast: u16 = 124;
    pub const s_negate: u16 = 126;
    pub const f_negate: u16 = 127;
    pub const i_add: u16 = 128;
    pub const f_add: u16 = 129;
    pub const i_sub: u16 = 130;
    pub const f_sub: u16 = 131;
    pub const i_mul: u16 = 132;
    pub const f_mul: u16 = 133;
    pub const u_div: u16 = 134;
    pub const f_div: u16 = 136;
    pub const u_mod: u16 = 137;
    pub const i_equal: u16 = 170;
    pub const i_not_equal: u16 = 171;
    pub const u_greater_than: u16 = 172;
    pub const u_less_than: u16 = 176;
    pub const s_less_than: u16 = 177;
    pub const s_greater_equal: u16 = 175;
    pub const u_less_equal: u16 = 178;
    pub const f_ord_equal: u16 = 180;
    pub const f_ord_less_than: u16 = 184;
    pub const f_ord_greater_than: u16 = 186;
    pub const f_ord_less_equal: u16 = 188;
    pub const f_ord_greater_equal: u16 = 190;
    pub const logical_or: u16 = 166;
    pub const logical_and: u16 = 167;
    pub const logical_not: u16 = 168;
    pub const select: u16 = 169;
    pub const shift_right_logical: u16 = 194;
    pub const shift_left_logical: u16 = 196;
    pub const bitwise_or: u16 = 197;
    pub const bitwise_and: u16 = 199;
    pub const control_barrier: u16 = 224;
    pub const phi: u16 = 245;
    pub const loop_merge: u16 = 246;
    pub const selection_merge: u16 = 247;
    pub const label: u16 = 248;
    pub const branch: u16 = 249;
    pub const branch_conditional: u16 = 250;
    pub const ret: u16 = 253;
};

fn emitInst(gpa: Allocator, list: *std.ArrayList(u32), opcode: u16, operands: []const u32) Allocator.Error!void {
    const word_count: u32 = @intCast(1 + operands.len);
    try list.append(gpa, (word_count << 16) | opcode);
    try list.appendSlice(gpa, operands);
}

fn appendStr(gpa: Allocator, list: *std.ArrayList(u32), s: []const u8) Allocator.Error!void {
    const words = (s.len + 4) / 4; // includes terminating NUL byte
    for (0..words) |wi| {
        var w: u32 = 0;
        for (0..4) |bi| {
            const idx = wi * 4 + bi;
            if (idx < s.len) w |= @as(u32, s[idx]) << @intCast(bi * 8);
        }
        try list.append(gpa, w);
    }
}

/// Builds a single-entrypoint SPIR-V 1.5 compute shader in exact spec section order.
pub const Builder = struct {
    gpa: Allocator,
    next_id: Id = 1,

    // Spec-ordered sections.
    decorations: std.ArrayList(u32) = .empty,
    types_consts: std.ArrayList(u32) = .empty,
    local_vars: std.ArrayList(u32) = .empty,
    body: std.ArrayList(u32) = .empty,
    interfaces: std.ArrayList(Id) = .empty,

    glsl_ext_id: Id = 0,
    entry_fn_id: Id = 0,

    // Cached primitive types.
    t_void: Id = 0,
    t_bool: Id = 0,
    t_u32: Id = 0,
    t_i32: Id = 0,
    t_f32: Id = 0,
    t_vec2f: Id = 0,
    t_vec3u: Id = 0,

    // Cached common storage pointer types.
    t_ssbo_f32_arr: Id = 0,
    t_ssbo_f32_struct: Id = 0,
    t_ssbo_f32_struct_ptr: Id = 0,
    t_ssbo_f32_ptr: Id = 0,
    t_ssbo_u32_arr: Id = 0,
    t_ssbo_u32_struct: Id = 0,
    t_ssbo_u32_struct_ptr: Id = 0,
    t_ssbo_u32_ptr: Id = 0,
    t_in_vec3u_ptr: Id = 0,
    t_in_u32_ptr: Id = 0,
    t_pc_struct: Id = 0,
    t_pc_struct_ptr: Id = 0,
    t_pc_u32_ptr: Id = 0,
    t_wg_f32_ptr: Id = 0,
    pc_var: Id = 0,

    // Cached constants.
    c_u32_0: Id = 0,
    c_u32_1: Id = 0,

    // Built-in global variables.
    v_global_id: Id = 0,
    v_local_id: Id = 0,
    v_workgroup_id: Id = 0,

    pub fn init(gpa: Allocator) Allocator.Error!Builder {
        var b: Builder = .{ .gpa = gpa };
        errdefer b.deinit();

        b.glsl_ext_id = b.freshId();
        b.entry_fn_id = b.freshId();

        b.t_void = try b.typeVoid();
        b.t_bool = try b.typeBool();
        b.t_u32 = try b.typeInt(32, false);
        b.t_i32 = try b.typeInt(32, true);
        b.t_f32 = try b.typeFloat(32);
        b.t_vec2f = try b.typeVector(b.t_f32, 2);
        b.t_vec3u = try b.typeVector(b.t_u32, 3);

        b.c_u32_0 = try b.constU32(0);
        b.c_u32_1 = try b.constU32(1);

        // Storage buffer wrapper struct `{ RuntimeArray<f32> }` with ArrayStride=4, Offset=0, Block.
        b.t_ssbo_f32_arr = try b.typeRuntimeArray(b.t_f32, 4);
        b.t_ssbo_f32_struct = try b.typeStruct(&.{b.t_ssbo_f32_arr});
        try b.decorate(b.t_ssbo_f32_struct, .block, &.{});
        try b.memberDecorate(b.t_ssbo_f32_struct, 0, .offset, &.{0});
        b.t_ssbo_f32_struct_ptr = try b.typePointer(.storage_buffer, b.t_ssbo_f32_struct);
        b.t_ssbo_f32_ptr = try b.typePointer(.storage_buffer, b.t_f32);

        // Storage buffer wrapper struct `{ RuntimeArray<u32> }` for packed FP16 reads.
        b.t_ssbo_u32_arr = try b.typeRuntimeArray(b.t_u32, 4);
        b.t_ssbo_u32_struct = try b.typeStruct(&.{b.t_ssbo_u32_arr});
        try b.decorate(b.t_ssbo_u32_struct, .block, &.{});
        try b.memberDecorate(b.t_ssbo_u32_struct, 0, .offset, &.{0});
        b.t_ssbo_u32_struct_ptr = try b.typePointer(.storage_buffer, b.t_ssbo_u32_struct);
        b.t_ssbo_u32_ptr = try b.typePointer(.storage_buffer, b.t_u32);

        b.t_in_vec3u_ptr = try b.typePointer(.input, b.t_vec3u);
        b.t_in_u32_ptr = try b.typePointer(.input, b.t_u32);
        b.t_wg_f32_ptr = try b.typePointer(.workgroup, b.t_f32);
        return b;
    }

    pub fn deinit(self: *Builder) void {
        self.decorations.deinit(self.gpa);
        self.types_consts.deinit(self.gpa);
        self.local_vars.deinit(self.gpa);
        self.body.deinit(self.gpa);
        self.interfaces.deinit(self.gpa);
        self.* = undefined;
    }

    pub fn freshId(self: *Builder) Id {
        const id = self.next_id;
        self.next_id += 1;
        return id;
    }

    pub fn decorate(self: *Builder, target: Id, dec: Decoration, extra: []const u32) Allocator.Error!void {
        var ops: [8]u32 = undefined;
        ops[0] = target;
        ops[1] = @backingInt(dec);
        for (extra, 0..) |x, i| ops[2 + i] = x;
        try emitInst(self.gpa, &self.decorations, Op.decorate, ops[0 .. 2 + extra.len]);
    }

    pub fn memberDecorate(self: *Builder, target: Id, member: u32, dec: Decoration, extra: []const u32) Allocator.Error!void {
        var ops: [8]u32 = undefined;
        ops[0] = target;
        ops[1] = member;
        ops[2] = @backingInt(dec);
        for (extra, 0..) |x, i| ops[3 + i] = x;
        try emitInst(self.gpa, &self.decorations, Op.member_decorate, ops[0 .. 3 + extra.len]);
    }

    fn typeVoid(self: *Builder) Allocator.Error!Id {
        const id = self.freshId();
        try emitInst(self.gpa, &self.types_consts, Op.type_void, &.{id});
        return id;
    }

    fn typeBool(self: *Builder) Allocator.Error!Id {
        const id = self.freshId();
        try emitInst(self.gpa, &self.types_consts, Op.type_bool, &.{id});
        return id;
    }

    fn typeInt(self: *Builder, width: u32, signed: bool) Allocator.Error!Id {
        const id = self.freshId();
        try emitInst(self.gpa, &self.types_consts, Op.type_int, &.{ id, width, @intFromBool(signed) });
        return id;
    }

    fn typeFloat(self: *Builder, width: u32) Allocator.Error!Id {
        const id = self.freshId();
        try emitInst(self.gpa, &self.types_consts, Op.type_float, &.{ id, width });
        return id;
    }

    fn typeVector(self: *Builder, elem: Id, count: u32) Allocator.Error!Id {
        const id = self.freshId();
        try emitInst(self.gpa, &self.types_consts, Op.type_vector, &.{ id, elem, count });
        return id;
    }

    pub fn typeArray(self: *Builder, elem: Id, count_const: Id) Allocator.Error!Id {
        const id = self.freshId();
        try emitInst(self.gpa, &self.types_consts, Op.type_array, &.{ id, elem, count_const });
        return id;
    }

    fn typeRuntimeArray(self: *Builder, elem: Id, stride: u32) Allocator.Error!Id {
        const id = self.freshId();
        try emitInst(self.gpa, &self.types_consts, Op.type_runtime_array, &.{ id, elem });
        try self.decorate(id, .array_stride, &.{stride});
        return id;
    }

    fn typeStruct(self: *Builder, members: []const Id) Allocator.Error!Id {
        const id = self.freshId();
        var ops: std.ArrayList(u32) = .empty;
        defer ops.deinit(self.gpa);
        try ops.append(self.gpa, id);
        try ops.appendSlice(self.gpa, members);
        try emitInst(self.gpa, &self.types_consts, Op.type_struct, ops.items);
        return id;
    }

    pub fn typePointer(self: *Builder, sc: StorageClass, pointee: Id) Allocator.Error!Id {
        const id = self.freshId();
        try emitInst(self.gpa, &self.types_consts, Op.type_pointer, &.{ id, @backingInt(sc), pointee });
        return id;
    }

    pub fn constU32(self: *Builder, val: u32) Allocator.Error!Id {
        const id = self.freshId();
        try emitInst(self.gpa, &self.types_consts, Op.constant, &.{ self.t_u32, id, val });
        return id;
    }

    pub fn constI32(self: *Builder, val: i32) Allocator.Error!Id {
        const id = self.freshId();
        try emitInst(self.gpa, &self.types_consts, Op.constant, &.{ self.t_i32, id, @bitCast(val) });
        return id;
    }

    pub fn constF32(self: *Builder, val: f32) Allocator.Error!Id {
        const id = self.freshId();
        try emitInst(self.gpa, &self.types_consts, Op.constant, &.{ self.t_f32, id, @bitCast(val) });
        return id;
    }

    pub fn addStorageF32(self: *Builder, set: u32, binding: u32) Allocator.Error!Id {
        const id = self.freshId();
        try emitInst(self.gpa, &self.types_consts, Op.variable, &.{ self.t_ssbo_f32_struct_ptr, id, @backingInt(StorageClass.storage_buffer) });
        try self.decorate(id, .descriptor_set, &.{set});
        try self.decorate(id, .binding, &.{binding});
        try self.interfaces.append(self.gpa, id);
        return id;
    }

    pub fn addStorageU32(self: *Builder, set: u32, binding: u32) Allocator.Error!Id {
        const id = self.freshId();
        try emitInst(self.gpa, &self.types_consts, Op.variable, &.{ self.t_ssbo_u32_struct_ptr, id, @backingInt(StorageClass.storage_buffer) });
        try self.decorate(id, .descriptor_set, &.{set});
        try self.decorate(id, .binding, &.{binding});
        try self.interfaces.append(self.gpa, id);
        return id;
    }

    /// Declares a push-constant block containing `n_words` 32-bit fields (read as `u32`, bitcast to `f32`/`i32` as needed).
    pub fn addPushConstants(self: *Builder, n_words: usize) Allocator.Error!Id {
        var members: std.ArrayList(Id) = .empty;
        defer members.deinit(self.gpa);
        for (0..n_words) |_| try members.append(self.gpa, self.t_u32);
        self.t_pc_struct = try self.typeStruct(members.items);
        try self.decorate(self.t_pc_struct, .block, &.{});
        for (0..n_words) |i| try self.memberDecorate(self.t_pc_struct, @intCast(i), .offset, &.{@intCast(i * 4)});
        self.t_pc_struct_ptr = try self.typePointer(.push_constant, self.t_pc_struct);
        self.t_pc_u32_ptr = try self.typePointer(.push_constant, self.t_u32);
        self.pc_var = self.freshId();
        try emitInst(self.gpa, &self.types_consts, Op.variable, &.{ self.t_pc_struct_ptr, self.pc_var, @backingInt(StorageClass.push_constant) });
        try self.interfaces.append(self.gpa, self.pc_var);
        return self.pc_var;
    }

    pub fn loadPushU32(self: *Builder, member_idx: u32) Allocator.Error!Id {
        const idx_c = try self.constU32(member_idx);
        const ptr = self.freshId();
        try emitInst(self.gpa, &self.body, Op.access_chain, &.{ self.t_pc_u32_ptr, ptr, self.pc_var, idx_c });
        return self.load(self.t_u32, ptr);
    }

    pub fn loadPushF32(self: *Builder, member_idx: u32) Allocator.Error!Id {
        const u = try self.loadPushU32(member_idx);
        return self.bitcast(self.t_f32, u);
    }

    pub fn addWorkgroupArray(self: *Builder, elem_ty: Id, len: u32) Allocator.Error!Id {
        const len_c = try self.constU32(len);
        const arr_ty = try self.typeArray(elem_ty, len_c);
        const ptr_ty = try self.typePointer(.workgroup, arr_ty);
        const id = self.freshId();
        try emitInst(self.gpa, &self.types_consts, Op.variable, &.{ ptr_ty, id, @backingInt(StorageClass.workgroup) });
        try self.interfaces.append(self.gpa, id);
        return id;
    }

    pub fn globalInvocationId(self: *Builder) Allocator.Error!Id {
        if (self.v_global_id == 0) {
            self.v_global_id = self.freshId();
            try emitInst(self.gpa, &self.types_consts, Op.variable, &.{ self.t_in_vec3u_ptr, self.v_global_id, @backingInt(StorageClass.input) });
            try self.decorate(self.v_global_id, .built_in, &.{@backingInt(BuiltIn.global_invocation_id)});
            try self.interfaces.append(self.gpa, self.v_global_id);
        }
        return self.v_global_id;
    }

    pub fn localInvocationId(self: *Builder) Allocator.Error!Id {
        if (self.v_local_id == 0) {
            self.v_local_id = self.freshId();
            try emitInst(self.gpa, &self.types_consts, Op.variable, &.{ self.t_in_vec3u_ptr, self.v_local_id, @backingInt(StorageClass.input) });
            try self.decorate(self.v_local_id, .built_in, &.{@backingInt(BuiltIn.local_invocation_id)});
            try self.interfaces.append(self.gpa, self.v_local_id);
        }
        return self.v_local_id;
    }

    pub fn workgroupId(self: *Builder) Allocator.Error!Id {
        if (self.v_workgroup_id == 0) {
            self.v_workgroup_id = self.freshId();
            try emitInst(self.gpa, &self.types_consts, Op.variable, &.{ self.t_in_vec3u_ptr, self.v_workgroup_id, @backingInt(StorageClass.input) });
            try self.decorate(self.v_workgroup_id, .built_in, &.{@backingInt(BuiltIn.workgroup_id)});
            try self.interfaces.append(self.gpa, self.v_workgroup_id);
        }
        return self.v_workgroup_id;
    }

    pub fn gid(self: *Builder, axis: u32) Allocator.Error!Id {
        const v = try self.globalInvocationId();
        return self.vecElemU32(v, axis);
    }

    pub fn lid(self: *Builder, axis: u32) Allocator.Error!Id {
        const v = try self.localInvocationId();
        return self.vecElemU32(v, axis);
    }

    pub fn wid(self: *Builder, axis: u32) Allocator.Error!Id {
        const v = try self.workgroupId();
        return self.vecElemU32(v, axis);
    }

    fn vecElemU32(self: *Builder, vec_ptr: Id, axis: u32) Allocator.Error!Id {
        const ac = self.freshId();
        const idx = try self.constU32(axis);
        try emitInst(self.gpa, &self.body, Op.access_chain, &.{ self.t_in_u32_ptr, ac, vec_ptr, idx });
        return self.load(self.t_u32, ac);
    }

    /// Allocates a mutable function-local variable (must be emitted before any body instructions in SPIR-V).
    pub fn localVar(self: *Builder, val_ty: Id) Allocator.Error!struct { ptr_ty: Id, id: Id } {
        const ptr_ty = try self.typePointer(.function, val_ty);
        const id = self.freshId();
        try emitInst(self.gpa, &self.local_vars, Op.variable, &.{ ptr_ty, id, @backingInt(StorageClass.function) });
        return .{ .ptr_ty = ptr_ty, .id = id };
    }

    pub fn label(self: *Builder) Allocator.Error!Id {
        const id = self.freshId();
        try emitInst(self.gpa, &self.body, Op.label, &.{id});
        return id;
    }

    pub fn emitLabel(self: *Builder, lbl: Id) Allocator.Error!void {
        try emitInst(self.gpa, &self.body, Op.label, &.{lbl});
    }

    pub fn branch(self: *Builder, target: Id) Allocator.Error!void {
        try emitInst(self.gpa, &self.body, Op.branch, &.{target});
    }

    pub fn branchCond(self: *Builder, cond: Id, t_lbl: Id, f_lbl: Id) Allocator.Error!void {
        try emitInst(self.gpa, &self.body, Op.branch_conditional, &.{ cond, t_lbl, f_lbl });
    }

    pub fn selectionMerge(self: *Builder, merge_lbl: Id) Allocator.Error!void {
        try emitInst(self.gpa, &self.body, Op.selection_merge, &.{ merge_lbl, 0 });
    }

    pub fn loopMerge(self: *Builder, merge_lbl: Id, cont_lbl: Id) Allocator.Error!void {
        try emitInst(self.gpa, &self.body, Op.loop_merge, &.{ merge_lbl, cont_lbl, 0 });
    }

    pub fn ret(self: *Builder) Allocator.Error!void {
        try emitInst(self.gpa, &self.body, Op.ret, &.{});
    }

    pub fn load(self: *Builder, ty: Id, ptr: Id) Allocator.Error!Id {
        const id = self.freshId();
        try emitInst(self.gpa, &self.body, Op.load, &.{ ty, id, ptr });
        return id;
    }

    pub fn store(self: *Builder, ptr: Id, val: Id) Allocator.Error!void {
        try emitInst(self.gpa, &self.body, Op.store, &.{ ptr, val });
    }

    pub fn loadBufF32(self: *Builder, buf: Id, idx: Id) Allocator.Error!Id {
        const ptr = self.freshId();
        try emitInst(self.gpa, &self.body, Op.access_chain, &.{ self.t_ssbo_f32_ptr, ptr, buf, self.c_u32_0, idx });
        return self.load(self.t_f32, ptr);
    }

    pub fn storeBufF32(self: *Builder, buf: Id, idx: Id, val: Id) Allocator.Error!void {
        const ptr = self.freshId();
        try emitInst(self.gpa, &self.body, Op.access_chain, &.{ self.t_ssbo_f32_ptr, ptr, buf, self.c_u32_0, idx });
        try self.store(ptr, val);
    }

    pub fn loadBufU32(self: *Builder, buf: Id, idx: Id) Allocator.Error!Id {
        const ptr = self.freshId();
        try emitInst(self.gpa, &self.body, Op.access_chain, &.{ self.t_ssbo_u32_ptr, ptr, buf, self.c_u32_0, idx });
        return self.load(self.t_u32, ptr);
    }

    /// Loads one byte (0..255 as u32) from a packed `u32` storage buffer at `byte_idx`.
    pub fn loadBufU8(self: *Builder, buf_u32: Id, byte_idx: Id) Allocator.Error!Id {
        const c2 = try self.constU32(2);
        const c3 = try self.constU32(3);
        const c8 = try self.constU32(8);
        const c0xff = try self.constU32(0xFF);
        const word_idx = try self.binOp(Op.shift_right_logical, self.t_u32, byte_idx, c2);
        const word = try self.loadBufU32(buf_u32, word_idx);
        const lane = try self.binOp(Op.bitwise_and, self.t_u32, byte_idx, c3);
        const shift = try self.binOp(Op.i_mul, self.t_u32, lane, c8);
        return self.binOp(Op.bitwise_and, self.t_u32, try self.binOp(Op.shift_right_logical, self.t_u32, word, shift), c0xff);
    }

    /// Loads a little-endian `u16` (as u32) from an arbitrary byte offset in a packed `u32` storage buffer.
    pub fn loadBufU16Unaligned(self: *Builder, buf_u32: Id, byte_idx: Id) Allocator.Error!Id {
        const c8 = try self.constU32(8);
        const lo = try self.loadBufU8(buf_u32, byte_idx);
        const hi = try self.loadBufU8(buf_u32, try self.binOp(Op.i_add, self.t_u32, byte_idx, self.c_u32_1));
        return self.binOp(Op.bitwise_or, self.t_u32, lo, try self.binOp(Op.shift_left_logical, self.t_u32, hi, c8));
    }

    /// Sign-extends an 8-bit unsigned value (`0..255`) as two's-complement `i8` converted to `f32`.
    pub fn i8FromU8ToF32(self: *Builder, u8_val: Id) Allocator.Error!Id {
        const c127 = try self.constU32(127);
        const c256f = try self.constF32(256.0);
        const f = try self.unOp(Op.convert_u_to_f, self.t_f32, u8_val);
        const is_neg = try self.binOp(Op.u_greater_than, self.t_bool, u8_val, c127);
        const neg_f = try self.binOp(Op.f_sub, self.t_f32, f, c256f);
        return self.select(self.t_f32, is_neg, neg_f, f);
    }

    /// Loads one f16 element from a packed `u32` storage buffer at linear element index `elem_idx`.
    pub fn loadHalfF32(self: *Builder, buf_u32: Id, elem_idx: Id) Allocator.Error!Id {
        const word_idx = try self.binOp(Op.shift_right_logical, self.t_u32, elem_idx, self.c_u32_1);
        const packed_word = try self.loadBufU32(buf_u32, word_idx);
        const mask_16 = try self.constU32(0xFFFF);
        const shift_16 = try self.constU32(16);
        const odd_bit = try self.binOp(Op.bitwise_and, self.t_u32, elem_idx, self.c_u32_1);
        const shift = try self.binOp(Op.i_mul, self.t_u32, odd_bit, shift_16);
        const half_bits = try self.binOp(Op.bitwise_and, self.t_u32, try self.binOp(Op.shift_right_logical, self.t_u32, packed_word, shift), mask_16);
        return self.f16BitsToF32(half_bits);
    }

    /// Loads two consecutive f16 elements from packed `u32` word index `word_idx` as `(lo, hi)`.
    pub fn loadHalfPair(self: *Builder, buf_u32: Id, word_idx: Id) Allocator.Error!struct { lo: Id, hi: Id } {
        const packed_word = try self.loadBufU32(buf_u32, word_idx);
        const mask_16 = try self.constU32(0xFFFF);
        const shift_16 = try self.constU32(16);
        const lo_bits = try self.binOp(Op.bitwise_and, self.t_u32, packed_word, mask_16);
        const hi_bits = try self.binOp(Op.shift_right_logical, self.t_u32, packed_word, shift_16);
        return .{
            .lo = try self.f16BitsToF32(lo_bits),
            .hi = try self.f16BitsToF32(hi_bits),
        };
    }

    /// Pure bit-math IEEE 754 binary16 -> binary32 conversion (zero extension / driver quirk dependencies).
    pub fn f16BitsToF32(self: *Builder, h: Id) Allocator.Error!Id {
        // Handle normal, zero, subnormal, inf/nan cleanly in pure integer/float ops.
        const c_31 = try self.constU32(31);
        const c_15 = try self.constU32(15);
        const c_10 = try self.constU32(10);
        const c_13 = try self.constU32(13);
        const c_16 = try self.constU32(16);
        const c_0x3ff = try self.constU32(0x3FF);
        const c_0x8000 = try self.constU32(0x8000);
        const c_bias = try self.constU32(112); // 127 - 15
        const c_inf_exp = try self.constU32(0x7F80_0000);

        const sign = try self.binOp(Op.shift_left_logical, self.t_u32, try self.binOp(Op.bitwise_and, self.t_u32, h, c_0x8000), c_16);
        const exp_raw = try self.binOp(Op.bitwise_and, self.t_u32, try self.binOp(Op.shift_right_logical, self.t_u32, h, c_10), c_31);
        const mant = try self.binOp(Op.bitwise_and, self.t_u32, h, c_0x3ff);

        // Normal path: ((exp + 112) << 23) | (mant << 13).
        const c_23 = try self.constU32(23);
        const norm_exp = try self.binOp(Op.shift_left_logical, self.t_u32, try self.binOp(Op.i_add, self.t_u32, exp_raw, c_bias), c_23);
        const norm_mant = try self.binOp(Op.shift_left_logical, self.t_u32, mant, c_13);
        const norm_bits = try self.binOp(Op.bitwise_or, self.t_u32, norm_exp, norm_mant);

        // Inf/NaN path.
        const inf_bits = try self.binOp(Op.bitwise_or, self.t_u32, c_inf_exp, norm_mant);

        // Zero/subnormal path: simple exact flush-to-zero for zero, scaled f32 for subnormals.
        // subnormal value = (mant / 1024) * 2^-14 = float(mant) * 2^-24.
        const sub_scale = try self.constF32(5.960464477539063e-8); // 2^-24
        const sub_f = try self.binOp(Op.f_mul, self.t_f32, try self.unOp(Op.convert_u_to_f, self.t_f32, mant), sub_scale);
        const sub_bits = try self.bitcast(self.t_u32, sub_f);

        const is_zero_exp = try self.binOp(Op.i_equal, self.t_bool, exp_raw, self.c_u32_0);
        const is_inf_exp = try self.binOp(Op.i_equal, self.t_bool, exp_raw, c_31);
        _ = c_15;

        const body_bits = try self.select(self.t_u32, is_inf_exp, inf_bits, norm_bits);
        const mag_bits = try self.select(self.t_u32, is_zero_exp, sub_bits, body_bits);
        const full_bits = try self.binOp(Op.bitwise_or, self.t_u32, sign, mag_bits);
        return self.bitcast(self.t_f32, full_bits);
    }

    pub fn loadWgF32(self: *Builder, wg_arr: Id, idx: Id) Allocator.Error!Id {
        const ptr = self.freshId();
        try emitInst(self.gpa, &self.body, Op.access_chain, &.{ self.t_wg_f32_ptr, ptr, wg_arr, idx });
        return self.load(self.t_f32, ptr);
    }

    pub fn storeWgF32(self: *Builder, wg_arr: Id, idx: Id, val: Id) Allocator.Error!void {
        const ptr = self.freshId();
        try emitInst(self.gpa, &self.body, Op.access_chain, &.{ self.t_wg_f32_ptr, ptr, wg_arr, idx });
        try self.store(ptr, val);
    }

    pub fn workgroupBarrier(self: *Builder) Allocator.Error!void {
        const scope_wg = try self.constU32(2); // Workgroup
        const sem = try self.constU32(0x108); // AcquireRelease (0x8) | WorkgroupMemory (0x100)
        try emitInst(self.gpa, &self.body, Op.control_barrier, &.{ scope_wg, scope_wg, sem });
    }

    pub fn binOp(self: *Builder, opcode: u16, res_ty: Id, a: Id, b: Id) Allocator.Error!Id {
        const id = self.freshId();
        try emitInst(self.gpa, &self.body, opcode, &.{ res_ty, id, a, b });
        return id;
    }

    pub fn unOp(self: *Builder, opcode: u16, res_ty: Id, a: Id) Allocator.Error!Id {
        const id = self.freshId();
        try emitInst(self.gpa, &self.body, opcode, &.{ res_ty, id, a });
        return id;
    }

    pub fn bitcast(self: *Builder, res_ty: Id, val: Id) Allocator.Error!Id {
        return self.unOp(Op.bitcast, res_ty, val);
    }

    pub fn compositeExtract(self: *Builder, res_ty: Id, comp: Id, idx: u32) Allocator.Error!Id {
        const id = self.freshId();
        try emitInst(self.gpa, &self.body, Op.composite_extract, &.{ res_ty, id, comp, idx });
        return id;
    }

    pub fn select(self: *Builder, res_ty: Id, cond: Id, a: Id, b: Id) Allocator.Error!Id {
        const id = self.freshId();
        try emitInst(self.gpa, &self.body, Op.select, &.{ res_ty, id, cond, a, b });
        return id;
    }

    pub fn glsl1(self: *Builder, res_ty: Id, ext: GlslExt, a: Id) Allocator.Error!Id {
        const id = self.freshId();
        try emitInst(self.gpa, &self.body, Op.ext_inst, &.{ res_ty, id, self.glsl_ext_id, @backingInt(ext), a });
        return id;
    }

    pub fn glsl2(self: *Builder, res_ty: Id, ext: GlslExt, a: Id, b: Id) Allocator.Error!Id {
        const id = self.freshId();
        try emitInst(self.gpa, &self.body, Op.ext_inst, &.{ res_ty, id, self.glsl_ext_id, @backingInt(ext), a, b });
        return id;
    }

    /// Emits a structured `for (var i = start; i < limit; i += step)` loop.
    pub fn emitIf(self: *Builder, cond: Id, ctx: anytype, thenFn: anytype) Allocator.Error!void {
        const then_lbl = self.freshId();
        const merge_lbl = self.freshId();
        try self.selectionMerge(merge_lbl);
        try self.branchCond(cond, then_lbl, merge_lbl);
        try self.emitLabel(then_lbl);
        try thenFn(self, ctx);
        try self.branch(merge_lbl);
        try self.emitLabel(merge_lbl);
    }

    pub fn emitIfElse(self: *Builder, cond: Id, ctx: anytype, thenFn: anytype, elseFn: anytype) Allocator.Error!void {
        const then_lbl = self.freshId();
        const else_lbl = self.freshId();
        const merge_lbl = self.freshId();
        try self.selectionMerge(merge_lbl);
        try self.branchCond(cond, then_lbl, else_lbl);
        try self.emitLabel(then_lbl);
        try thenFn(self, ctx);
        try self.branch(merge_lbl);
        try self.emitLabel(else_lbl);
        try elseFn(self, ctx);
        try self.branch(merge_lbl);
        try self.emitLabel(merge_lbl);
    }

    pub fn emitFor(self: *Builder, start: Id, limit: Id, step: Id, ctx: anytype, bodyFn: anytype) Allocator.Error!void {
        const i_var = try self.localVar(self.t_u32);
        try self.store(i_var.id, start);

        const header_lbl = self.freshId();
        const body_lbl = self.freshId();
        const cont_lbl = self.freshId();
        const merge_lbl = self.freshId();

        try self.branch(header_lbl);
        try self.emitLabel(header_lbl);
        const cur = try self.load(self.t_u32, i_var.id);
        const cond = try self.binOp(Op.u_less_than, self.t_bool, cur, limit);
        try self.loopMerge(merge_lbl, cont_lbl);
        try self.branchCond(cond, body_lbl, merge_lbl);

        try self.emitLabel(body_lbl);
        try bodyFn(self, cur, ctx);
        try self.branch(cont_lbl);

        try self.emitLabel(cont_lbl);
        const cur2 = try self.load(self.t_u32, i_var.id);
        const next = try self.binOp(Op.i_add, self.t_u32, cur2, step);
        try self.store(i_var.id, next);
        try self.branch(header_lbl);

        try self.emitLabel(merge_lbl);
    }

    /// Assembles the complete SPIR-V 1.5 binary word slice.
    pub fn finish(self: *Builder, gpa: Allocator, local_x: u32, local_y: u32, local_z: u32) Allocator.Error![]u32 {
        const fn_ty = self.freshId();
        try emitInst(self.gpa, &self.types_consts, Op.type_function, &.{ fn_ty, self.t_void });

        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(gpa);

        // Header placeholders (patched after emitting all sections).
        try out.appendSlice(gpa, &.{ MAGIC, VERSION_1_5, 0, 0, 0 });

        // 1. Capabilities.
        try emitInst(gpa, &out, Op.capability, &.{1}); // Shader

        // 2. OpExtInstImport "GLSL.std.450".
        {
            var ops: std.ArrayList(u32) = .empty;
            defer ops.deinit(gpa);
            try ops.append(gpa, self.glsl_ext_id);
            try appendStr(gpa, &ops, "GLSL.std.450");
            try emitInst(gpa, &out, Op.ext_inst_import, ops.items);
        }

        // 3. Memory model: Logical, GLSL450.
        try emitInst(gpa, &out, Op.memory_model, &.{ 0, 1 });

        // 4. Entry point: GLCompute (5), "main", interfaces...
        {
            var ops: std.ArrayList(u32) = .empty;
            defer ops.deinit(gpa);
            try ops.append(gpa, 5); // GLCompute
            try ops.append(gpa, self.entry_fn_id);
            try appendStr(gpa, &ops, "main");
            try ops.appendSlice(gpa, self.interfaces.items);
            try emitInst(gpa, &out, Op.entry_point, ops.items);
        }

        // 5. Execution mode: LocalSize (17).
        try emitInst(gpa, &out, Op.execution_mode, &.{ self.entry_fn_id, 17, local_x, local_y, local_z });

        // 6. Annotations / decorations.
        try out.appendSlice(gpa, self.decorations.items);

        // 7. Types, constants, global variables.
        try out.appendSlice(gpa, self.types_consts.items);

        // 8. Function definition + entry block (all local vars first, then body).
        try emitInst(gpa, &out, Op.function, &.{ self.t_void, self.entry_fn_id, 0, fn_ty });
        const entry_lbl = self.freshId();
        try emitInst(gpa, &out, Op.label, &.{entry_lbl});
        try out.appendSlice(gpa, self.local_vars.items);
        try out.appendSlice(gpa, self.body.items);
        try emitInst(gpa, &out, Op.function_end, &.{});

        // Patch ID bound.
        out.items[3] = self.next_id;
        return out.toOwnedSlice(gpa);
    }
};

pub fn emitReduce64(sb: *Builder, wg: Id, tid: Id) Allocator.Error!void {
    inline for ([_]u32{ 32, 16, 8, 4, 2, 1 }) |stride| {
        const s_c = try sb.constU32(stride);
        const active = try sb.binOp(Op.u_less_than, sb.t_bool, tid, s_c);
        const RCtx = struct { wg: Id, tid: Id, s: Id };
        try sb.emitIf(active, RCtx{ .wg = wg, .tid = tid, .s = s_c }, struct {
            fn addPair(sb2: *Builder, rc: RCtx) Allocator.Error!void {
                const a = try sb2.loadWgF32(rc.wg, rc.tid);
                const b_val = try sb2.loadWgF32(rc.wg, try sb2.binOp(Op.i_add, sb2.t_u32, rc.tid, rc.s));
                try sb2.storeWgF32(rc.wg, rc.tid, try sb2.binOp(Op.f_add, sb2.t_f32, a, b_val));
            }
        }.addPair);
        try sb.workgroupBarrier();
    }
}

test "spv builder emits valid SPIR-V 1.5 header and vec_scale shader" {
    const gpa = std.testing.allocator;
    var b = try Builder.init(gpa);
    defer b.deinit();

    const a = try b.addStorageF32(0, 0);
    const out_buf = try b.addStorageF32(0, 1);
    _ = try b.addPushConstants(2);
    const n = try b.loadPushU32(0);
    const scale = try b.loadPushF32(1);
    const idx = try b.gid(0);
    const in_bounds = try b.binOp(Op.u_less_than, b.t_bool, idx, n);

    const Ctx = struct { a: Id, out_buf: Id, idx: Id, scale: Id };
    try b.emitIf(in_bounds, Ctx{ .a = a, .out_buf = out_buf, .idx = idx, .scale = scale }, struct {
        fn run(sb: *Builder, c: Ctx) Allocator.Error!void {
            const v = try sb.loadBufF32(c.a, c.idx);
            const r = try sb.binOp(Op.f_mul, sb.t_f32, v, c.scale);
            try sb.storeBufF32(c.out_buf, c.idx, r);
        }
    }.run);
    try b.ret();

    const words = try b.finish(gpa, 64, 1, 1);
    defer gpa.free(words);
    try std.testing.expect(words.len > 40);
    try std.testing.expectEqual(MAGIC, words[0]);
    try std.testing.expectEqual(VERSION_1_5, words[1]);
    try std.testing.expect(words[3] > 10);
}

test "GLSL.std.450 UnpackHalf2x16 and OpSGreaterThanEqual instruction numbers" {
    try std.testing.expectEqual(2, @backingInt(GlslExt.round_even));
    try std.testing.expectEqual(62, @backingInt(GlslExt.unpack_half_2x16));
    try std.testing.expectEqual(175, Op.s_greater_equal);
    try std.testing.expectEqual(42, @backingInt(Decoration.no_contraction));
}

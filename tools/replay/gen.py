#!/usr/bin/env python3
"""Generates crates/larp-gpu/src/replay/methods.rs: the recording methods a
capture puts in the function tables, and the player's calls of the same
methods (HOME-3048).

Each method: (table, slot, name, args, ret). An arg is (name, abi, enc):
  abi: This | u8 | u16 | u32 | i32 | u64 | usize | f32 | p (*const u8) | mp (*mut u8)
  enc: v            the value as it is
       o            an object of the run (mapped by the player)
       iid          16 bytes, or a null
       oo           out: an object the call hands out (mapped after the call)
       null         not recorded; the player passes a null
       b:EXPR       EXPR bytes at the pointer, or a null (EXPR in the args, as usize)
       bo:EXPR:STRIDE:OFF[,OFF]  as b, with objects at OFF in each STRIDE bytes
       c:NAME       custom: custom::enc_NAME(&mut rec, args..) / custom::dec_NAME(&mut rd) -> p
  ret: '' | u32 | i32 | u64 | mp
Methods with a `post:NAME` 6th field call custom::post_NAME(&mut rec, ret, args..)
after the call when capturing, and custom::play_post_NAME(&mut rd, ret, args..)
when playing.
"""
import sys

T = dict(DEVICE=0, LIST=1, NEWER_LIST=2, ALLOCATOR=3, QUEUE=4, NEWER_QUEUE=5, FENCE=6,
         DESCRIPTOR_HEAP=7, HEAP=8, RESOURCE=9, PIPELINE=10, ROOT=11, QUERY=12, SIGNATURE=13)
TABLE_PATH = dict(
    DEVICE='crate::device::FUNCTIONS', LIST='crate::list::LIST_FUNCTIONS',
    NEWER_LIST='crate::list::NEWER_LIST_FUNCTIONS', ALLOCATOR='crate::list::ALLOCATOR_FUNCTIONS',
    QUEUE='crate::queue::FUNCTIONS', NEWER_QUEUE='crate::queue::NEWER_FUNCTIONS',
    FENCE='crate::fence::FUNCTIONS', DESCRIPTOR_HEAP='crate::descriptor::FUNCTIONS',
    HEAP='crate::resource::HEAP_FUNCTIONS', RESOURCE='crate::resource::RESOURCE_FUNCTIONS',
    PIPELINE='crate::pipeline::FUNCTIONS', ROOT='crate::root::FUNCTIONS',
    QUERY='crate::query::FUNCTIONS', SIGNATURE='crate::signature::FUNCTIONS')

O = ('this', 'This', 'o')
IID = ('iid', 'p', 'iid')
OUT = ('out', 'mp', 'oo')

# Every table's object methods: QueryInterface, AddRef, Release.
def common(t):
    return [(t, 0, 'query', [O, IID, OUT], 'i32'),
            (t, 1, 'add_ref', [O], 'u32'),
            (t, 2, 'release', [O], 'u32')]

DEV = ('dev', 'This', 'o')
device = [
    ('DEVICE', 8, 'create_queue', [DEV, ('desc', 'p', 'b:16'), IID, OUT], 'i32'),
    ('DEVICE', 9, 'create_allocator', [DEV, ('kind', 'u32', 'v'), IID, OUT], 'i32'),
    ('DEVICE', 10, 'create_graphics', [DEV, ('desc', 'p', 'c:graphics'), IID, OUT], 'i32'),
    ('DEVICE', 11, 'create_compute', [DEV, ('desc', 'p', 'c:compute'), IID, OUT], 'i32'),
    ('DEVICE', 12, 'create_list', [DEV, ('nodes', 'u32', 'v'), ('kind', 'u32', 'v'), ('allocator', 'This', 'o'), ('pipeline', 'This', 'o'), IID, OUT], 'i32'),
    ('DEVICE', 14, 'create_descriptor_heap', [DEV, ('desc', 'p', 'b:32'), IID, OUT], 'i32', 'pre:descriptor_heap', 'post:descriptor_heap'),
    ('DEVICE', 16, 'create_root', [DEV, ('nodes', 'u32', 'v'), ('blob', 'p', 'b:size'), ('size', 'usize', 'v'), IID, OUT], 'i32'),
    ('DEVICE', 17, 'create_cbv', [DEV, ('desc', 'p', 'b:16'), ('handle', 'u64', 'v')], '', 'post:slot:handle'),
    ('DEVICE', 18, 'create_srv', [DEV, ('resource', 'This', 'o'), ('desc', 'p', 'b:40'), ('handle', 'u64', 'v')], '', 'post:slot:handle'),
    ('DEVICE', 19, 'create_uav', [DEV, ('resource', 'This', 'o'), ('counter', 'This', 'o'), ('desc', 'p', 'b:40'), ('handle', 'u64', 'v')], '', 'post:slot:handle'),
    ('DEVICE', 20, 'create_rtv', [DEV, ('resource', 'This', 'o'), ('desc', 'p', 'b:24'), ('handle', 'u64', 'v')], ''),
    ('DEVICE', 21, 'create_dsv', [DEV, ('resource', 'This', 'o'), ('desc', 'p', 'b:24'), ('handle', 'u64', 'v')], ''),
    ('DEVICE', 22, 'create_sampler', [DEV, ('desc', 'p', 'b:52'), ('handle', 'u64', 'v')], '', 'post:slot:handle'),
    ('DEVICE', 23, 'copy_descriptors', [DEV, ('dst_ranges', 'u32', 'v'), ('dst_starts', 'p', 'b:dst_ranges*8'), ('dst_sizes', 'p', 'b:dst_ranges*4'),
                                        ('src_ranges', 'u32', 'v'), ('src_starts', 'p', 'b:src_ranges*8'), ('src_sizes', 'p', 'b:src_ranges*4'), ('kind', 'u32', 'v')], ''),
    ('DEVICE', 24, 'copy_descriptors_simple', [DEV, ('count', 'u32', 'v'), ('dst', 'u64', 'v'), ('src', 'u64', 'v'), ('kind', 'u32', 'v')], ''),
    ('DEVICE', 27, 'create_committed', [DEV, ('heap', 'p', 'b:20'), ('heap_flags', 'u32', 'v'), ('desc', 'p', 'b:56'), ('state', 'u32', 'v'), ('clear', 'p', 'b:20'), IID, OUT], 'i32'),
    ('DEVICE', 28, 'create_heap', [DEV, ('desc', 'p', 'b:48'), IID, OUT], 'i32'),
    ('DEVICE', 29, 'create_placed', [DEV, ('heap', 'This', 'o'), ('offset', 'u64', 'v'), ('desc', 'p', 'b:56'), ('state', 'u32', 'v'), ('clear', 'p', 'b:20'), IID, OUT], 'i32'),
    ('DEVICE', 36, 'create_fence', [DEV, ('initial', 'u64', 'v'), ('flags', 'u32', 'v'), IID, OUT], 'i32', 'post:fence'),
    ('DEVICE', 39, 'create_query_heap', [DEV, ('desc', 'p', 'b:12'), IID, OUT], 'i32'),
    ('DEVICE', 41, 'create_signature', [DEV, ('desc', 'p', 'c:signature'), ('root', 'This', 'o'), IID, OUT], 'i32'),
    ('DEVICE', 48, 'create_queue_x', [DEV, ('desc', 'p', 'b:16'), IID, OUT], 'i32'),
    ('DEVICE', 61, 'create_sampler_x', [DEV, ('desc', 'p', 'b:108'), ('handle', 'u64', 'v')], '', 'post:slot:handle'),
    ('DEVICE', 62, 'create_compute_x', [DEV, ('desc', 'p', 'c:compute'), ('extensions', 'u32', 'v'), ('extended', 'p', 'null'), IID, OUT], 'i32'),
    ('DEVICE', 70, 'create_placed_srv', [DEV, ('resource', 'p', 'b:56'), ('desc', 'p', 'b:64'), ('handle', 'u64', 'v')], '', 'post:slot:handle'),
    ('DEVICE', 71, 'create_placed_uav', [DEV, ('resource', 'p', 'b:56'), ('desc', 'p', 'b:64'), ('handle', 'u64', 'v')], '', 'post:slot:handle'),
    ('DEVICE', 73, 'create_list_x', [DEV, ('desc', 'p', 'b:16'), ('allocator', 'This', 'o'), ('pipeline', 'This', 'o'), IID, OUT], 'i32'),
    ('DEVICE', 76, 'create_committed_x', [DEV, ('heap', 'p', 'b:20'), ('heap_flags', 'u32', 'v'), ('desc', 'p', 'b:56'), ('state', 'u32', 'v'), ('clear', 'p', 'b:20'), IID, OUT], 'i32'),
    ('DEVICE', 78, 'frame_set_interval', [DEV, ('output', 'This', 'v'), ('length', 'u32', 'v'), ('period', 'u32', 'v'), ('flags', 'u32', 'v')], 'i32'),
    ('DEVICE', 79, 'frame_schedule', [DEV, ('kind', 'u32', 'v'), ('offset', 'u32', 'v'), ('list', 'p', 'null'), ('flags', 'u32', 'v')], 'i32'),
    ('DEVICE', 80, 'frame_wait', [DEV, ('kind', 'u32', 'v'), ('timeout_ms', 'u32', 'v'), ('list', 'p', 'null'), ('flags', 'u32', 'v'), ('token', 'mp', 'c:room8')], 'i32'),
    ('DEVICE', 86, 'create_stream', [DEV, ('desc', 'p', 'c:stream'), IID, OUT], 'i32'),
    ('DEVICE', 127, 'create_committed3', [DEV, ('heap', 'p', 'b:20'), ('heap_flags', 'u32', 'v'), ('desc', 'p', 'b:64'), ('layout', 'u32', 'v'), ('clear', 'p', 'b:20'),
                                          ('protected', 'This', 'o'), ('castable_count', 'u32', 'v'), ('castable', 'p', 'b:castable_count*4'), IID, OUT], 'i32'),
    ('DEVICE', 133, 'create_at_address', [DEV, ('address', 'u64', 'v'), ('desc', 'p', 'b:64'), ('layout', 'u32', 'v'), ('clear', 'p', 'b:20'), IID, OUT], 'i32', 'pre:at_address'),
]

L = 'LIST'
lst = [
    (L, 9, 'close', [O], 'i32'),
    (L, 10, 'reset', [O, ('allocator', 'This', 'o'), ('pipeline', 'This', 'o')], 'i32', 'pre:list_reset'),
    (L, 12, 'draw', [O, ('a', 'u32', 'v'), ('b', 'u32', 'v'), ('c', 'u32', 'v'), ('d', 'u32', 'v')], ''),
    (L, 13, 'draw_indexed', [O, ('a', 'u32', 'v'), ('b', 'u32', 'v'), ('c', 'u32', 'v'), ('d', 'i32', 'v'), ('e', 'u32', 'v')], ''),
    (L, 14, 'dispatch', [O, ('x', 'u32', 'v'), ('y', 'u32', 'v'), ('z', 'u32', 'v')], ''),
    (L, 15, 'copy_buffer_region', [O, ('dst', 'This', 'o'), ('dst_offset', 'u64', 'v'), ('src', 'This', 'o'), ('src_offset', 'u64', 'v'), ('len', 'u64', 'v')], ''),
    (L, 16, 'copy_texture_region', [O, ('dst', 'p', 'bo:48:48:0'), ('x', 'u32', 'v'), ('y', 'u32', 'v'), ('z', 'u32', 'v'), ('src', 'p', 'bo:48:48:0'), ('source_box', 'p', 'b:24')], ''),
    (L, 17, 'copy_resource', [O, ('dst', 'This', 'o'), ('src', 'This', 'o')], ''),
    (L, 19, 'resolve', [O, ('dst', 'This', 'o'), ('dst_sub', 'u32', 'v'), ('src', 'This', 'o'), ('src_sub', 'u32', 'v'), ('format', 'u32', 'v')], ''),
    (L, 20, 'topology', [O, ('t', 'u32', 'v')], ''),
    (L, 21, 'viewports', [O, ('count', 'u32', 'v'), ('viewports', 'p', 'b:count*24')], ''),
    (L, 22, 'scissors', [O, ('count', 'u32', 'v'), ('rects', 'p', 'b:count*16')], ''),
    (L, 23, 'blend_factor', [O, ('factor', 'p', 'b:16')], ''),
    (L, 24, 'stencil_ref', [O, ('reference', 'u32', 'v')], ''),
    (L, 25, 'set_pipeline', [O, ('pipeline', 'This', 'o')], ''),
    (L, 26, 'barrier', [O, ('count', 'u32', 'v'), ('barriers', 'p', 'c:barriers')], 'u32'),
    (L, 28, 'begin_query', [O, ('heap', 'This', 'o'), ('kind', 'u32', 'v'), ('index', 'u32', 'v')], ''),
    (L, 29, 'end_query', [O, ('heap', 'This', 'o'), ('kind', 'u32', 'v'), ('index', 'u32', 'v')], ''),
    (L, 30, 'resolve_queries', [O, ('heap', 'This', 'o'), ('kind', 'u32', 'v'), ('first', 'u32', 'v'), ('count', 'u32', 'v'), ('buffer', 'This', 'o'), ('offset', 'u64', 'v')], ''),
    (L, 32, 'heaps', [O, ('count', 'u32', 'v'), ('heaps', 'p', 'bo:count*8:8:0')], ''),
    (L, 35, 'compute_table', [O, ('slot', 'u32', 'v'), ('handle', 'u64', 'v')], ''),
    (L, 36, 'graphics_table', [O, ('slot', 'u32', 'v'), ('handle', 'u64', 'v')], ''),
    (L, 37, 'compute_constant', [O, ('slot', 'u32', 'v'), ('value', 'u32', 'v'), ('offset', 'u32', 'v')], ''),
    (L, 38, 'graphics_constant', [O, ('slot', 'u32', 'v'), ('value', 'u32', 'v'), ('offset', 'u32', 'v')], ''),
    (L, 39, 'compute_constants', [O, ('slot', 'u32', 'v'), ('count', 'u32', 'v'), ('values', 'p', 'b:count*4'), ('offset', 'u32', 'v')], ''),
    (L, 40, 'graphics_constants', [O, ('slot', 'u32', 'v'), ('count', 'u32', 'v'), ('values', 'p', 'b:count*4'), ('offset', 'u32', 'v')], ''),
] + [(L, s, n, [O, ('slot', 'u32', 'v'), ('address', 'u64', 'a')], '') for s, n in
     [(41, 'compute_view'), (42, 'graphics_view'), (43, 'compute_srv'), (44, 'graphics_srv'), (45, 'compute_uav'), (46, 'graphics_uav')]] + [
    (L, 47, 'index_buffer', [O, ('view', 'p', 'b:16')], ''),
    (L, 48, 'vertex_buffers', [O, ('start', 'u32', 'v'), ('count', 'u32', 'v'), ('views', 'p', 'b:count*16')], ''),
    (L, 50, 'targets', [O, ('count', 'u32', 'v'), ('handles', 'p', 'b:if one_range != 0 { count.min(1) * 8 } else { count * 8 }'), ('one_range', 'i32', 'v'), ('depth', 'p', 'b:8')], ''),
    (L, 51, 'clear_dsv', [O, ('handle', 'u64', 'v'), ('flags', 'u32', 'v'), ('depth', 'f32', 'v'), ('stencil', 'u8', 'v'), ('count', 'u32', 'v'), ('rects', 'p', 'b:count*16')], ''),
    (L, 52, 'clear_rtv', [O, ('handle', 'u64', 'v'), ('color', 'p', 'b:16'), ('count', 'u32', 'v'), ('rects', 'p', 'b:count*16')], ''),
    (L, 56, 'set_marker', [O, ('metadata', 'u32', 'v'), ('data', 'p', 'b:size'), ('size', 'u32', 'v')], ''),
    (L, 57, 'begin_event', [O, ('metadata', 'u32', 'v'), ('data', 'p', 'b:size'), ('size', 'u32', 'v')], ''),
    (L, 58, 'end_event', [O], ''),
    (L, 59, 'execute_indirect', [O, ('signature', 'This', 'o'), ('max', 'u32', 'v'), ('arguments', 'This', 'o'), ('offset', 'u64', 'v'), ('count', 'This', 'o'), ('count_offset', 'u64', 'v')], ''),
    (L, 60, 'copy_memory', [O, ('dst', 'u64', 'a'), ('src', 'u64', 'a'), ('len', 'u64', 'v'), ('flags', 'u32', 'v')], ''),
    (L, 68, 'depth_bounds', [O, ('min', 'f32', 'v'), ('max', 'f32', 'v')], ''),
    (L, 69, 'write32', [O, ('address', 'u64', 'a'), ('value', 'u32', 'v'), ('flush', 'u32', 'v'), ('flags', 'u32', 'v')], ''),
    (L, 70, 'write64', [O, ('address', 'u64', 'a'), ('value', 'u64', 'v'), ('flush', 'u32', 'v'), ('flags', 'u32', 'v')], ''),
    (L, 71, 'wait_value', [O, ('address', 'u64', 'a'), ('comparison', 'u32', 'v'), ('reference', 'u32', 'v'), ('mask', 'u32', 'v'), ('flags', 'u32', 'v')], ''),
    (L, 72, 'wait_value64', [O, ('address', 'u64', 'a'), ('comparison', 'u32', 'v'), ('reference', 'u64', 'v'), ('flags', 'u32', 'v')], ''),
    (L, 78, 'dispatch_x', [O, ('x', 'u32', 'v'), ('y', 'u32', 'v'), ('z', 'u32', 'v'), ('flags', 'u32', 'v')], ''),
    (L, 83, 'copy_texture_region_x', [O, ('dst', 'p', 'bo:48:48:0'), ('x', 'u32', 'v'), ('y', 'u32', 'v'), ('z', 'u32', 'v'), ('src', 'p', 'bo:48:48:0'), ('source_box', 'p', 'b:24'), ('flags', 'u32', 'v')], ''),
    (L, 84, 'copy_resource_x', [O, ('dst', 'This', 'o'), ('src', 'This', 'o'), ('flags', 'u32', 'v')], ''),
    (L, 98, 'dispatch_mesh_x', [O, ('x', 'u32', 'v'), ('flags', 'u64', 'v'), ('indirect', 'u64', 'v'), ('payload', 'u64', 'v')], ''),
    (L, 124, 'shading_rate', [O, ('base_rate', 'u32', 'v'), ('combiners', 'p', 'b:8')], ''),
    (L, 125, 'shading_rate_image', [O, ('image', 'This', 'o')], ''),
    (L, 126, 'shading_rate_x', [O, ('settings', 'p', 'null')], ''),
    (L, 127, 'dispatch_mesh', [O, ('x', 'u32', 'v'), ('y', 'u32', 'v'), ('z', 'u32', 'v')], ''),
    (L, 129, 'sync_cache', [O, ('flags', 'u32', 'v'), ('control', 'u32', 'v'), ('address', 'u64', 'v'), ('size', 'u64', 'v')], ''),
    (L, 130, 'sync_wait', [O, ('flags', 'u32', 'v'), ('control', 'u32', 'v'), ('address', 'u64', 'v'), ('size', 'u64', 'v')], ''),
    (L, 137, 'reset_x', [O, ('allocator', 'This', 'o'), ('pipeline', 'This', 'o'), ('flags', 'u32', 'v')], 'i32', 'pre:list_reset_x'),
]
# Only newer lists: slot as in the newer table.
newer_list_only = [
    ('NEWER_LIST', 59, 'insert_gpu_marker', [O, ('opcode', 'u8', 'v'), ('data', 'p', 'b:size'), ('size', 'u32', 'v')], ''),
    ('NEWER_LIST', 142, 'quad_mask', [O, ('mask', 'u64', 'v')], ''),
    ('NEWER_LIST', 146, 'barrier_groups', [O, ('count', 'u32', 'v'), ('groups', 'p', 'c:groups')], ''),
    ('NEWER_LIST', 148, 'allocate_upload', [O, ('size', 'u32', 'v'), ('alignment', 'u32', 'v')], 'mp', 'post:upload'),
]

Q = 'QUEUE'
queue = [
    (Q, 10, 'execute', [O, ('count', 'u32', 'v'), ('lists', 'p', 'bo:count*8:8:0')], '', 'pre:execute', 'post:execute'),
    (Q, 11, 'q_set_marker', [O, ('metadata', 'u32', 'v'), ('data', 'p', 'b:size'), ('size', 'u32', 'v')], ''),
    (Q, 12, 'q_begin_event', [O, ('metadata', 'u32', 'v'), ('data', 'p', 'b:size'), ('size', 'u32', 'v')], ''),
    (Q, 13, 'q_end_event', [O], ''),
    (Q, 14, 'q_signal', [O, ('fence', 'This', 'o'), ('value', 'u64', 'v')], 'i32'),
    (Q, 15, 'q_wait', [O, ('fence', 'This', 'o'), ('value', 'u64', 'v')], 'i32'),
    (Q, 21, 'suspend', [O], 'i32'),
    (Q, 22, 'resume', [O], 'i32'),
    (Q, 30, 'present', [O, ('planes', 'u32', 'v'), ('plane_parameters', 'p', 'c:planes'), ('parameters', 'p', 'null')], 'i32', 'pre:present', 'post:present'),
    (Q, 32, 'signal2_x', [O, ('fence', 'This', 'o'), ('value', 'u64', 'v'), ('bottom', 'p', 'null'), ('top', 'p', 'null')], 'i32'),
    (Q, 33, 'execute_x', [O, ('count', 'u32', 'v'), ('lists', 'p', 'bo:count*8:8:0'), ('token', 'u64', 'v'), ('flags', 'u32', 'v')], '', 'pre:execute_x', 'post:execute_x'),
]
newer_queue_only = [
    ('NEWER_QUEUE', 14, 'q_insert_gpu_marker', [O, ('opcode', 'u8', 'v'), ('data', 'p', 'b:size'), ('size', 'u32', 'v')], ''),
]

others = [
    ('ALLOCATOR', 8, 'allocator_reset', [O], 'i32'),
    ('FENCE', 10, 'fence_signal', [O, ('value', 'u64', 'v')], 'i32', 'pre:fence_signal'),
    ('RESOURCE', 8, 'map', [O, ('sub', 'u32', 'v'), ('read', 'p', 'b:16'), ('out', 'mp', 'c:room8')], 'i32'),
    ('RESOURCE', 9, 'unmap', [O, ('sub', 'u32', 'v'), ('written', 'p', 'b:16')], ''),
]


def newer_list_slot(s):
    return s + 2 if s >= 59 else s


def newer_queue_slot(s):
    return s + 2 if s >= 14 else s


methods = []
for t in T:
    methods += [m + (('post:fence_release',) if t == 'FENCE' and m[1] == 2 else ()) for m in common(t)]
methods += device + lst + others + queue
methods += [('NEWER_LIST', newer_list_slot(m[1])) + m[2:] for m in lst]
methods += newer_list_only
methods += [('NEWER_QUEUE', newer_queue_slot(m[1])) + m[2:] for m in queue]
methods += newer_queue_only

RUST = dict(This='This', u8='u8', u16='u16', u32='u32', i32='i32', u64='u64', usize='usize', f32='f32',
            p='*const u8', mp='*mut u8')


def emit(out):
    w = out.write
    w('// Generated by tools/replay/gen.py; do not edit.\n')
    w('#![allow(clippy::all, clippy::pedantic, unused_variables, unused_mut, non_snake_case)]\n')
    w('use std::sync::atomic::{AtomicPtr, Ordering::Relaxed};\n')
    w('use crate::object::This;\n')
    w('use super::rec::{Rec, Rd};\n')
    w('use super::custom;\n\n')
    w('const NULLP: AtomicPtr<()> = AtomicPtr::new(std::ptr::null_mut());\n')
    w('const ROW: [AtomicPtr<()>; 160] = [NULLP; 160];\n')
    w('/// The methods the tables held before the capture put its own in.\n')
    w(f'static ORIG: [[AtomicPtr<()>; 160]; {len(T)}] = [ROW; {len(T)}];\n\n')
    seen = set()
    for m in methods:
        t, slot, name, args, ret = m[:5]
        hooks = m[5:]
        pre = [h[4:] for h in hooks if h.startswith('pre:')]
        post = [h[5:] for h in hooks if h.startswith('post:')]
        key = (t, slot)
        assert key not in seen, key
        seen.add(key)
        fname = f'w_{t.lower()}_{slot}'
        sig = ', '.join(f'{a}: {RUST[b]}' for a, b, _ in args)
        types = ', '.join(RUST[b] for a, b, _ in args)
        names = ', '.join(a for a, _, _ in args)
        rt = f' -> {RUST[ret]}' if ret else ''
        w(f'/// {t} {slot}: {name}\n')
        w(f'extern "system" fn {fname}({sig}){rt} {{\n')
        w(f'    // SAFETY: the method the table held, of this signature.\n')
        w(f'    let f: extern "system" fn({types}){rt} = unsafe {{ std::mem::transmute(ORIG[{T[t]}][{slot}].load(Relaxed)) }};\n')
        w(f'    if !super::capturing() {{ return f({names}); }}\n')
        w(f'    let mut r = Rec::new({T[t]}, {slot});\n')
        for a, b, e in args:
            if e == 'a':
                w(f'    r.v({a});\n')
                w(f'    super::mem::address_used({a});\n')
            elif e == 'v':
                if b in ('p', 'mp', 'This'):
                    w(f'    r.p({a});\n')
                else:
                    w(f'    r.v({a});\n')
            elif e == 'o':
                w(f'    r.p({a});\n')
            elif e == 'iid':
                w(f'    r.bytes({a}, 16);\n')
            elif e in ('oo', 'null'):
                pass
            elif e.startswith('b:'):
                expr = e[2:]
                w(f'    {{ let n: usize = {{ {expr_usize(expr, args)} }}; r.bytes({a}, n); }}\n')
            elif e.startswith('bo:'):
                expr = e[3:].split(':')[0]
                w(f'    {{ let n: usize = {{ {expr_usize(expr, args)} }}; r.bytes({a}, n); }}\n')
            elif e.startswith('c:'):
                prev = args[[x[0] for x in args].index(a) - 1][0]
                w(f'    custom::enc_{e[2:]}(&mut r, {prev} as u64, {a});\n')
            else:
                raise Exception(e)
        for h in pre:
            w(f'    custom::pre_{h}({names});\n')
        journaled = t in ('LIST', 'NEWER_LIST')
        if journaled:
            w('    let journaled = super::side::journal_begin();\n')
        w(f'    let ret = f({names});\n')
        if journaled:
            w('    if journaled { super::side::journal_flush(); }\n')
        for a, b, e in args:
            if e == 'oo':
                w(f'    r.v::<u64>(if {a}.is_null() {{ 0 }} else {{ unsafe {{ {a}.cast::<u64>().read_unaligned() }} }});\n')
        if ret:
            if ret == 'mp':
                w('    r.p(ret);\n')
            else:
                w('    r.v(ret);\n')
        for h in post:
            if ':' in h:
                n, arg = h.split(':')
                w(f'    custom::post_{n}(&mut r, {arg} as u64);\n')
            else:
                w(f'    custom::post_{h}(&mut r, ret, {names});\n')
        w('    r.finish();\n')
        w('    ret\n')
        w('}\n\n')
    # install
    w('/// Puts the recording methods in the tables (before the device exists).\n')
    w('pub(super) fn install() {\n')
    for m in methods:
        t, slot = m[0], m[1]
        w(f'    // SAFETY: no object of the table is out yet; the wrapper has the slot\'s signature.\n')
        w(f'    ORIG[{T[t]}][{slot}].store(unsafe {{ {TABLE_PATH[t]}.patch({slot}, w_{t.lower()}_{slot} as *const ()) }}.cast_mut(), Relaxed);\n')
    w('}\n\n')
    # play
    w('/// Plays one call record: the player\'s object\'s own method of that slot.\n')
    w('pub(super) fn play(table: u8, slot: u16, rd: &mut Rd<\'_>) -> Result<(), String> {\n')
    w('    match (table, slot) {\n')
    for m in methods:
        t, slot, name, args, ret = m[:5]
        post = [h[5:] for h in m[5:] if h.startswith('post:')]
        rt = f' -> {RUST[ret]}' if ret else ''
        types = ', '.join(RUST[b] for a, b, _ in args)
        names = ', '.join(a for a, _, _ in args)
        w(f'        ({T[t]}, {slot}) => {{\n')
        for a, b, e in args:
            if e == 'a':
                w(f'            let {a}: u64 = super::play::address(rd.v());\n')
            elif e == 'v':
                if b in ('p', 'mp', 'This'):
                    w(f'            let {a} = rd.p() as {RUST[b]};\n')
                else:
                    w(f'            let {a}: {RUST[b]} = rd.v();\n')
            elif e == 'o':
                w(f'            let {a}: This = rd.obj_made()?;\n')
            elif e == 'iid':
                w(f'            let {a} = rd.bytes().0.cast_const();\n')
            elif e == 'oo':
                w(f'            let {a} = rd.room(8);\n')
            elif e == 'null':
                w(f'            let {a}: {RUST[b]} = std::ptr::null_mut();\n')
            elif e.startswith('b:'):
                w(f'            let {a} = rd.bytes().0 as {RUST[b]};\n')
            elif e.startswith('bo:'):
                _, _, stride, offs = e.split(':')
                w(f'            let {a} = rd.bytes_objs({stride}, &[{offs}]) as {RUST[b]};\n')
            elif e.startswith('c:'):
                w(f'            let {a} = custom::dec_{e[2:]}(rd) as {RUST[b]};\n')
        this = args[0][0]
        w(f'            if {this}.is_null() {{ return Err("no object".into()); }}\n')
        w(f'            // SAFETY: the player\'s object of the slot\'s kind; its table\'s method has this signature.\n')
        w(f'            let f: extern "system" fn({types}){rt} = unsafe {{ std::mem::transmute(super::play::method({this}, {slot})) }};\n')
        w(f'            let ret = f({names});\n')
        for a, b, e in args:
            if e == 'oo':
                w(f'            let run = rd.p();\n')
                w(f'            super::play::handed_out(run, unsafe {{ {a}.cast::<u64>().read_unaligned() }});\n')
        if ret:
            if ret == 'mp':
                w('            let was = rd.p();\n')
                w(f'            super::play::returned({T[t]}, {slot}, was, ret as u64);\n')
            else:
                w(f'            let was: {RUST[ret]} = rd.v();\n')
                w(f'            super::play::returned({T[t]}, {slot}, was as u64, ret as u64);\n')
        for h in post:
            if ':' in h:
                n, arg = h.split(':')
                w(f'            custom::play_post_{n}(rd, {arg} as u64);\n')
            else:
                w(f'            custom::play_post_{h}(rd, ret, {names});\n')
        w('            Ok(())\n')
        w('        }\n')
    w('        _ => Err(format!("no player for table {table} slot {slot}")),\n')
    w('    }\n')
    w('}\n\n')
    w('/// Every recorded method: (table, slot, name).\n')
    w('pub(super) const METHODS: &[(u8, u16, &str)] = &[\n')
    for m in methods:
        w(f'    ({T[m[0]]}, {m[1]}, "{m[2]}"),\n')
    w('];\n')


def expr_usize(expr, args):
    # Make the args the expression names usize locals.
    used = [a for a, b, e in args if a in expr.replace('(', ' ').replace(')', ' ').replace('*', ' ').replace('{', ' ').replace('}', ' ').split() and b not in ('p', 'mp', 'This')]
    lets = ''.join(f'let {a} = {a} as usize; ' for a in used if a != 'one_range')
    if 'one_range' in expr:
        lets += 'let one_range = one_range as i64; '
    return lets + expr


if __name__ == '__main__':
    with open(sys.argv[1], 'w') as f:
        emit(f)

//! The arguments of a captured list's indirect executions, read back: the
//! records an execution ran (its count, at most its max), decoded by its
//! command signature's layout into the stretch's [`Work`].
//!
//! During a capture only, each `ExecuteIndirect` of a captured list asks
//! for a copy of its records (and its count) into the capture's arguments
//! buffer ([`super::args_space`]). The copies are recorded at the list's
//! next mark or its close, under a stretch of their own
//! ([`COPIES`]), so the executions' own stretches keep their time; they
//! read what the executions read, as nothing between an execution and the
//! next mark writes (a draw, dispatch, copy or clear takes a mark first).

use super::export::Work;

/// The name of the stretch the copies are recorded under.
pub(crate) const COPIES: &str = "gpuprof: indirect arguments read back";

/// What a signature's one draw or dispatch argument is (PC numbering, as
/// `crate::draw::State::execute_indirect` takes them).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ArgKind {
    /// `D3D12_DRAW_ARGUMENTS`: vertices, instances, first vertex, first instance.
    Draw,
    /// `D3D12_DRAW_INDEXED_ARGUMENTS`: indices, instances, first index, base, first instance.
    Indexed,
    /// `D3D12_DISPATCH_ARGUMENTS`: x, y, z.
    Dispatch,
    /// `D3D12_DISPATCH_MESH_ARGUMENTS`: x, y, z.
    Mesh,
}

impl ArgKind {
    /// The kind of PC argument type `kind`.
    pub(crate) fn of(kind: u32) -> Option<ArgKind> {
        match kind {
            0 => Some(ArgKind::Draw),
            1 => Some(ArgKind::Indexed),
            2 => Some(ArgKind::Dispatch),
            10 => Some(ArgKind::Mesh),
            _ => None,
        }
    }

    /// Bytes of the argument.
    pub(crate) fn size(self) -> u32 {
        match self {
            ArgKind::Draw => 16,
            ArgKind::Indexed => 20,
            ArgKind::Dispatch | ArgKind::Mesh => 12,
        }
    }
}

/// A command signature's record: `stride` bytes, its draw or dispatch
/// argument `at` bytes in (behind any root constants or views before it).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Layout {
    pub(crate) kind: ArgKind,
    pub(crate) stride: u32,
    pub(crate) at: u32,
}

impl Layout {
    /// Whether a record holds its argument.
    pub(crate) fn fits(&self) -> bool {
        self.stride > 0 && self.at.checked_add(self.kind.size()).is_some_and(|end| end <= self.stride)
    }
}

/// One execution's records as read back: `bytes` holds `max` records of
/// `layout` (fewer if the copy was cut), `count` the count buffer's value
/// if the execution had one. A dispatch's program runs `group_threads`
/// threads a group if known. The execution's work, with
/// `indirect_decoded` 1.
pub(crate) fn decode(
    layout: Layout,
    bytes: &[u8],
    max: u32,
    count: Option<u32>,
    group_threads: Option<u64>,
) -> Work {
    let mut work = Work {
        indirect_decoded: 1,
        ..Work::default()
    };
    if !layout.fits() {
        return Work {
            indirect_undecoded: 1,
            ..Work::default()
        };
    }
    let records = count.map_or(max, |c| c.min(max));
    let word = |record: &[u8], i: usize| {
        let at = layout.at as usize + i * 4;
        u32::from_le_bytes([record[at], record[at + 1], record[at + 2], record[at + 3]])
    };
    for record in bytes.chunks_exact(layout.stride as usize).take(records as usize) {
        work.indirect_records += 1;
        let w = match layout.kind {
            ArgKind::Draw => Work::draw(word(record, 0), word(record, 1), false),
            ArgKind::Indexed => Work::draw(word(record, 0), word(record, 1), true),
            ArgKind::Dispatch => Work::dispatch([word(record, 0), word(record, 1), word(record, 2)], group_threads),
            ArgKind::Mesh => Work::mesh([word(record, 0), word(record, 1), word(record, 2)]),
        };
        // The record's amounts, not another direct call.
        work.groups = work.groups.saturating_add(w.groups);
        work.threads = work.threads.saturating_add(w.threads);
        work.threads_unknown += w.threads_unknown;
        work.vertices = work.vertices.saturating_add(w.vertices);
        work.indices = work.indices.saturating_add(w.indices);
        work.instances = work.instances.saturating_add(w.instances);
        work.mesh_groups = work.mesh_groups.saturating_add(w.mesh_groups);
    }
    work
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn layout(kind: ArgKind, stride: u32, at: u32) -> Layout {
        Layout { kind, stride, at }
    }

    #[test]
    fn gpuprof_args_decode_draws_and_indexed_draws() {
        let draws = bytes(&[3, 2, 0, 0, 6, 10, 3, 1]);
        let w = decode(layout(ArgKind::Draw, 16, 0), &draws, 2, None, None);
        assert_eq!((w.vertices, w.instances, w.indirect_records, w.indirect_decoded), (66, 12, 2, 1));
        assert_eq!((w.draws, w.indirect), (0, 0));
        let indexed = bytes(&[36, 100, 0, 0, 0, 12, 1, 5, 7, 0]);
        let w = decode(layout(ArgKind::Indexed, 20, 0), &indexed, 2, None, None);
        assert_eq!((w.indices, w.instances, w.vertices), (3612, 101, 0));
    }

    #[test]
    fn gpuprof_args_decode_dispatches_and_mesh_dispatches() {
        let records = bytes(&[120, 68, 1, 2, 3, 4]);
        let w = decode(layout(ArgKind::Dispatch, 12, 0), &records, 2, None, Some(64));
        assert_eq!((w.groups, w.threads, w.threads_unknown), (120 * 68 + 24, (120 * 68 + 24) * 64, 0));
        let w = decode(layout(ArgKind::Dispatch, 12, 0), &records, 2, None, None);
        assert_eq!((w.threads, w.threads_unknown), (0, 2));
        let w = decode(layout(ArgKind::Mesh, 12, 0), &records, 2, None, None);
        assert_eq!((w.mesh_groups, w.groups, w.mesh_dispatches), (120 * 68 + 24, 0, 0));
    }

    #[test]
    fn gpuprof_args_decode_takes_the_count_and_a_stride_with_root_constants() {
        // Two root constants before a dispatch's x, y, z, and 4 bytes of padding: 24 bytes.
        let records = bytes(&[0xdead, 0xbeef, 4, 4, 1, 0, 0xdead, 0xbeef, 8, 1, 1, 0, 0xdead, 0xbeef, 9, 9, 9, 0]);
        let at = layout(ArgKind::Dispatch, 24, 8);
        let w = decode(at, &records, 3, Some(2), Some(32));
        assert_eq!((w.groups, w.threads, w.indirect_records), (24, 24 * 32, 2));
        // A count past the max runs the max; a count of 0 runs nothing.
        assert_eq!(decode(at, &records, 3, Some(1000), None).indirect_records, 3);
        let none = decode(at, &records, 3, Some(0), None);
        assert_eq!((none.indirect_records, none.groups, none.indirect_decoded), (0, 0, 1));
        // A copy cut short decodes the records it holds.
        assert_eq!(decode(at, &records[..30], 3, None, None).indirect_records, 1);
        // A record without room for its argument is not decoded.
        let w = decode(layout(ArgKind::Draw, 12, 0), &records, 1, None, None);
        assert_eq!((w.indirect_decoded, w.indirect_undecoded, w.indirect_records), (0, 1, 0));
        assert_eq!(ArgKind::of(10), Some(ArgKind::Mesh));
        assert_eq!(ArgKind::of(105), None);
    }
}

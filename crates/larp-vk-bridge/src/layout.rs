//! A dispatch's user SGPRs, filled as the console's command processor fills
//! them from the root arguments (`larp-shader` `resource`): a descriptor
//! table as the 32-bit title address of its range (the program sets the
//! high half to 0), a root descriptor as its 64-bit address, root constants
//! as themselves. Where each parameter lands is the program's root layout
//! (`NativeProgram::layout`).

use larp_shader::native::{HwStage, RootParam, RootType};

/// What the title set for a root parameter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RootArg {
    /// A descriptor table: the title address of its first slot.
    Table(u64),
    /// A root descriptor: its title address.
    Address(u64),
    Constants(Vec<u32>),
}

/// Why the user SGPRs cannot be filled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayoutError {
    /// A parameter of a kind the bridge does not fill (heap addresses,
    /// immediate samplers, others).
    Kind(RootType),
    /// The title set nothing, or something of another kind, for slot `n`.
    Unset(u8),
    /// A table's range lies at or above 4 GiB: the program's 32-bit pointer
    /// cannot name it.
    TableAbove4G(u8),
    /// A parameter lands past the program's user SGPRs.
    Past(u8),
}

impl std::fmt::Display for LayoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Kind(k) => write!(f, "a root parameter of kind {k:?}"),
            Self::Unset(s) => write!(f, "root parameter {s} unset or of another kind"),
            Self::TableAbove4G(s) => write!(f, "root table {s} at or above 4 GiB"),
            Self::Past(s) => write!(f, "root parameter {s} past the user SGPRs"),
        }
    }
}

/// The `n` user SGPRs of a compute program with root layout `layout`, from
/// the title's root arguments (`arg(slot)`). Dwords no parameter fills are 0.
pub fn user_sgprs(
    layout: &[RootParam],
    n: u8,
    arg: impl Fn(u8) -> Option<RootArg>,
) -> Result<Vec<u32>, LayoutError> {
    let mut out = vec![0u32; usize::from(n)];
    for p in layout {
        let at = usize::from(HwStage::Cs.user_sgpr(p.user_data));
        let count = p.sgprs as usize;
        let words: Vec<u32> = match (p.root, arg(p.slot)) {
            (RootType::Table, Some(RootArg::Table(first))) => {
                let range = first.wrapping_add(u64::from(p.table_offset_dwords) * 4);
                let low = u32::try_from(range).map_err(|_| LayoutError::TableAbove4G(p.slot))?;
                vec![low, 0]
            }
            (RootType::Descriptor, Some(RootArg::Address(a))) => vec![a as u32, (a >> 32) as u32],
            (RootType::Constants, Some(RootArg::Constants(c))) => c,
            (RootType::Table | RootType::Descriptor | RootType::Constants, _) => {
                return Err(LayoutError::Unset(p.slot));
            }
            (k, _) => return Err(LayoutError::Kind(k)),
        };
        if count == 0 {
            continue;
        }
        if at + count > out.len() {
            return Err(LayoutError::Past(p.slot));
        }
        for (k, slot) in out[at..at + count].iter_mut().enumerate() {
            *slot = words.get(k).copied().unwrap_or(0);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn param(root: RootType, slot: u8, user_data: u8, sgprs: u32, offset: u32) -> RootParam {
        RootParam {
            root,
            table_offset_dwords: offset,
            sgprs,
            base_register: 0,
            user_data,
            slot,
        }
    }

    #[test]
    fn roots_land_where_the_layout_says() {
        let layout = [
            param(RootType::Constants, 0, 0, 2, 0),
            param(RootType::Table, 1, 2, 1, 0),
            param(RootType::Table, 1, 3, 1, 16),
            param(RootType::Descriptor, 2, 4, 2, 0),
        ];
        let arg = |s| match s {
            0 => Some(RootArg::Constants(vec![7, 8, 9])),
            1 => Some(RootArg::Table(0x1000_0040)),
            2 => Some(RootArg::Address(0x12_3456_7890)),
            _ => None,
        };
        let u = user_sgprs(&layout, 8, arg).unwrap();
        // The second range of the table starts 16 dwords (two slots) in.
        assert_eq!(u, [7, 8, 0x1000_0040, 0x1000_0080, 0x3456_7890, 0x12, 0, 0]);
    }

    #[test]
    fn what_the_bridge_cannot_fill_is_named() {
        let t = [param(RootType::Table, 3, 0, 2, 0)];
        assert_eq!(
            user_sgprs(&t, 4, |_| Some(RootArg::Table(1 << 32))),
            Err(LayoutError::TableAbove4G(3))
        );
        assert_eq!(
            user_sgprs(&t, 4, |_| Some(RootArg::Address(0))),
            Err(LayoutError::Unset(3))
        );
        assert_eq!(
            user_sgprs(&t, 1, |_| Some(RootArg::Table(0x100))),
            Err(LayoutError::Past(3))
        );
        let h = [param(RootType::ResourceHeap, 0, 0, 1, 0)];
        assert_eq!(
            user_sgprs(&h, 4, |_| None),
            Err(LayoutError::Kind(RootType::ResourceHeap))
        );
        // A two-SGPR table: the high half is 0.
        assert_eq!(
            user_sgprs(&t, 2, |_| Some(RootArg::Table(0x2000))),
            Ok(vec![0x2000, 0])
        );
    }
}

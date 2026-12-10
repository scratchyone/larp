//! Just enough of a DXIL container to know the stage, the thread-group
//! shape and (mesh shaders) the group-shared and output sizes, from `PSV0`.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Pixel,
    Vertex,
    Geometry,
    Hull,
    Domain,
    Compute,
    Mesh,
    Amplification,
    Other(u8),
}

impl Stage {
    pub fn from_psv(kind: u8) -> Stage {
        match kind {
            0 => Stage::Pixel,
            1 => Stage::Vertex,
            2 => Stage::Geometry,
            3 => Stage::Hull,
            4 => Stage::Domain,
            5 => Stage::Compute,
            13 => Stage::Mesh,
            14 => Stage::Amplification,
            k => Stage::Other(k),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Stage::Pixel => "ps",
            Stage::Vertex => "vs",
            Stage::Geometry => "gs",
            Stage::Hull => "hs",
            Stage::Domain => "ds",
            Stage::Compute => "cs",
            Stage::Mesh => "ms",
            Stage::Amplification => "as",
            Stage::Other(_) => "other",
        }
    }

    /// Stages whose warps come in thread groups (and so in blocks).
    pub fn has_groups(self) -> bool {
        matches!(self, Stage::Compute | Stage::Mesh | Stage::Amplification)
    }
}

#[derive(Clone, Debug, Default)]
pub struct Psv {
    pub stage: Option<Stage>,
    pub threads: Option<[u32; 3]>,
    pub ms_groupshared: Option<u32>,
    pub ms_max_vertices: Option<u32>,
    pub ms_max_primitives: Option<u32>,
    pub payload_bytes: Option<u32>,
}

fn u32_at(b: &[u8], o: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(o..o + 4)?.try_into().ok()?))
}

fn u16_at(b: &[u8], o: usize) -> Option<u16> {
    Some(u16::from_le_bytes(b.get(o..o + 2)?.try_into().ok()?))
}

/// One container part: its fourcc and data.
pub type Part<'a> = ([u8; 4], &'a [u8]);

/// The parts of a `DXBC` container.
pub fn parts(b: &[u8]) -> Result<Vec<Part<'_>>, String> {
    if b.get(0..4) != Some(b"DXBC") {
        return Err("not a DXBC/DXIL container (no DXBC magic)".into());
    }
    let count = u32_at(b, 28).ok_or("truncated container header")? as usize;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let off = u32_at(b, 32 + 4 * i).ok_or("truncated part table")? as usize;
        let cc: [u8; 4] = b
            .get(off..off + 4)
            .ok_or("part offset out of range")?
            .try_into()
            .unwrap();
        let size = u32_at(b, off + 4).ok_or("truncated part header")? as usize;
        let data = b
            .get(off + 8..off + 8 + size)
            .ok_or("part runs past the end")?;
        out.push((cc, data));
    }
    Ok(out)
}

pub fn psv(b: &[u8]) -> Result<Psv, String> {
    let parts = parts(b)?;
    if !parts.iter().any(|(cc, _)| cc == b"DXIL") {
        return Err("container has no DXIL part".into());
    }
    let Some((_, p)) = parts.iter().find(|(cc, _)| cc == b"PSV0") else {
        return Ok(Psv::default());
    };
    let size = u32_at(p, 0).ok_or("truncated PSV0")? as usize;
    let info = p.get(4..4 + size).ok_or("truncated PSV0 runtime info")?;
    let mut out = Psv::default();
    if size >= 36 {
        out.stage = Some(Stage::from_psv(info[24]));
    }
    if size >= 48 {
        let t = [
            u32_at(info, 36).unwrap(),
            u32_at(info, 40).unwrap(),
            u32_at(info, 44).unwrap(),
        ];
        if t.iter().all(|&v| v > 0) {
            out.threads = Some(t);
        }
    }
    match out.stage {
        Some(Stage::Mesh) => {
            out.ms_groupshared = u32_at(info, 0);
            out.payload_bytes = u32_at(info, 8);
            out.ms_max_vertices = u16_at(info, 12).map(u32::from);
            out.ms_max_primitives = u16_at(info, 14).map(u32::from);
        }
        Some(Stage::Amplification) => out.payload_bytes = u32_at(info, 0),
        _ => {}
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn container(parts: &[(&[u8; 4], Vec<u8>)]) -> Vec<u8> {
        let header = 32 + 4 * parts.len();
        let mut offsets = Vec::new();
        let mut body = Vec::new();
        for (cc, data) in parts {
            offsets.push((header + body.len()) as u32);
            body.extend_from_slice(*cc);
            body.extend_from_slice(&(data.len() as u32).to_le_bytes());
            body.extend_from_slice(data);
        }
        let mut b = b"DXBC".to_vec();
        b.extend_from_slice(&[0; 16]);
        b.extend_from_slice(&1u16.to_le_bytes());
        b.extend_from_slice(&0u16.to_le_bytes());
        b.extend_from_slice(&((header + body.len()) as u32).to_le_bytes());
        b.extend_from_slice(&(parts.len() as u32).to_le_bytes());
        for o in offsets {
            b.extend_from_slice(&o.to_le_bytes());
        }
        b.extend(body);
        b
    }

    fn psv0(stage: u8, union: [u8; 16], threads: [u32; 3]) -> Vec<u8> {
        let mut info = union.to_vec();
        info.extend_from_slice(&[0; 8]);
        info.push(stage);
        info.extend_from_slice(&[0; 11]);
        for t in threads {
            info.extend_from_slice(&t.to_le_bytes());
        }
        let mut p = (info.len() as u32).to_le_bytes().to_vec();
        p.extend(info);
        p
    }

    #[test]
    fn compute_threads() {
        let b = container(&[
            (b"DXIL", vec![0; 8]),
            (b"PSV0", psv0(5, [0; 16], [64, 2, 1])),
        ]);
        let p = psv(&b).unwrap();
        assert_eq!(p.stage, Some(Stage::Compute));
        assert_eq!(p.threads, Some([64, 2, 1]));
    }

    #[test]
    fn mesh_info() {
        let mut u = [0u8; 16];
        u[0..4].copy_from_slice(&4096u32.to_le_bytes());
        u[8..12].copy_from_slice(&16u32.to_le_bytes());
        u[12..14].copy_from_slice(&64u16.to_le_bytes());
        u[14..16].copy_from_slice(&126u16.to_le_bytes());
        let b = container(&[(b"PSV0", psv0(13, u, [128, 1, 1])), (b"DXIL", vec![])]);
        let p = psv(&b).unwrap();
        assert_eq!(p.stage, Some(Stage::Mesh));
        assert_eq!(p.ms_groupshared, Some(4096));
        assert_eq!(p.ms_max_vertices, Some(64));
        assert_eq!(p.ms_max_primitives, Some(126));
        assert_eq!(p.threads, Some([128, 1, 1]));
    }

    #[test]
    fn rejects_non_containers() {
        assert!(psv(b"BC\xc0\xde").is_err());
        let b = container(&[(b"PSV0", psv0(0, [0; 16], [0; 3]))]);
        assert!(psv(&b).unwrap_err().contains("no DXIL"));
    }
}

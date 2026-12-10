//! D3D12 work graphs: making a graph program from DXIL libraries and
//! recording `SetProgram` + `DispatchGraph`.
//!
//! Self-contained (the `windows` crate and std only): `tools/wg-bench`
//! builds this same file into its own program (`#[path]`), so the bench
//! measures the code the layer would run.

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{Interface, PCWSTR};

/// The device's work graphs tier (`D3D12_OPTIONS21`); not supported when
/// the runtime does not know the query.
pub fn tier(device: &ID3D12Device) -> D3D12_WORK_GRAPHS_TIER {
    let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS21::default();
    // SAFETY: a plain query into a struct of the size given.
    let ok = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS21,
            (&raw mut o).cast(),
            size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS21>() as u32,
        )
    };
    if ok.is_ok() { o.WorkGraphsTier } else { D3D12_WORK_GRAPHS_TIER_NOT_SUPPORTED }
}

/// A node ID: name and array index.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct NodeId {
    pub name: String,
    pub index: u32,
}

impl NodeId {
    pub fn new(name: &str, index: u32) -> Self {
        Self { name: name.to_owned(), index }
    }
}

/// A broadcasting-launch node made from a library export, renamed and with
/// its outputs pointed elsewhere: how one shader serves at many nodes
/// (one copy per level of a chain, or per dispatch slot). The runtime takes
/// the nodes of one name as one node array, also for its cycle check: the
/// levels of a chain take a name each (`Fan3`), not an index of one name
/// (`Fan[3]`, whose `Fan` -> `CLeaf` -> `Fan` is a cycle; `tools/wg-bench`).
#[derive(Clone, Debug)]
pub struct ShaderNode {
    /// The library export.
    pub shader: String,
    /// The node's ID, for the shader's own `[NodeID]`.
    pub rename: Option<NodeId>,
    /// `(output index, new target)`; for an output array, the target of its
    /// first element.
    pub outputs: Vec<(u32, NodeId)>,
    /// `pLocalRootArgumentsTableIndex`: the node's record in the table of
    /// local root arguments (`SetProgram`), for shaders with a local root
    /// signature.
    pub local_root_index: Option<u32>,
    /// `pMaxDispatchGrid`: the largest grid its records may carry, for a
    /// shader whose records carry the grid (`SV_DispatchGrid`).
    pub max_grid: Option<[u32; 3]>,
    /// `pIsProgramEntry`: the node takes records from the command list. A
    /// node no other node outputs to "must either specify this attribute,
    /// or it must be separately indicated when constructing the work graph"
    /// (WorkGraphs.md, `[NodeIsProgramEntry]`); listing a renamed copy in
    /// `pEntrypoints` alone is refused by the runtime ("not declared program
    /// entries", windy, 2026-12-10).
    pub program_entry: bool,
}

/// A DXIL library: every export (`exports` empty), or the listed ones,
/// each `(name, the library's name for it)` (a rename when they differ).
#[derive(Clone, Debug)]
pub struct Library<'a> {
    pub dxil: &'a [u8],
    pub exports: Vec<(String, String)>,
}

/// A local root signature and the exports it is associated with.
#[derive(Clone, Debug)]
pub struct LocalRoot {
    pub root: ID3D12RootSignature,
    pub exports: Vec<String>,
}

/// One work graph of a state object.
#[derive(Clone, Debug, Default)]
pub struct GraphDesc {
    pub program: String,
    /// Listed entry points; nodes nothing outputs to are entries anyway.
    pub entrypoints: Vec<NodeId>,
    /// Explicitly defined nodes (renamed copies); the runtime adds the rest
    /// by following the outputs of these and of the entry points.
    pub nodes: Vec<ShaderNode>,
}

/// A work graph program of a made state object.
pub struct Graph {
    pub index: u32,
    pub program: D3D12_PROGRAM_IDENTIFIER,
    pub memory: D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS,
    pub entrypoints: Vec<(NodeId, u32, u32)>,
}

impl Graph {
    /// The entry index of `node` and its record size, if it is an entry.
    pub fn entry(&self, node: &NodeId) -> Option<(u32, u32)> {
        self.entrypoints.iter().find(|(n, _, _)| n == node).map(|&(_, i, s)| (i, s))
    }
}

pub struct StateObject {
    pub object: ID3D12StateObject,
    pub graphs: Vec<Graph>,
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Everything the descriptors point at, kept alive and in place for the
/// call that reads them: boxed, so pushing more never moves what is held.
#[derive(Default)]
#[allow(clippy::vec_box)]
struct Arena {
    strings: Vec<Box<[u16]>>,
    ids: Vec<Box<D3D12_NODE_ID>>,
    id_lists: Vec<Box<[D3D12_NODE_ID]>>,
    outputs: Vec<Box<[D3D12_NODE_OUTPUT_OVERRIDES]>>,
    launches: Vec<Box<D3D12_BROADCASTING_LAUNCH_OVERRIDES>>,
    nodes: Vec<Box<[D3D12_NODE]>>,
    graphs: Vec<Box<D3D12_WORK_GRAPH_DESC>>,
    indices: Vec<Box<u32>>,
    entries: Vec<Box<windows::core::BOOL>>,
    grids: Vec<Box<[u32; 3]>>,
    exports: Vec<Box<[D3D12_EXPORT_DESC]>>,
    names: Vec<Box<[PCWSTR]>>,
}

impl Arena {
    fn str(&mut self, s: &str) -> PCWSTR {
        let b = wide(s).into_boxed_slice();
        let p = PCWSTR(b.as_ptr());
        self.strings.push(b);
        p
    }

    fn id(&mut self, n: &NodeId) -> D3D12_NODE_ID {
        D3D12_NODE_ID { Name: self.str(&n.name), ArrayIndex: n.index }
    }

    fn id_ptr(&mut self, n: &NodeId) -> *const D3D12_NODE_ID {
        let id = Box::new(self.id(n));
        let p: *const D3D12_NODE_ID = &*id;
        self.ids.push(id);
        p
    }
}

/// Makes one executable state object holding `libraries` (whole DXIL
/// libraries, every export), the global root signature `root` and the work
/// graphs `graphs`, and reads back each graph's program identifier,
/// backing memory needs and entry points.
pub fn create(
    device: &ID3D12Device5,
    libraries: &[&[u8]],
    root: &ID3D12RootSignature,
    graphs: &[GraphDesc],
) -> windows::core::Result<StateObject> {
    let libraries: Vec<Library> = libraries.iter().map(|dxil| Library { dxil, exports: Vec::new() }).collect();
    create_with(device, &libraries, root, &[], graphs)
}

/// [`create`] with libraries whose exports are listed (and renamed), and
/// local root signatures associated with exports.
pub fn create_with(
    device: &ID3D12Device5,
    libraries: &[Library],
    root: &ID3D12RootSignature,
    locals: &[LocalRoot],
    graphs: &[GraphDesc],
) -> windows::core::Result<StateObject> {
    let mut arena = Arena::default();
    let libs: Vec<D3D12_DXIL_LIBRARY_DESC> = libraries
        .iter()
        .map(|l| {
            let exports: Box<[D3D12_EXPORT_DESC]> = l
                .exports
                .iter()
                .map(|(name, from)| D3D12_EXPORT_DESC {
                    Name: arena.str(name),
                    ExportToRename: if from == name { PCWSTR::null() } else { arena.str(from) },
                    Flags: D3D12_EXPORT_FLAG_NONE,
                })
                .collect();
            let desc = D3D12_DXIL_LIBRARY_DESC {
                DXILLibrary: D3D12_SHADER_BYTECODE { pShaderBytecode: l.dxil.as_ptr().cast(), BytecodeLength: l.dxil.len() },
                NumExports: exports.len() as u32,
                pExports: if exports.is_empty() { std::ptr::null_mut() } else { exports.as_ptr().cast_mut() },
            };
            arena.exports.push(exports);
            desc
        })
        .collect();
    let local_descs: Vec<D3D12_LOCAL_ROOT_SIGNATURE> = locals
        .iter()
        .map(|l| D3D12_LOCAL_ROOT_SIGNATURE { pLocalRootSignature: std::mem::ManuallyDrop::new(Some(l.root.clone())) })
        .collect();
    let global = D3D12_GLOBAL_ROOT_SIGNATURE { pGlobalRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())) };
    for g in graphs {
        let entries: Box<[D3D12_NODE_ID]> = g.entrypoints.iter().map(|n| arena.id(n)).collect();
        let mut nodes = Vec::with_capacity(g.nodes.len());
        for n in &g.nodes {
            let outs: Box<[D3D12_NODE_OUTPUT_OVERRIDES]> = n
                .outputs
                .iter()
                .map(|(i, to)| D3D12_NODE_OUTPUT_OVERRIDES {
                    OutputIndex: *i,
                    pNewName: arena.id_ptr(to),
                    pAllowSparseNodes: std::ptr::null(),
                    pMaxRecords: std::ptr::null(),
                    pMaxRecordsSharedWithOutputIndex: std::ptr::null(),
                })
                .collect();
            let local = n.local_root_index.map(|i| {
                let b = Box::new(i);
                let p: *const u32 = &*b;
                arena.indices.push(b);
                p
            });
            let launch = Box::new(D3D12_BROADCASTING_LAUNCH_OVERRIDES {
                pLocalRootArgumentsTableIndex: local.unwrap_or(std::ptr::null()),
                pProgramEntry: if n.program_entry {
                    let b = Box::new(windows::core::BOOL::from(true));
                    let p: *const windows::core::BOOL = &*b;
                    arena.entries.push(b);
                    p
                } else {
                    std::ptr::null()
                },
                pNewName: n.rename.as_ref().map_or(std::ptr::null(), |r| arena.id_ptr(r)),
                pShareInputOf: std::ptr::null(),
                pDispatchGrid: std::ptr::null(),
                pMaxDispatchGrid: match n.max_grid {
                    Some(g) => {
                        let b = Box::new(g);
                        let p: *const [u32; 3] = &*b;
                        arena.grids.push(b);
                        p.cast()
                    }
                    None => std::ptr::null(),
                },
                NumOutputOverrides: outs.len() as u32,
                pOutputOverrides: if outs.is_empty() { std::ptr::null() } else { outs.as_ptr() },
            });
            let shader = arena.str(&n.shader);
            nodes.push(D3D12_NODE {
                NodeType: D3D12_NODE_TYPE_SHADER,
                Anonymous: D3D12_NODE_0 {
                    Shader: D3D12_SHADER_NODE {
                        Shader: shader,
                        OverridesType: D3D12_NODE_OVERRIDES_TYPE_BROADCASTING_LAUNCH,
                        Anonymous: D3D12_SHADER_NODE_0 { pBroadcastingLaunchOverrides: &*launch },
                    },
                },
            });
            arena.outputs.push(outs);
            arena.launches.push(launch);
        }
        let nodes = nodes.into_boxed_slice();
        let desc = Box::new(D3D12_WORK_GRAPH_DESC {
            ProgramName: arena.str(&g.program),
            Flags: D3D12_WORK_GRAPH_FLAG_NONE,
            NumEntrypoints: entries.len() as u32,
            pEntrypoints: if entries.is_empty() { std::ptr::null() } else { entries.as_ptr() },
            NumExplicitlyDefinedNodes: nodes.len() as u32,
            pExplicitlyDefinedNodes: if nodes.is_empty() { std::ptr::null() } else { nodes.as_ptr() },
        });
        arena.id_lists.push(entries);
        arena.nodes.push(nodes);
        arena.graphs.push(desc);
    }
    let mut subs: Vec<D3D12_STATE_SUBOBJECT> = libs
        .iter()
        .map(|l| D3D12_STATE_SUBOBJECT { Type: D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, pDesc: (l as *const D3D12_DXIL_LIBRARY_DESC).cast() })
        .collect();
    subs.push(D3D12_STATE_SUBOBJECT { Type: D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE, pDesc: (&raw const global).cast() });
    // The associations point at their local root signature's subobject:
    // room for all of them first, so the array never moves.
    subs.reserve(2 * locals.len() + graphs.len());
    let mut associations: Vec<D3D12_SUBOBJECT_TO_EXPORTS_ASSOCIATION> = Vec::with_capacity(locals.len());
    for (l, desc) in locals.iter().zip(&local_descs) {
        subs.push(D3D12_STATE_SUBOBJECT { Type: D3D12_STATE_SUBOBJECT_TYPE_LOCAL_ROOT_SIGNATURE, pDesc: (desc as *const D3D12_LOCAL_ROOT_SIGNATURE).cast() });
        let names: Box<[PCWSTR]> = l.exports.iter().map(|e| arena.str(e)).collect();
        associations.push(D3D12_SUBOBJECT_TO_EXPORTS_ASSOCIATION {
            // SAFETY: the element just pushed; `subs` does not grow past its reservation.
            pSubobjectToAssociate: unsafe { subs.as_ptr().add(subs.len() - 1) },
            NumExports: names.len() as u32,
            pExports: names.as_ptr().cast_mut(),
        });
        arena.names.push(names);
    }
    for a in &associations {
        subs.push(D3D12_STATE_SUBOBJECT {
            Type: D3D12_STATE_SUBOBJECT_TYPE_SUBOBJECT_TO_EXPORTS_ASSOCIATION,
            pDesc: (a as *const D3D12_SUBOBJECT_TO_EXPORTS_ASSOCIATION).cast(),
        });
    }
    for g in &arena.graphs {
        subs.push(D3D12_STATE_SUBOBJECT { Type: D3D12_STATE_SUBOBJECT_TYPE_WORK_GRAPH, pDesc: (&**g as *const D3D12_WORK_GRAPH_DESC).cast() });
    }
    let desc = D3D12_STATE_OBJECT_DESC {
        Type: D3D12_STATE_OBJECT_TYPE_EXECUTABLE,
        NumSubobjects: subs.len() as u32,
        pSubobjects: subs.as_ptr(),
    };
    // SAFETY: every pointer in `desc` points into `libs`, `global`, `subs`
    // or `arena`, all alive until the call returns.
    let made: windows::core::Result<ID3D12StateObject> = unsafe { device.CreateStateObject(&desc) };
    drop(std::mem::ManuallyDrop::into_inner(global.pGlobalRootSignature));
    for d in local_descs {
        drop(std::mem::ManuallyDrop::into_inner(d.pLocalRootSignature));
    }
    let object = made?;
    let props: ID3D12StateObjectProperties1 = object.cast()?;
    let wg: ID3D12WorkGraphProperties = object.cast()?;
    let mut out = Vec::with_capacity(graphs.len());
    for g in graphs {
        let name = wide(&g.program);
        // SAFETY: plain queries on a made state object with a live name.
        unsafe {
            let program = props.GetProgramIdentifier(PCWSTR(name.as_ptr()));
            let index = wg.GetWorkGraphIndex(PCWSTR(name.as_ptr()));
            let mut memory = D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS::default();
            wg.GetWorkGraphMemoryRequirements(index, &mut memory);
            let mut entrypoints = Vec::new();
            for n in &g.entrypoints {
                let id_name = wide(&n.name);
                let e = wg.GetEntrypointIndex(index, D3D12_NODE_ID { Name: PCWSTR(id_name.as_ptr()), ArrayIndex: n.index });
                if e != u32::MAX {
                    entrypoints.push((n.clone(), e, wg.GetEntrypointRecordSizeInBytes(index, e)));
                }
            }
            out.push(Graph { index, program, memory, entrypoints });
        }
    }
    Ok(StateObject { object, graphs: out })
}

/// Records `SetProgram` for `graph` with its backing memory `backing`
/// (`initialize`: the first use of that memory by this graph, or after
/// another graph used it) and the table of local root arguments `local`.
///
/// # Safety
/// `list` is open, `backing` is a live UAV-state buffer range of at least
/// the graph's `MinSizeInBytes`, and the program's state object is held
/// until the list has run.
pub unsafe fn set_program(
    list: &ID3D12GraphicsCommandList10,
    graph: &Graph,
    backing: D3D12_GPU_VIRTUAL_ADDRESS_RANGE,
    local: D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE,
    initialize: bool,
) {
    let desc = D3D12_SET_PROGRAM_DESC {
        Type: D3D12_PROGRAM_TYPE_WORK_GRAPH,
        Anonymous: D3D12_SET_PROGRAM_DESC_0 {
            WorkGraph: D3D12_SET_WORK_GRAPH_DESC {
                ProgramIdentifier: graph.program,
                Flags: if initialize { D3D12_SET_WORK_GRAPH_FLAG_INITIALIZE } else { D3D12_SET_WORK_GRAPH_FLAG_NONE },
                BackingMemory: backing,
                NodeLocalRootArgumentsTable: local,
            },
        },
    };
    // SAFETY: per the caller.
    unsafe { list.SetProgram(&desc) };
}

/// Records from the CPU for one entry point: `count` records of `stride`
/// bytes at `records`.
#[derive(Clone, Copy)]
pub struct CpuInput {
    pub entry: u32,
    pub records: *const u8,
    pub count: u32,
    pub stride: u32,
}

/// Records one `DispatchGraph` with CPU records for several entry points
/// (`D3D12_DISPATCH_MODE_MULTI_NODE_CPU_INPUT`; one input uses the single
/// node mode). The records are copied into the list by the call.
///
/// # Safety
/// `list` is open with a work graph program set; every input's records
/// are readable for the call.
pub unsafe fn dispatch_cpu(list: &ID3D12GraphicsCommandList10, inputs: &[CpuInput]) {
    let nodes: Vec<D3D12_NODE_CPU_INPUT> = inputs
        .iter()
        .map(|i| D3D12_NODE_CPU_INPUT {
            EntrypointIndex: i.entry,
            NumRecords: i.count,
            pRecords: i.records.cast(),
            RecordStrideInBytes: u64::from(i.stride),
        })
        .collect();
    let desc = if let [one] = nodes.as_slice() {
        D3D12_DISPATCH_GRAPH_DESC { Mode: D3D12_DISPATCH_MODE_NODE_CPU_INPUT, Anonymous: D3D12_DISPATCH_GRAPH_DESC_0 { NodeCPUInput: *one } }
    } else {
        D3D12_DISPATCH_GRAPH_DESC {
            Mode: D3D12_DISPATCH_MODE_MULTI_NODE_CPU_INPUT,
            Anonymous: D3D12_DISPATCH_GRAPH_DESC_0 {
                MultiNodeCPUInput: D3D12_MULTI_NODE_CPU_INPUT {
                    NumNodeInputs: nodes.len() as u32,
                    pNodeInputs: nodes.as_ptr(),
                    NodeInputStrideInBytes: size_of::<D3D12_NODE_CPU_INPUT>() as u64,
                },
            },
        }
    };
    // SAFETY: per the caller; `nodes` lives across the call.
    unsafe { list.DispatchGraph(&desc) };
}

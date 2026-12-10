//! The Vulkan side of draw recording (feature `vulkan`, P3): [`VkSink`]
//! takes what `Sent` sends a host list (root arguments, draws and
//! dispatches, batched `ExecuteIndirect`s) onto a larp-rhi list through
//! `larp_rhi_rec::Recorder`, which keeps D3D12's list semantics. With the
//! feature off none of this is compiled and the D3D12 path is untouched.
//!
//! What still records only on D3D12 (each call site is named in
//! `handoffs/vulkan/P3-recording.md`, with the `Recorder` call it maps to):
//! the direct calls in `State::dispatch` / `dispatch_mesh` / `draw` /
//! `draw_indexed` / `execute_indirect`, the IA/OM/RS state setters, and the
//! clears and resolves in `list.rs`. They take `&HostList`, so they move
//! when the host list itself can be a Vulkan list (V4's lane).
// Nothing constructs a `VkSink` until a host list can be a Vulkan list.
#![allow(dead_code)]

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU64, Ordering};

use larp_rhi::Device;
use larp_rhi_rec::{Action, ParamKind, Point, PushLayout, RecordArg, Recorder, Resolve};
use windows::Win32::Graphics::Direct3D12::*;

use super::{Arg, RootSink};
use crate::host::{BatchArg, BatchKind};

/// Root arguments the bound layout has no place for (a layout out of step
/// with the root signature): counted, never recorded.
pub(crate) static REFUSED: AtomicU64 = AtomicU64::new(0);

pub(crate) const fn action(kind: BatchKind) -> Action {
    match kind {
        BatchKind::DispatchMesh => Action::DispatchMesh,
        BatchKind::Dispatch => Action::Dispatch,
        BatchKind::Draw => Action::Draw,
        BatchKind::DrawIndexed => Action::DrawIndexed,
    }
}

pub(crate) const fn record_arg(a: BatchArg) -> RecordArg {
    match a {
        BatchArg::Constant { param, dest_offset, count } => RecordArg::Constant { param, dest_offset, count },
        BatchArg::Cbv { param } | BatchArg::Srv { param } | BatchArg::Uav { param } => RecordArg::View { param },
    }
}

/// A root signature's parameters as push layout kinds: the one function
/// both the pipeline lane (dxil-spirv's root-signature remap, V2) and this
/// recorder lay push data out with. `D3D12_ROOT_PARAMETER` and
/// `D3D12_ROOT_PARAMETER1` agree on the type and the constants' count.
pub(crate) fn param_kinds(params: &[D3D12_ROOT_PARAMETER1]) -> Vec<ParamKind> {
    params
        .iter()
        .map(|p| match p.ParameterType {
            D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE => ParamKind::Table,
            // SAFETY: the union's member for this type.
            D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS => ParamKind::Constants(unsafe { p.Anonymous.Constants.Num32BitValues }),
            _ => ParamKind::View,
        })
        .collect()
}

/// [`param_kinds`] packed from byte 0 of the push range.
pub(crate) fn push_layout(params: &[D3D12_ROOT_PARAMETER1]) -> Result<PushLayout, larp_rhi_rec::LayoutError> {
    PushLayout::packed(&param_kinds(params), 0, larp_rhi::PUSH_BYTES)
}

/// One host list's recording on Vulkan, as `Sent` drives it.
pub(crate) struct VkSink<'a, D: Device> {
    pub id: u64,
    pub seq: Cell<u64>,
    pub rec: RefCell<&'a mut Recorder<D>>,
    pub list: RefCell<&'a mut D::List>,
    pub resolve: &'a dyn Resolve,
}

const fn point(compute: bool) -> Point {
    if compute { Point::Compute } else { Point::Graphics }
}

impl<D: Device> RootSink for VkSink<'_, D> {
    fn sink_id(&self) -> u64 {
        self.id
    }

    fn inline_seq(&self) -> u64 {
        self.seq.get()
    }

    unsafe fn root_constants(&self, compute: bool, param: u32, words: &[u32], offset: u32) {
        if self.rec.borrow_mut().root_constants(point(compute), param, words, offset).is_err() {
            REFUSED.fetch_add(1, Ordering::Relaxed);
        }
    }

    unsafe fn root_argument(&self, compute: bool, param: u32, kind: Arg, value: u64) {
        let mut rec = self.rec.borrow_mut();
        let done = match kind {
            Arg::Table => rec.root_table(point(compute), param, value, self.resolve),
            Arg::Srv | Arg::RtasSrv | Arg::Cbv | Arg::Uav => rec.root_view(point(compute), param, value, self.resolve),
            Arg::Constants => unreachable!("constants use RootSink::root_constants"),
        };
        if done.is_err() {
            REFUSED.fetch_add(1, Ordering::Relaxed);
        }
    }

    unsafe fn action(&self, kind: BatchKind, args: &[u32; 5]) {
        let mut list = self.list.borrow_mut();
        self.rec.borrow_mut().action(&mut list, action(kind), args);
    }

    unsafe fn execute_batch(
        &self,
        _root: Option<&ID3D12RootSignature>,
        kind: BatchKind,
        args: &[BatchArg],
        stride: u32,
        count: u32,
        fill: &mut dyn FnMut(&mut [u8]),
    ) -> bool {
        let mut records = vec![0u8; stride as usize * count as usize];
        fill(&mut records);
        let args: Vec<RecordArg> = args.iter().map(|a| record_arg(*a)).collect();
        let mut list = self.list.borrow_mut();
        match self.rec.borrow_mut().execute_records(&mut list, action(kind), &args, stride, &records, self.resolve) {
            Ok(_) => true,
            Err(_) => {
                REFUSED.fetch_add(1, Ordering::Relaxed);
                false
            }
        }
    }

    fn gpu_work(&self) {}

    fn breadcrumb(&self, _what: &dyn Fn() -> String) {}
}

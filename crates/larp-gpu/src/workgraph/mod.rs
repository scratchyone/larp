//! D3D12 work graphs: the state objects and launches (`exec`), and the
//! frame compiler's backend that records a dependence level of dispatches
//! as one launch (`level`, `LARP_FRAMEC_WG`).

// (shared with tools/wg-exact by `#[path]`: not all of it is used here)
#[allow(dead_code)]
pub(crate) mod exec;
pub(crate) mod level;

//! The card's own state of title resources, for a capture's start and for
//! the oracle: what the card wrote and keeps on the host, which title
//! memory does not hold (decision 0007: "the host keeps what it writes into
//! a texture on the host, so the texture's title memory holds what it held
//! before").
//!
//! Interface (owned by HOME-3048; the census and the bodies are a helper's):
//! - [`snapshot`]: called at a frame boundary with every queue idle and the
//!   submit thread drained. Hands each piece of state to the sink.
//! - [`seed`]: called by the player after the creation stream has played
//!   and title memory is restored, before the window plays. Puts each piece
//!   back so the layer's next use of it is as the run's would have been.
//! - The oracle is [`snapshot`] into a sink that hashes.
//!
//! Keys name a piece by what both processes share: a title resource's GPU
//! address and subresource, a handle's value, never a host object's address.

/// What names one piece of card state.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Key {
    /// What kind of piece: a texture's host copy, a buffer's, a streamed
    /// level, ... (the helper's census fixes the list).
    pub kind: u16,
    /// The title's GPU address of the resource (or the handle's value).
    pub address: u64,
    /// The subresource, or 0.
    pub sub: u32,
}

/// Where [`snapshot`] hands its pieces.
pub trait Sink {
    /// One piece: its key, the bookkeeping that goes with it (layout,
    /// format, footprint, freshness; opaque to the sink) and its bytes.
    fn put(&mut self, key: &Key, meta: &[u8], bytes: &[u8]) -> anyhow::Result<()>;
}

/// Where [`seed`] takes the pieces from.
pub trait Source {
    /// Every key held, in order.
    fn keys(&self) -> Vec<Key>;
    /// A piece's bookkeeping and bytes.
    fn get(&self, key: &Key) -> anyhow::Result<(Vec<u8>, Vec<u8>)>;
}

/// Hands every piece of the card's state of title resources to `sink`.
pub fn snapshot(_sink: &mut dyn Sink) -> anyhow::Result<()> {
    anyhow::bail!("replay::card::snapshot: not written yet")
}

/// Puts every piece of `source` back.
pub fn seed(_source: &dyn Source) -> anyhow::Result<()> {
    anyhow::bail!("replay::card::seed: not written yet")
}

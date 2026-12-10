//! Exact incremental execution, `LARP_INCR=off|verify|on` (default off):
//! a title execution whose inputs are what they were when it last ran,
//! whose program is deterministic, and whose outputs still hold what that
//! run wrote is not run again; the card keeps what it holds.
//!
//! # What is followed
//!
//! Title memory is the one name space: a buffer view's range, a texture's
//! whole memory (`crate::render_graph::Access`, the spans the render graph
//! already resolves for a dispatch's views and root views). Placed
//! resources over the same heap memory, transient pools and the frame heaps
//! name the same bytes, so a write through one is a write of the others:
//! aliasing needs nothing of its own.
//!
//! Every byte has a version ([`engine`]): the card's (the full key of the
//! execution that last wrote it, or a fresh number for work not followed)
//! and the CPU's (a stamp from the write watch's journal, or from the fed
//! heap's announcements, which are the only way the card gets those bytes).
//! An execution's key ([`Exec::key`]) is everything it depends on but
//! memory: the pipeline (by a serial no other pipeline of the run has), the
//! root arguments, every descriptor its stages read as the title's records
//! had them at the bind, the grid. Its full key is that with the versions of
//! every byte it reads. Its output version is a function of the full key
//! (and, for writes that may leave bytes as they were, of the versions
//! under them).
//!
//! # Why a skip is exact
//!
//! By induction over the card's order of execution (host submission order;
//! within a list, recorded order), with the invariant that between lists
//! the card holds, byte for byte, what running every title command would
//! have left (the engine's two models agree):
//! 1. A version names bytes: two equal versions of a span are equal bytes.
//!    A card version is written only by running an execution whose full
//!    key determines what it writes (its program deterministic, its inputs
//!    the bytes their versions name, its key everything else the card
//!    reads); a fresh version is never written twice; a CPU stamp changes
//!    with every CPU write the card can get.
//! 2. A skipped execution's full key is computed from the symbolic model,
//!    which is the model of running everything, so its output version is
//!    what running it would write. It is skipped only if the physical
//!    model gives every byte it writes that version (with no CPU write
//!    since), i.e. the card already holds those bytes; or, within a list,
//!    if a later skip makes the models agree again before anything that
//!    runs reads or writes those bytes and before the list ends
//!    ([`engine::Engine::decide`] takes back every skip that does not).
//! 3. So every execution that runs reads what it would have read, writes
//!    what it would have written, and every list ends with the card as the
//!    title's commands would have left it.
//! 1 rests on these, each a rule of the code here or the mechanism list
//! below: the determinism checker ([`determinism`]) is conservative; the
//! key covers every input the host program reads besides title memory;
//! every card write to title memory in a list is told to the executor
//! (a command that tells nothing is taken as writing anything,
//! `HostList::note_gpu_work`); the write watch and the feed see every CPU
//! write the card gets. Verify mode tests 1 on real play: it runs every
//! execution, hashes outputs, and compares each version's bytes with the
//! bytes it had when first written.
//!
//! Early cutoff is by construction: an execution that runs again with an
//! unchanged full key writes the version it wrote before, so what reads
//! its output after it keeps its full key.
//!
//! # How the card skips
//!
//! A skippable command is recorded under D3D12 predication on a word of
//! the list's scratch memory that reads 1 (run). At the list's submission,
//! in submission order, [`submitted`] decides the list and writes 0 for
//! each skip. Lists are recorded in parallel and submitted in another
//! order, so nothing is decided at recording. A predicated command leaves
//! barriers, layouts, queries, timestamps and render passes as they were
//! recorded: the title's barriers still run (a barrier with nothing before
//! it costs the card little), layouts are what the records state whether
//! or not the command ran, and the card zones' marks are outside the
//! predication.
//!
//! # Alignment
//!
//! Correctness needs none: the memo is content-addressed (a version is
//! the full key that wrote it). The census aligns an execution with the
//! frame before's by (program, occurrence of the program in the frame),
//! only to say why one ran (key changed, CPU-dirty read, card-written
//! read, outputs overwritten).
//!
//! # The mechanisms a skip meets (and what is done)
//!
//! - Barriers (`crate::barriers`), layouts: recorded as ever; predication
//!   does not reach them. The title's layouts after a skipped command are
//!   the ones its records state.
//! - Render passes: only dispatches are skipped so far; a predicated draw
//!   inside a render pass is allowed by D3D12 too.
//! - Queries and timestamps (`crate::query`, `crate::cardzones`): not
//!   predicated; an occlusion query around a skipped draw would count 0,
//!   so draws inside open queries must never be skipped (no draws are).
//! - Indirect arguments written by a skipped dispatch: title memory like
//!   any other output; still held, by the rule. Indirect dispatches
//!   themselves are not skipped yet (`crate::indirect`'s clamp is recorded
//!   outside predication and reads the arguments).
//! - Pass fusion (`crate::render_graph`): independent; a moved dispatch is
//!   logged where it is recorded.
//! - Batching (`LARP_OPT_DRAW_BATCH`): off while the executor is on.
//! - Shadow copies and their copy-back (`crate::shadow`, `crate::copyback`):
//!   a card write copied back to title memory is a CPU write in the
//!   journal (`crate::watch::wrote`): conservative (the read is CPU-dirty).
//! - Fed heap (`crate::heapfeed`): its announcements stamp its pages
//!   ([`fed`]); the card's own frame heaps are written by the card alone.
//! - Clears, copies, resolves (`crate::list`): told as writes of their
//!   destination's memory; other work told nothing writes anything.
//! - Draws: their render targets and depth, or anything if a stage stores.
//! - Upscalers (`crate::dlss`): DLSS tells its output; FSR and the
//!   sharpener tell nothing (anything).
//! - Host textures made or remade (`crate::resource`): a remade texture's
//!   bytes are not its title memory's; see the report (not followed yet).
//! - The layer's own lists (present, frame generation, captures): they do
//!   not write title textures' memory except as listed above.
//! - Hot reloads and replacement shaders: never followed
//!   ([`PipelineFacts::program`]).

pub(crate) mod determinism;
pub(crate) mod engine;
mod runtime;

pub(crate) use engine::{Exec, Kind, Mix};
pub(crate) use runtime::*;

#[cfg(test)]
mod tests;

//! The sources part of the kept-translation key (`larp-gpu` `shader_cache`
//! `build`): BLAKE3 of each `larp_shader::sources()` entry and then
//! `shader_cache.rs`, each length-prefixed, as `build` hashes them.

fn main() {
    let sources = larp_shader::sources();
    let mut hash = blake3::Hasher::new();
    for source in sources.iter().copied().chain([include_str!("../../larp-gpu/src/shader_cache.rs")]) {
        hash.update(&(source.len() as u64).to_le_bytes());
        hash.update(source.as_bytes());
    }
    println!("{} entries {}", sources.len() + 1, hash.finalize().to_hex());
}

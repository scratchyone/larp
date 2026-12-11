//! The card side of [`super::snapshot`] and [`super::seed`]: read backs and
//! uploads of the census's rows that are done (textures, twins, placed
//! textures, buffer copies), and the bookkeeping that goes with them.

use std::collections::BTreeMap;
use std::sync::Arc;

use windows::Win32::Graphics::Direct3D12::*;

use super::{BufferMeta, Key, Meta, Sink, Source, Tally, TextureMeta, flag, kind, variant_of};
use crate::barriers;
use crate::host::{Host, HostList};
use crate::hostmem::Pool;
use crate::resource::{HostTexture, ReplayTexture};

/// One subresource's place in a read back or upload buffer.
#[derive(Clone, Copy)]
struct Sub {
    offset: u64,
    pitch: u32,
    row_bytes: u32,
    rows: u32,
    depth: u32,
    format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
    width: u32,
    height: u32,
}

/// Every subresource's footprint, packed one after the other, and the
/// bytes they take.
fn footprints(host: &Host, texture: &ID3D12Resource, count: u32) -> (Vec<Sub>, u64) {
    let n = count as usize;
    let mut f = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); n];
    let mut rows = vec![0u32; n];
    let mut row_bytes = vec![0u64; n];
    let mut total = 0u64;
    // SAFETY: a live texture; outputs for `count` subresources.
    unsafe {
        let desc = texture.GetDesc();
        host.device.GetCopyableFootprints(
            &desc,
            0,
            count,
            0,
            Some(f.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            Some(row_bytes.as_mut_ptr()),
            Some(&mut total),
        );
    }
    let subs = (0..n)
        .map(|i| Sub {
            offset: f[i].Offset,
            pitch: f[i].Footprint.RowPitch,
            row_bytes: row_bytes[i] as u32,
            rows: rows[i],
            depth: f[i].Footprint.Depth,
            format: f[i].Footprint.Format,
            width: f[i].Footprint.Width,
            height: f[i].Footprint.Height,
        })
        .collect();
    (subs, total)
}

fn placed(sub: &Sub) -> D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
        Offset: sub.offset,
        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
            Format: sub.format,
            Width: sub.width,
            Height: sub.height,
            Depth: sub.depth,
            RowPitch: sub.pitch,
        },
    }
}

/// Records a copy between subresource `index` of `texture` and `buffer` at
/// `sub`'s footprint (`to_buffer`: texture into buffer).
fn copy_sub(
    list: &ID3D12GraphicsCommandList,
    texture: &ID3D12Resource,
    index: u32,
    buffer: &ID3D12Resource,
    sub: &Sub,
    to_buffer: bool,
) {
    // SAFETY: both resources live until the list has run; borrowed pointers.
    unsafe {
        let b = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(buffer),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: placed(sub),
            },
        };
        let t = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(texture),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: index,
            },
        };
        if to_buffer {
            list.CopyTextureRegion(&b, 0, 0, 0, &t, None);
        } else {
            list.CopyTextureRegion(&t, 0, 0, 0, &b, None);
        }
    }
}

/// The layout of each subresource, as the host texture's bookkeeping has
/// it (`HostTexture::layouts`: one for all, or one each).
fn layouts_each(texture: &HostTexture, count: u32) -> Vec<u32> {
    let mut each = vec![barriers::LAYOUT_UNDEFINED; count as usize];
    for (sub, layout) in texture.layouts() {
        if sub == barriers::WHOLE {
            each.fill(layout);
        } else if let Some(l) = each.get_mut(sub[0] as usize) {
            *l = layout;
        }
    }
    each
}

fn subresources(texture: &HostTexture) -> u32 {
    let [mips, slices, planes] = texture.shape();
    mips * slices * planes
}

fn host_words(texture: &ID3D12Resource) -> (D3D12_RESOURCE_DESC, [u64; 8]) {
    // SAFETY: a live texture.
    let d = unsafe { texture.GetDesc() };
    let words = [
        d.Dimension.0 as u64,
        d.Width,
        u64::from(d.Height),
        u64::from(d.DepthOrArraySize),
        u64::from(d.MipLevels),
        d.Format.0 as u64,
        u64::from(d.SampleDesc.Count),
        d.Flags.0 as u64,
    ];
    (d, words)
}

fn close_and_run(host: &Host, list: HostList) {
    list.close();
    host.execute(&[&list]);
}

/// Reads every subresource of `texture` (a title texture's host copy, or
/// with `own` a layer-owned one resting in that legacy state) and hands
/// each to `sink` under `key` with its subresource index.
fn read_texture(
    host: &Host,
    sink: &mut dyn Sink,
    tally: &mut Tally,
    texture: &HostTexture,
    key: Key,
    title: [u32; 14],
    flags: u32,
) -> anyhow::Result<()> {
    let count = subresources(texture);
    let (desc, words) = host_words(&texture.texture);
    let own = texture.rest();
    let layouts = match own {
        Some(rest) => vec![rest; count as usize],
        None => layouts_each(texture, count),
    };
    let meta_of = |sub: &Sub, layout: u32, extra: u32| TextureMeta {
        host: words,
        title,
        layout,
        row_bytes: sub.row_bytes,
        rows: sub.rows,
        depth: sub.depth,
        flags: flags | extra | if own.is_some() { flag::OWN } else { 0 },
    };
    let (subs, total) = footprints(host, &texture.texture, count);
    if desc.SampleDesc.Count > 1 {
        for (i, sub) in subs.iter().enumerate() {
            let k = Key {
                sub: i as u32,
                ..key
            };
            sink.put(
                &k,
                &Meta::Texture(meta_of(sub, layouts[i], flag::MSAA_UNREAD)).encode(),
                &[],
            )?;
            tally.skip(k, "multisampled: no copy reads it");
        }
        return Ok(());
    }
    let defined = |i: usize| own.is_some() || layouts[i] != barriers::LAYOUT_UNDEFINED;
    let buffer = host
        .read_back_buffer(Pool::Diagnostics, total.max(1))
        .ok_or_else(|| anyhow::anyhow!("card snapshot: no read-back buffer of {total} bytes"))?;
    let list = host.new_list()?;
    match own {
        Some(rest) => {
            let to = D3D12_RESOURCE_STATE_COPY_SOURCE;
            let rest = D3D12_RESOURCE_STATES(rest as i32);
            // SAFETY: an open list; a texture of the layer's in its resting state.
            unsafe {
                if rest != to {
                    list.list.ResourceBarrier(&[crate::host::transition(
                        &texture.texture,
                        rest,
                        to,
                    )]);
                }
                for (i, sub) in subs.iter().enumerate() {
                    copy_sub(&list.list, &texture.texture, i as u32, &buffer, sub, true);
                }
                if rest != to {
                    list.list.ResourceBarrier(&[crate::host::transition(
                        &texture.texture,
                        to,
                        rest,
                    )]);
                }
            }
        }
        None => {
            // Every submission has run: the texture is in the layouts they
            // left, and this list takes it to where a copy reads it and
            // back (as `crate::capture`'s target dumps do).
            let (there, back) = barriers::bracket(texture, barriers::ACCESS_COPY_SOURCE);
            barriers::record_textures(&list.list, &there);
            for (i, sub) in subs.iter().enumerate() {
                if defined(i) {
                    copy_sub(&list.list, &texture.texture, i as u32, &buffer, sub, true);
                }
            }
            barriers::record_textures(&list.list, &back);
        }
    }
    close_and_run(host, list);
    let mut data = std::ptr::null_mut();
    // SAFETY: the copies have run; the mapping spans `total` bytes.
    unsafe { buffer.Map(0, None, Some(&mut data))? };
    // SAFETY: as above.
    let all = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), total as usize) };
    let mut result = Ok(());
    for (i, sub) in subs.iter().enumerate() {
        let k = Key {
            sub: i as u32,
            ..key
        };
        if !defined(i) {
            result = result.and(sink.put(
                &k,
                &Meta::Texture(meta_of(sub, layouts[i], flag::UNDEFINED)).encode(),
                &[],
            ));
            tally.add(&k, 0);
            continue;
        }
        let from = &all[sub.offset as usize..];
        let Some(bytes) = super::pack_rows(
            from,
            sub.pitch as usize,
            sub.row_bytes as usize,
            sub.rows as usize,
            sub.depth as usize,
        ) else {
            tally.skip(k, "footprint past the read back");
            continue;
        };
        result = result.and(sink.put(
            &k,
            &Meta::Texture(meta_of(sub, layouts[i], 0)).encode(),
            &bytes,
        ));
        tally.add(&k, bytes.len());
    }
    // SAFETY: mapped above.
    unsafe { buffer.Unmap(0, None) };
    result
}

fn texture_key(t: &ReplayTexture) -> Key {
    match t.placed {
        Some(desc) => {
            let words: Vec<u64> = desc.iter().map(|&w| u64::from(w)).collect();
            Key {
                kind: kind::PLACED,
                address: t.address,
                sub: 0,
                variant: variant_of(&words),
            }
        }
        None => Key {
            kind: kind::TEXTURE,
            address: t.address,
            sub: 0,
            variant: variant_of(&t.words),
        },
    }
}

fn texture_flags(t: &ReplayTexture, copy: &HostTexture) -> u32 {
    let mut f = 0;
    if t.host_written {
        f |= flag::HOST_WRITTEN;
    }
    if t.evented {
        f |= flag::EVENTED;
    }
    if t.locked {
        f |= flag::LOCKED;
    }
    if copy.fed() {
        f |= flag::FED;
    }
    f
}

pub(super) fn snapshot(sink: &mut dyn Sink) -> anyhow::Result<Tally> {
    let host =
        crate::host::host().ok_or_else(|| anyhow::anyhow!("card snapshot: no host device"))?;
    // The caller drained; this makes sure of it (a no-op when idle).
    host.replay_drain();
    let mut tally = Tally::default();
    let mut textures = crate::resource::replay_textures(false);
    textures.sort_by_key(texture_key);
    for t in &textures {
        // No host copy made: the card holds nothing of it (and the player's
        // will not either until its first use, as in the run).
        let Some((copy, twin)) = &t.made else {
            continue;
        };
        let key = texture_key(t);
        if sink.wants(&key) {
            read_texture(
                host,
                sink,
                &mut tally,
                copy,
                key,
                t.placed.unwrap_or_default(),
                texture_flags(t, copy),
            )?;
        }
        if let Some(twin) = twin {
            if sink.wants(&Key {
                kind: kind::TWIN,
                ..key
            }) {
                read_texture(
                    host,
                    sink,
                    &mut tally,
                    &twin.colour,
                    Key {
                        kind: kind::TWIN,
                        ..key
                    },
                    [0; 14],
                    0,
                )?;
            }
            if let Some(plane) = &twin.plane
                && sink.wants(&Key {
                    kind: kind::TWIN_PLANE,
                    ..key
                })
            {
                read_texture(
                    host,
                    sink,
                    &mut tally,
                    plane,
                    Key {
                        kind: kind::TWIN_PLANE,
                        ..key
                    },
                    [0; 14],
                    0,
                )?;
            }
        }
    }
    drop(textures);
    snapshot_buffers(host, sink, &mut tally)?;
    tracing::info!(tally = %tally.line(), "replay: the card's state of title resources read");
    Ok(tally)
}

fn buffer_key(start: u64, len: u64, window: bool) -> Key {
    if window {
        Key {
            kind: kind::WINDOW,
            address: start,
            sub: 0,
            variant: len,
        }
    } else {
        Key {
            kind: kind::BUFFER,
            address: start,
            sub: 0,
            variant: 0,
        }
    }
}

fn snapshot_buffers(host: &Host, sink: &mut dyn Sink, tally: &mut Tally) -> anyhow::Result<()> {
    let mut copies = crate::shadow::replay_copies();
    copies.sort_by_key(|c| (c.replay_range(), c.replay_window()));
    let mut seen = std::collections::BTreeSet::new();
    for c in copies {
        let (start, len) = c.replay_range();
        let key = buffer_key(start, len, c.replay_window());
        if !seen.insert(key) {
            tally.skip(key, "a second copy of one title range");
            continue;
        }
        if !sink.wants(&key) {
            continue;
        }
        let bytes = c.replay_bytes();
        let meta = BufferMeta {
            start,
            len,
            placement: c.replay_placement(),
            flags: if c.replay_card_only() {
                flag::CARD_ONLY
            } else {
                0
            },
            stale: c.replay_stale(),
        };
        let data = read_buffer(host, &c.buffer, bytes)?;
        sink.put(&key, &Meta::Buffer(meta).encode(), &data)?;
        tally.add(&key, data.len());
    }
    Ok(())
}

/// The first `bytes` bytes of `buffer`, by a copy on the card (whatever
/// heap it is in).
fn read_buffer(host: &Host, buffer: &ID3D12Resource, bytes: u64) -> anyhow::Result<Vec<u8>> {
    if bytes == 0 {
        return Ok(Vec::new());
    }
    let back = host
        .read_back_buffer(Pool::Diagnostics, bytes)
        .ok_or_else(|| anyhow::anyhow!("card snapshot: no read-back buffer of {bytes} bytes"))?;
    let list = host.new_list()?;
    // SAFETY: an open list; buffers in the common state promote to copy
    // source and decay after the list (host copies of title memory rest
    // there between lists).
    unsafe { list.list.CopyBufferRegion(&back, 0, buffer, 0, bytes) };
    close_and_run(host, list);
    let mut data = std::ptr::null_mut();
    // SAFETY: the copy has run; the mapping spans `bytes`.
    unsafe {
        back.Map(0, None, Some(&mut data))?;
        let out = std::slice::from_raw_parts(data.cast::<u8>(), bytes as usize).to_vec();
        back.Unmap(0, None);
        Ok(out)
    }
}

/// The pieces of one texture in a source: its key without the subresource,
/// and each subresource's meta and bytes.
type Pieces = Vec<(u32, TextureMeta, Vec<u8>)>;

/// Sends to the card what the layer has queued for the next submission
/// (texture events' uploads, buffer objects' and taken buffers' bytes, card
/// copies' changed ranges: a submission's preludes) and waits for it. In a
/// trimmed play the lists the window submits were recorded before the
/// seed, from title memory that was not the run's yet; their queued sends
/// would otherwise land after the seed and over it.
fn flush(host: &Host) -> anyhow::Result<()> {
    let list = host.new_list()?;
    close_and_run(host, list);
    host.replay_drain();
    Ok(())
}

pub(super) fn seed(source: &dyn Source) -> anyhow::Result<Tally> {
    let host = crate::host::host().ok_or_else(|| anyhow::anyhow!("card seed: no host device"))?;
    let mut tally = Tally::default();
    flush(host)?;
    let keys = super::seed_order(source.keys());
    // Textures by (kind, address, variant), subresources in order.
    let mut textures: BTreeMap<(u64, u64, u16), Pieces> = BTreeMap::new();
    let mut buffers = Vec::new();
    for key in keys {
        match key.kind {
            kind::TEXTURE | kind::PLACED | kind::TWIN | kind::TWIN_PLANE => {
                let (meta, bytes) = source.get(&key)?;
                let Meta::Texture(m) = Meta::decode(&meta)? else {
                    anyhow::bail!("card seed: {key:?} has no texture meta")
                };
                textures
                    .entry((key.address, key.variant, key.kind))
                    .or_default()
                    .push((key.sub, m, bytes));
            }
            kind::BUFFER | kind::WINDOW => buffers.push(key),
            _ => tally.skip(key, "kind not seeded yet"),
        }
    }
    // The player's textures, made where the run had a host copy.
    let mut ours: BTreeMap<(u16, u64, u64), ReplayTexture> = BTreeMap::new();
    let wanted: std::collections::BTreeSet<(u64, u64)> = textures
        .keys()
        .filter(|k| matches!(k.2, kind::TEXTURE | kind::PLACED))
        .map(|k| (k.0, k.1))
        .collect();
    // Placed textures the run made: made again from the description.
    for ((address, _, k), pieces) in &textures {
        if *k == kind::PLACED
            && let Some((_, m, _)) = pieces.first()
        {
            let _ = crate::resource::texture_at(*address, &m.title);
        }
    }
    for t in crate::resource::replay_textures(false) {
        let key = texture_key(&t);
        if wanted.contains(&(key.address, key.variant)) {
            ours.insert((key.kind, key.address, key.variant), t);
        }
    }
    for ((address, variant, k), pieces) in textures {
        let base = Key {
            kind: k,
            address,
            sub: 0,
            variant,
        };
        let owner = if matches!(k, kind::TWIN | kind::TWIN_PLANE) {
            ours.get(&(kind::TEXTURE, address, variant))
                .or_else(|| ours.get(&(kind::PLACED, address, variant)))
        } else {
            ours.get(&(k, address, variant))
        };
        let Some(owner) = owner else {
            tally.skip(base, "no such texture in the player");
            continue;
        };
        let Some((copy, twin)) = crate::resource::host_side(owner.held.get()) else {
            tally.skip(base, "the player made no host copy");
            continue;
        };
        let target: Arc<HostTexture> = match k {
            kind::TWIN => match &twin {
                Some(t) => t.colour.clone(),
                None => {
                    tally.skip(base, "the player's texture has no twin");
                    continue;
                }
            },
            kind::TWIN_PLANE => match twin.as_ref().and_then(|t| t.plane.clone()) {
                Some(p) => p,
                None => {
                    tally.skip(base, "the player's twin has no plane");
                    continue;
                }
            },
            _ => copy.clone(),
        };
        write_texture(host, &mut tally, &target, base, &pieces)?;
        if matches!(k, kind::TEXTURE | kind::PLACED)
            && let Some((_, m, _)) = pieces.first()
        {
            crate::resource::replay_restore(
                owner.held.get(),
                m.flags & flag::HOST_WRITTEN != 0,
                m.flags & flag::LOCKED != 0,
            );
            if m.flags & flag::FED != 0 {
                copy.feed();
            }
        }
    }
    drop(ours);
    seed_buffers(host, source, &buffers, &mut tally)?;
    // Placed views' textures (census row 4): read again from the restored
    // memory, sent ahead of the window's first submission.
    let refilled = crate::texevents::replay_refill();
    tally.pieces[usize::from(kind::VIEW_ENTRY)] += refilled as u64;
    tracing::info!(tally = %tally.line(), "replay: the card's state of title resources seeded");
    Ok(tally)
}

/// Writes `pieces` into `texture` and leaves each subresource in the
/// layout (or for a layer-owned texture the resting state) the run had,
/// with the bookkeeping saying so.
fn write_texture(
    host: &Host,
    tally: &mut Tally,
    texture: &HostTexture,
    base: Key,
    pieces: &Pieces,
) -> anyhow::Result<()> {
    let count = subresources(texture);
    let (desc, words) = host_words(&texture.texture);
    if let Some((_, m, _)) = pieces.first()
        && m.host != words
    {
        tally.skip(base, "the player's host texture has another description");
        return Ok(());
    }
    if desc.SampleDesc.Count > 1 {
        tally.skip(base, "multisampled: not seeded");
        return Ok(());
    }
    let (subs, total) = footprints(host, &texture.texture, count);
    let (upload, data) = host
        .upload_buffer(Pool::Diagnostics, total.max(1))
        .ok_or_else(|| anyhow::anyhow!("card seed: no upload buffer of {total} bytes"))?;
    // SAFETY: the upload buffer is mapped whole, `total` bytes.
    let all = unsafe { std::slice::from_raw_parts_mut(data, total as usize) };
    let mut written = vec![false; count as usize];
    let mut layouts = vec![None; count as usize];
    for (i, m, bytes) in pieces {
        let i = *i as usize;
        let Some(sub) = subs.get(i) else {
            tally.skip(
                Key {
                    sub: i as u32,
                    ..base
                },
                "subresource past the player's texture",
            );
            continue;
        };
        layouts[i] = Some(m.layout);
        if m.flags & (flag::UNDEFINED | flag::MSAA_UNREAD) != 0 {
            continue;
        }
        if (m.row_bytes, m.rows, m.depth) != (sub.row_bytes, sub.rows, sub.depth) {
            tally.skip(
                Key {
                    sub: i as u32,
                    ..base
                },
                "another footprint in the player",
            );
            continue;
        }
        let Some(pitched) = super::unpack_rows(
            bytes,
            sub.pitch as usize,
            sub.row_bytes as usize,
            sub.rows as usize,
            sub.depth as usize,
        ) else {
            tally.skip(
                Key {
                    sub: i as u32,
                    ..base
                },
                "bytes not the footprint's",
            );
            continue;
        };
        let at = sub.offset as usize;
        all[at..at + pitched.len().min(total as usize - at)]
            .copy_from_slice(&pitched[..pitched.len().min(total as usize - at)]);
        written[i] = true;
        tally.add(
            &Key {
                sub: i as u32,
                ..base
            },
            bytes.len(),
        );
    }
    let list = host.new_list()?;
    match texture.rest() {
        Some(rest) => {
            let rest = D3D12_RESOURCE_STATES(rest as i32);
            let to = D3D12_RESOURCE_STATE_COPY_DEST;
            // SAFETY: an open list; a texture of the layer's in its resting state.
            unsafe {
                list.list
                    .ResourceBarrier(&[crate::host::transition(&texture.texture, rest, to)]);
                for (i, sub) in subs.iter().enumerate() {
                    if written[i] {
                        copy_sub(&list.list, &texture.texture, i as u32, &upload, sub, false);
                    }
                }
                list.list
                    .ResourceBarrier(&[crate::host::transition(&texture.texture, to, rest)]);
            }
        }
        None => {
            // Every subresource from where the player's bookkeeping has it
            // to the copy's destination (all of them, so that each is known
            // to be there after), then each to the run's layout.
            let there: Vec<barriers::Texture> = layouts_each(texture, count)
                .into_iter()
                .enumerate()
                .filter(|&(_, l)| l != barriers::LAYOUT_COPY_DEST)
                .map(|(i, l)| {
                    let [to, _] = barriers::around(
                        &texture.texture,
                        [i as u32, 0, 0, 0, 0, 0],
                        l,
                        barriers::ACCESS_COPY_DEST,
                    );
                    to
                })
                .collect();
            barriers::record_textures(&list.list, &there);
            for (i, sub) in subs.iter().enumerate() {
                if written[i] {
                    copy_sub(&list.list, &texture.texture, i as u32, &upload, sub, false);
                }
            }
            let mut after = Vec::new();
            for (i, layout) in layouts.iter().enumerate() {
                match *layout {
                    // UNDEFINED is no layout to go to: the subresource stays
                    // where the copy left it and the bookkeeping says
                    // UNDEFINED, from which every barrier may leave.
                    Some(l)
                        if l != barriers::LAYOUT_UNDEFINED && l != barriers::LAYOUT_COPY_DEST =>
                    {
                        let [_, back] = barriers::around(
                            &texture.texture,
                            [i as u32, 0, 0, 0, 0, 0],
                            l,
                            barriers::ACCESS_COPY_DEST,
                        );
                        after.push(back);
                    }
                    _ => {}
                }
            }
            barriers::record_textures(&list.list, &after);
        }
    }
    close_and_run(host, list);
    if texture.rest().is_none() {
        // Each subresource the pieces name in the run's layout; any other
        // is in the copy's destination.
        texture.stated(barriers::WHOLE, barriers::LAYOUT_COPY_DEST);
        for (i, layout) in layouts.iter().enumerate() {
            if let Some(l) = *layout {
                texture.stated([i as u32, 0, 0, 0, 0, 0], l);
            }
        }
    }
    Ok(())
}

/// Puts back the buffer copies: their bytes and their per-page stamps
/// ([`super::restored_stamps`]). A copy only the card held in the run
/// (owned, taken, readback, fed) that the player has not made is made now
/// (its first sends go to the card before the seed's bytes, [`flush`]); a
/// mirrored copy the player has not made is made at its first use from
/// restored title memory, as a refresh of the run's would have been.
fn seed_buffers(
    host: &Host,
    source: &dyn Source,
    keys: &[Key],
    tally: &mut Tally,
) -> anyhow::Result<()> {
    if keys.is_empty() {
        return Ok(());
    }
    let mut have = player_copies();
    let mut metas = Vec::with_capacity(keys.len());
    let mut made = 0;
    // Bookkeeping first (the bytes are read again below, one copy at a
    // time: all of them may be gigabytes).
    for key in keys {
        let (meta, _) = source.get(key)?;
        let Meta::Buffer(m) = Meta::decode(&meta)? else {
            anyhow::bail!("card seed: {key:?} has no buffer meta")
        };
        if !have.contains_key(key) && key.kind == kind::BUFFER && m.flags & flag::CARD_ONLY != 0 {
            match crate::shadow::find(m.start, m.len) {
                Some(c) if c.replay_range() == (m.start, m.len) => made += 1,
                _ => tally.skip(*key, "a card-only copy the player could not make"),
            }
        }
        metas.push((*key, m));
    }
    if made > 0 {
        have = player_copies();
        flush(host)?;
    }
    let now = crate::watch::replay_stamp();
    for (key, m) in metas {
        let Some(copy) = have.get(&key) else {
            continue;
        };
        let (_, bytes) = source.get(&key)?;
        if copy.replay_range() != (m.start, m.len) || copy.replay_bytes() != bytes.len() as u64 {
            tally.skip(key, "the player's copy is of another range");
            continue;
        }
        if !copy.replay_seed_cpu(&bytes) {
            write_buffer(host, &copy.buffer, &bytes)?;
            copy.replay_seeded_on_card();
        }
        if !copy.replay_set_stamps(&super::restored_stamps(&m.stale, now)) {
            tally.skip(key, "page count differs");
            continue;
        }
        tally.add(&key, bytes.len());
    }
    // Card copies' CPU sides go to their card sides now, so that the card
    // holds the seed when the window begins (and a check reads it there).
    flush(host)
}

/// The player's buffer copies by key.
fn player_copies() -> BTreeMap<Key, Arc<crate::shadow::Shadow>> {
    crate::shadow::replay_copies()
        .into_iter()
        .map(|c| {
            let (start, len) = c.replay_range();
            (buffer_key(start, len, c.replay_window()), c)
        })
        .collect()
}

/// Writes `bytes` at the start of `buffer` (in the card's memory) by a copy
/// on the card. Buffers rest in the common state between lists, which a
/// copy's destination promotes from (as [`read_buffer`]'s source does).
fn write_buffer(host: &Host, buffer: &ID3D12Resource, bytes: &[u8]) -> anyhow::Result<()> {
    if bytes.is_empty() {
        return Ok(());
    }
    let len = bytes.len() as u64;
    let (upload, data) = host
        .upload_buffer(Pool::Diagnostics, len)
        .ok_or_else(|| anyhow::anyhow!("card seed: no upload buffer of {len} bytes"))?;
    // SAFETY: the upload buffer is mapped whole, `len` bytes.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), data, bytes.len()) };
    let list = host.new_list()?;
    // SAFETY: an open list; both buffers live until it has run.
    unsafe { list.list.CopyBufferRegion(buffer, 0, &upload, 0, len) };
    close_and_run(host, list);
    Ok(())
}

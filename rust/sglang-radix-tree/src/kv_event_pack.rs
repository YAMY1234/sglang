//! KV-event batches packed straight to msgpack, byte-identical to msgspec's encoding
//! of the Python `KVEventBatch` the adapter builds (kv_events.py: tagged maps, omit_defaults,
//! array_like batch), so the publisher can send them without building Python objects.

use crate::unified_tree_core::{KvCacheEvent, StorageMedium};

/// One token position as msgspec writes the Python value the binding would build.
pub(crate) trait PackAtom {
    fn pack(&self, out: &mut Vec<u8>);
}

impl PackAtom for i64 {
    fn pack(&self, out: &mut Vec<u8>) {
        write_int(out, *self);
    }
}

impl PackAtom for (i64, i64) {
    fn pack(&self, out: &mut Vec<u8>) {
        write_array_len(out, 2);
        write_int(out, self.0);
        write_int(out, self.1);
    }
}

/// The payload of `KVEventBatch(ts, events, attn_dp_rank)`, or None when an event carries
/// an extra_key: its hashes and lora_name need the Python LoRA namespace.
pub(crate) fn pack_kv_event_batch<A: PackAtom>(
    ts: f64,
    attn_dp_rank: Option<i64>,
    events: &[KvCacheEvent<A>],
) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(packed_size_hint(events));
    write_array_len(&mut out, 3);
    write_f64(&mut out, ts);
    write_array_len(&mut out, events.len());
    for event in events {
        match event {
            KvCacheEvent::BlockStored {
                block_hashes,
                parent_block_hash,
                token_ids,
                block_size,
                medium,
                cache_salt,
                session_id,
                extra_key,
            } => {
                if extra_key.is_some() {
                    return None;
                }
                let n = 7 + usize::from(cache_salt.is_some()) + usize::from(session_id.is_some());
                write_map_len(&mut out, n);
                write_str(&mut out, "type");
                write_str(&mut out, "BlockStored");
                write_str(&mut out, "block_hashes");
                write_int_array(&mut out, block_hashes);
                write_str(&mut out, "parent_block_hash");
                write_opt_int(&mut out, *parent_block_hash);
                write_str(&mut out, "token_ids");
                write_array_len(&mut out, token_ids.len());
                for atom in token_ids {
                    atom.pack(&mut out);
                }
                write_str(&mut out, "block_size");
                write_uint(&mut out, *block_size as u64);
                write_str(&mut out, "lora_id");
                write_nil(&mut out);
                write_medium(&mut out, *medium);
                if let Some(salt) = cache_salt {
                    write_str(&mut out, "cache_salt");
                    write_str(&mut out, salt);
                }
                if let Some(session_id) = session_id {
                    write_str(&mut out, "session_id");
                    write_str(&mut out, session_id);
                }
            }
            KvCacheEvent::BlockRemoved {
                block_hashes,
                medium,
                extra_key,
            } => {
                if extra_key.is_some() {
                    return None;
                }
                write_map_len(&mut out, 3);
                write_str(&mut out, "type");
                write_str(&mut out, "BlockRemoved");
                write_str(&mut out, "block_hashes");
                write_int_array(&mut out, block_hashes);
                write_medium(&mut out, *medium);
            }
            KvCacheEvent::AllBlocksCleared => {
                write_map_len(&mut out, 1);
                write_str(&mut out, "type");
                write_str(&mut out, "AllBlocksCleared");
            }
        }
    }
    write_opt_int(&mut out, attn_dp_rank);
    Some(out)
}

/// Whether any event needs the Python path (see `pack_kv_event_batch`).
pub(crate) fn has_extra_key<A>(events: &[KvCacheEvent<A>]) -> bool {
    events.iter().any(|event| match event {
        KvCacheEvent::BlockStored { extra_key, .. }
        | KvCacheEvent::BlockRemoved { extra_key, .. } => extra_key.is_some(),
        KvCacheEvent::AllBlocksCleared => false,
    })
}

fn packed_size_hint<A>(events: &[KvCacheEvent<A>]) -> usize {
    let mut size = 32;
    for event in events {
        size += match event {
            KvCacheEvent::BlockStored {
                block_hashes,
                token_ids,
                ..
            } => 160 + 9 * block_hashes.len() + 9 * token_ids.len(),
            KvCacheEvent::BlockRemoved { block_hashes, .. } => 64 + 9 * block_hashes.len(),
            KvCacheEvent::AllBlocksCleared => 24,
        };
    }
    size
}

fn write_medium(out: &mut Vec<u8>, medium: StorageMedium) {
    write_str(out, "medium");
    write_str(out, medium.as_str());
}

fn write_int_array(out: &mut Vec<u8>, values: &[i64]) {
    write_array_len(out, values.len());
    for value in values {
        write_int(out, *value);
    }
}

fn write_nil(out: &mut Vec<u8>) {
    out.push(0xc0);
}

fn write_opt_int(out: &mut Vec<u8>, value: Option<i64>) {
    match value {
        Some(value) => write_int(out, value),
        None => write_nil(out),
    }
}

fn write_f64(out: &mut Vec<u8>, value: f64) {
    out.push(0xcb);
    out.extend_from_slice(&value.to_bits().to_be_bytes());
}

// msgspec writes a non-negative int in the smallest unsigned form and a negative one
// in the smallest signed form.
pub(crate) fn write_int(out: &mut Vec<u8>, value: i64) {
    if value >= 0 {
        write_uint(out, value as u64);
    } else if value >= -32 {
        out.push(value as u8);
    } else if value >= i64::from(i8::MIN) {
        out.push(0xd0);
        out.push(value as i8 as u8);
    } else if value >= i64::from(i16::MIN) {
        out.push(0xd1);
        out.extend_from_slice(&(value as i16).to_be_bytes());
    } else if value >= i64::from(i32::MIN) {
        out.push(0xd2);
        out.extend_from_slice(&(value as i32).to_be_bytes());
    } else {
        out.push(0xd3);
        out.extend_from_slice(&value.to_be_bytes());
    }
}

pub(crate) fn write_uint(out: &mut Vec<u8>, value: u64) {
    if value < 0x80 {
        out.push(value as u8);
    } else if value <= u64::from(u8::MAX) {
        out.push(0xcc);
        out.push(value as u8);
    } else if value <= u64::from(u16::MAX) {
        out.push(0xcd);
        out.extend_from_slice(&(value as u16).to_be_bytes());
    } else if value <= u64::from(u32::MAX) {
        out.push(0xce);
        out.extend_from_slice(&(value as u32).to_be_bytes());
    } else {
        out.push(0xcf);
        out.extend_from_slice(&value.to_be_bytes());
    }
}

fn write_str(out: &mut Vec<u8>, value: &str) {
    let len = value.len();
    if len < 32 {
        out.push(0xa0 | len as u8);
    } else if len <= usize::from(u8::MAX) {
        out.push(0xd9);
        out.push(len as u8);
    } else if len <= usize::from(u16::MAX) {
        out.push(0xda);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        out.push(0xdb);
        out.extend_from_slice(&(len as u32).to_be_bytes());
    }
    out.extend_from_slice(value.as_bytes());
}

fn write_array_len(out: &mut Vec<u8>, len: usize) {
    if len < 16 {
        out.push(0x90 | len as u8);
    } else if len <= usize::from(u16::MAX) {
        out.push(0xdc);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        out.push(0xdd);
        out.extend_from_slice(&(len as u32).to_be_bytes());
    }
}

fn write_map_len(out: &mut Vec<u8>, len: usize) {
    if len < 16 {
        out.push(0x80 | len as u8);
    } else if len <= usize::from(u16::MAX) {
        out.push(0xde);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        out.push(0xdf);
        out.extend_from_slice(&(len as u32).to_be_bytes());
    }
}

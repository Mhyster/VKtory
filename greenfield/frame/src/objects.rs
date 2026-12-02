//! The object table: every object the capture creates (CREATE events, in
//! stream order) with its lifetime in event sequence numbers (GONE ends it).
//! Object ids are the recorded addresses and can be reused after GONE, so an
//! id has a list of lifetimes and a lookup names the sequence number.

use crate::d3d::ResourceDesc;
use crate::decode::{Create, CreateRec};
use crate::gfx::GraphicsState;
use std::collections::HashMap;
use vicrec::event::Entry;

/// Index into [`ObjectTable::shaders`].
pub type ShaderIdx = u32;

#[derive(Clone, Debug)]
pub struct ShaderInfo {
    pub stage: String,
    pub hash: [u8; 16],
    pub len: u32,
}

#[derive(Clone, Debug)]
pub struct PipelineInfo {
    /// (stage name, shader index).
    pub shaders: Vec<(String, ShaderIdx)>,
    pub graphics: Option<Box<GraphicsState>>,
    /// The graphics-state blob did not parse (never in rec5-v2).
    pub graphics_bad: bool,
}

#[derive(Clone, Debug)]
pub struct ResourceInfo {
    pub desc: Option<ResourceDesc>,
    /// Title address (CreateAtAddress) or the first arena address handed out.
    pub address: Option<u64>,
    /// Bytes: a buffer's width, or an estimate for textures.
    pub size: u64,
    pub size_is_estimate: bool,
    /// Heap and offset for placed resources.
    pub heap: Option<(u64, u64)>,
}

#[derive(Clone, Debug)]
pub enum Kind {
    Device,
    Queue { desc_type: u32, extended: bool },
    Allocator { kind: u32 },
    List { kind: u32, extended: bool },
    Fence { initial: u64 },
    QueryHeap { desc: Vec<u32> },
    /// A command signature: stride, argument types, root signature object.
    Signature { stride: u32, args: Vec<u32>, root: u64 },
    Root { nodes: u32, blob_len: usize },
    DescriptorHeap { kind: u32, count: u32, flags: u32, start: Option<u64> },
    Heap { size: u64 },
    Resource(ResourceInfo),
    PagePool { address: u64, pages: u32 },
    Pipeline(PipelineInfo),
}

impl Kind {
    pub fn name(&self) -> &'static str {
        match self {
            Kind::Device => "device",
            Kind::Queue { .. } => "queue",
            Kind::Allocator { .. } => "allocator",
            Kind::List { .. } => "list",
            Kind::Fence { .. } => "fence",
            Kind::QueryHeap { .. } => "queryheap",
            Kind::Signature { .. } => "signature",
            Kind::Root { .. } => "root",
            Kind::DescriptorHeap { .. } => "descheap",
            Kind::Heap { .. } => "heap",
            Kind::Resource(_) => "resource",
            Kind::PagePool { .. } => "pagepool",
            Kind::Pipeline(_) => "pipeline",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Object {
    pub id: u64,
    pub kind: Kind,
    pub entry: Option<Entry>,
    pub created: u64,
    pub gone: Option<u64>,
    /// Created after the window's START event.
    pub in_window: bool,
    /// Addresses the creation handed out (title allocator / arena).
    pub addresses: Vec<u64>,
}

#[derive(Default)]
pub struct ObjectTable {
    pub by_id: HashMap<u64, Vec<Object>>,
    pub shaders: Vec<ShaderInfo>,
    shader_index: HashMap<([u8; 16], String), ShaderIdx>,
    /// GONE events for ids never created in the capture (made before it).
    pub gone_unknown: u64,
    pub window_start: Option<u64>,
    /// CREATE events inside the window that made no object (made = 0).
    pub made_nothing: u64,
}

/// DXGI format to bytes per pixel, derived from [`crate::tiling::format`] (compressed formats:
/// block bytes / 16; depth-stencil formats: depth plane + 1-byte stencil plane; 96-bit RGB32: 12).
fn bytes_per_pixel(f: u32) -> f64 {
    if matches!(f, 5..=8) {
        return 12.0;
    }
    match crate::tiling::format(f) {
        Some(info) => f64::from(info.bytes + u32::from(info.stencil)) / f64::from(info.block * info.block),
        None => 4.0,
    }
}

/// A texture's bytes without the console's tiling padding (an estimate).
pub fn texture_estimate(d: &ResourceDesc) -> u64 {
    let (mut w, mut h) = (d.width.max(1), u64::from(d.height.max(1)));
    let mut depth = if d.dimension == 4 { u64::from(d.depth_or_array.max(1)) } else { 1 };
    let layers = if d.dimension == 4 { 1 } else { u64::from(d.depth_or_array.max(1)) };
    let bpp = bytes_per_pixel(d.format);
    let mut total = 0.0;
    for _ in 0..d.mip_levels() {
        total += w as f64 * h as f64 * bpp * depth as f64;
        w = (w / 2).max(1);
        h = (h / 2).max(1);
        depth = (depth / 2).max(1);
    }
    (total as u64) * layers * u64::from(d.samples.max(1))
}

fn resource(entry: Entry, desc: Option<ResourceDesc>, address: Option<u64>, heap: Option<(u64, u64)>) -> Kind {
    let (size, est) = match &desc {
        Some(d) if d.is_buffer() => (d.width, false),
        Some(d) => (texture_estimate(d), true),
        None => (0, true),
    };
    let _ = entry;
    Kind::Resource(ResourceInfo { desc, address, size, size_is_estimate: est, heap })
}

impl ObjectTable {
    pub fn add_device(&mut self, id: u64, seq: u64) {
        if id != 0 && !self.by_id.contains_key(&id) {
            self.by_id.entry(id).or_default().push(Object {
                id,
                kind: Kind::Device,
                entry: None,
                created: seq,
                gone: None,
                in_window: false,
                addresses: vec![],
            });
        }
    }

    fn shader(&mut self, stage: &str, code: &[u8]) -> ShaderIdx {
        let h: [u8; 16] = blake3::hash(code).as_bytes()[..16].try_into().unwrap();
        if let Some(&i) = self.shader_index.get(&(h, stage.to_owned())) {
            return i;
        }
        let i = self.shaders.len() as ShaderIdx;
        self.shaders.push(ShaderInfo { stage: stage.to_owned(), hash: h, len: code.len() as u32 });
        self.shader_index.insert((h, stage.to_owned()), i);
        i
    }

    /// A shader known by its container's hash (`len` bytes) before the title creates it (the shader
    /// store's warm-up, vkback shaderstore.rs): the same index the title's container gets later.
    pub fn shader_known(&mut self, stage: &str, hash: [u8; 16], len: u32) -> ShaderIdx {
        if let Some(&i) = self.shader_index.get(&(hash, stage.to_owned())) {
            return i;
        }
        let i = self.shaders.len() as ShaderIdx;
        self.shaders.push(ShaderInfo { stage: stage.to_owned(), hash, len });
        self.shader_index.insert((hash, stage.to_owned()), i);
        i
    }

    /// Adds the object a CREATE event made.
    pub fn create(&mut self, seq: u64, c: &CreateRec<'_>) {
        self.add_device(c.this, 0);
        if c.made == 0 {
            if self.window_start.is_some() {
                self.made_nothing += 1;
            }
            return;
        }
        let in_window = self.window_start.is_some();
        let addr0 = c.addresses.first().copied();
        let kind = match &c.create {
            Create::Queue { desc, extended } => Kind::Queue { desc_type: desc.map_or(0, |d| crate::rd::u32_at(d, 0)), extended: *extended },
            Create::Allocator { kind } => Kind::Allocator { kind: *kind },
            Create::List { kind, .. } => Kind::List { kind: *kind, extended: false },
            Create::ListX { .. } => Kind::List { kind: 0, extended: true },
            Create::Fence { initial, .. } => Kind::Fence { initial: *initial },
            Create::QueryHeap { desc } => Kind::QueryHeap { desc: desc.map(|d| d.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()).unwrap_or_default() },
            Create::Signature { desc, args, root } => {
                let d = desc.unwrap_or(&[]);
                let stride = crate::rd::u32_at(d, 0);
                let n = crate::rd::u32_at(d, 4) as usize;
                let a = args.unwrap_or(&[]);
                let each = a.len().checked_div(n).unwrap_or(16);
                let types = (0..n).map(|i| crate::rd::u32_at(a, i * each.max(4))).collect();
                Kind::Signature { stride, args: types, root: *root }
            }
            Create::Root { nodes, blob } => Kind::Root { nodes: *nodes, blob_len: blob.map_or(0, |b| b.len()) },
            Create::DescriptorHeap { desc } => {
                let d = desc.unwrap_or(&[]);
                let (kind, count) = (crate::rd::u32_at(d, 0), crate::rd::u32_at(d, 4));
                Kind::DescriptorHeap { kind, count, flags: crate::rd::u32_at(d, 8), start: placed_heap_start(d) }
            }
            Create::Heap { desc } => Kind::Heap { size: crate::rd::u64_at(desc.unwrap_or(&[]), 0) },
            Create::Committed { desc, .. } | Create::Committed3 { desc, .. } => resource(c.entry, *desc, addr0, None),
            Create::Placed { heap, offset, desc, .. } => resource(c.entry, *desc, None, Some((*heap, *offset))),
            Create::AtAddress { address, desc, .. } => resource(c.entry, *desc, Some(*address), None),
            Create::RegisterPagePool { address, pages } => Kind::PagePool { address: *address, pages: *pages },
            Create::Pipeline { shaders, graphics } => {
                let mut list = Vec::with_capacity(shaders.len());
                for (stage, code) in shaders {
                    let i = self.shader(stage, code);
                    list.push(((*stage).to_owned(), i));
                }
                let parsed = graphics.and_then(GraphicsState::parse);
                Kind::Pipeline(PipelineInfo {
                    shaders: list,
                    graphics_bad: graphics.is_some() && parsed.is_none(),
                    graphics: parsed.map(Box::new),
                })
            }
        };
        self.by_id.entry(c.made).or_default().push(Object {
            id: c.made,
            kind,
            entry: Some(c.entry),
            created: seq,
            gone: None,
            in_window,
            addresses: c.addresses.clone(),
        });
    }

    /// The object's last reference went.
    pub fn gone(&mut self, seq: u64, id: u64) {
        match self.by_id.get_mut(&id).and_then(|v| v.last_mut()).filter(|o| o.gone.is_none()) {
            Some(o) => o.gone = Some(seq),
            None => self.gone_unknown += 1,
        }
    }

    /// The object with this id alive at `seq`.
    pub fn get(&self, id: u64, seq: u64) -> Option<&Object> {
        self.by_id.get(&id)?.iter().rev().find(|o| o.created <= seq && o.gone.is_none_or(|g| g > seq))
    }

    /// The most recent object of this id, alive or not (for diagnostics).
    pub fn latest(&self, id: u64) -> Option<&Object> {
        self.by_id.get(&id)?.last()
    }

    pub fn iter(&self) -> impl Iterator<Item = &Object> {
        self.by_id.values().flatten()
    }

    /// Objects alive at the window's start.
    pub fn alive_at_start(&self) -> impl Iterator<Item = &Object> {
        let start = self.window_start.unwrap_or(0);
        self.iter().filter(move |o| !o.in_window && o.gone.is_none_or(|g| g > start))
    }

    /// Mutable access to the latest descriptor heap object (heap placement).
    pub fn latest_mut(&mut self, id: u64) -> Option<&mut Object> {
        self.by_id.get_mut(&id)?.last_mut()
    }
}

/// The start of a descriptor heap placed in title memory, from its recorded description (16
/// bytes, then the placement slot: address u64, size u64). As victory-gpu's `create_heap`
/// decides it: a placement only when the address is not 0 and the size is the heap's
/// (stride times count); otherwise the slot is whatever followed a plain description, and
/// the heap is victory-gpu's own memory (its address is among the creation's addresses).
pub fn placed_heap_start(d: &[u8]) -> Option<u64> {
    if d.len() < 32 {
        return None;
    }
    let (kind, count) = (crate::rd::u32_at(d, 0), crate::rd::u32_at(d, 4));
    let step = [32u64, 16, 128, 128].get(kind as usize)?;
    let (address, size) = (crate::rd::u64_at(d, 16), crate::rd::u64_at(d, 24));
    (address != 0 && size == step * u64::from(count.max(1))).then_some(address)
}

#[cfg(test)]
mod heap_tests {
    use super::{bytes_per_pixel, placed_heap_start, texture_estimate};
    use crate::d3d::ResourceDesc;

    fn desc(kind: u32, count: u32, address: u64, size: u64) -> Vec<u8> {
        let mut d = Vec::new();
        for w in [kind, count, 1, 1] {
            d.extend_from_slice(&w.to_le_bytes());
        }
        d.extend_from_slice(&address.to_le_bytes());
        d.extend_from_slice(&size.to_le_bytes());
        d
    }

    #[test]
    fn placed_only_when_the_size_matches() {
        assert_eq!(placed_heap_start(&desc(0, 64, 0x1000, 64 * 32)), Some(0x1000));
        assert_eq!(placed_heap_start(&desc(1, 64, 0x1000, 64 * 16)), Some(0x1000));
        // The plain description: what follows it is no placement.
        assert_eq!(placed_heap_start(&desc(0, 64, 0x1000, 7)), None);
        assert_eq!(placed_heap_start(&desc(0, 64, 0, 64 * 32)), None);
        assert_eq!(placed_heap_start(&desc(0, 64, 0x1000, 64 * 32)[..16]), None);
        assert_eq!(placed_heap_start(&desc(9, 64, 0x1000, 64 * 32)), None);
    }

    #[test]
    fn texture_estimate_uses_format_table_and_halves_3d_depth() {
        // Formats previously mis-sized in the hand-written table:
        assert_eq!(bytes_per_pixel(1), 16.0); // R32G32B32A32_TYPELESS
        assert_eq!(bytes_per_pixel(6), 12.0); // R32G32B32_FLOAT
        assert_eq!(bytes_per_pixel(26), 4.0); // R11G11B10_FLOAT (was 8.0)
        assert_eq!(bytes_per_pixel(28), 4.0); // R8G8B8A8_UNORM (was 8.0)
        assert_eq!(bytes_per_pixel(97), 1.0); // BC7_TYPELESS (was 4.0)
        assert_eq!(bytes_per_pixel(115), 2.0); // B4G4R4A4_UNORM
        assert_eq!(bytes_per_pixel(190), 1.0); // console 1-byte format
        // 3D texture halves width, height and depth across mips: 4x4x4 + 2x2x2 + 1x1x1 = 73 texels * 4 B.
        let d3 = ResourceDesc {
            dimension: 4,
            alignment: 0,
            width: 4,
            height: 4,
            depth_or_array: 4,
            mips: 3,
            format: 28,
            samples: 1,
            quality: 0,
            layout: 0,
            flags: 0,
        };
        assert_eq!(texture_estimate(&d3), 73 * 4);
    }
}

//! The D3D12-shaped structures the capture's pointer arguments hold
//! (console variants use the same layouts), decoded from bytes.

use crate::rd::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Viewport {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub min_depth: f32,
    pub max_depth: f32,
}

impl Viewport {
    pub const SIZE: usize = 24;
    pub fn parse(b: &[u8]) -> Vec<Viewport> {
        b.chunks_exact(Self::SIZE)
            .map(|c| Viewport {
                x: f32_at(c, 0),
                y: f32_at(c, 4),
                w: f32_at(c, 8),
                h: f32_at(c, 12),
                min_depth: f32_at(c, 16),
                max_depth: f32_at(c, 20),
            })
            .collect()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

impl Rect {
    pub const SIZE: usize = 16;
    pub fn parse(b: &[u8]) -> Vec<Rect> {
        b.chunks_exact(Self::SIZE)
            .map(|c| Rect { left: i32_at(c, 0), top: i32_at(c, 4), right: i32_at(c, 8), bottom: i32_at(c, 12) })
            .collect()
    }
}

/// `D3D12_BOX`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Box3 {
    pub left: u32,
    pub top: u32,
    pub front: u32,
    pub right: u32,
    pub bottom: u32,
    pub back: u32,
}

impl Box3 {
    pub fn parse(b: &[u8]) -> Option<Box3> {
        (b.len() >= 24).then(|| Box3 {
            left: u32_at(b, 0),
            top: u32_at(b, 4),
            front: u32_at(b, 8),
            right: u32_at(b, 12),
            bottom: u32_at(b, 16),
            back: u32_at(b, 20),
        })
    }
}

/// `D3D12_INDEX_BUFFER_VIEW`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexView {
    pub address: u64,
    pub size: u32,
    pub format: u32,
}

impl IndexView {
    pub fn parse(b: &[u8]) -> Option<IndexView> {
        (b.len() >= 16).then(|| IndexView { address: u64_at(b, 0), size: u32_at(b, 8), format: u32_at(b, 12) })
    }
}

/// `D3D12_VERTEX_BUFFER_VIEW`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VertexView {
    pub address: u64,
    pub size: u32,
    pub stride: u32,
}

impl VertexView {
    pub const SIZE: usize = 16;
    pub fn parse(b: &[u8]) -> Vec<VertexView> {
        b.chunks_exact(Self::SIZE)
            .map(|c| VertexView { address: u64_at(c, 0), size: u32_at(c, 8), stride: u32_at(c, 12) })
            .collect()
    }
}

/// `D3D12_RESOURCE_BARRIER` (32 bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResBarrier {
    Transition { resource: u64, subresource: u32, before: u32, after: u32, flags: u32 },
    Aliasing { before: u64, after: u64 },
    Uav { resource: u64 },
    Other(u32),
}

impl ResBarrier {
    pub const SIZE: usize = 32;
    pub fn parse(b: &[u8]) -> Vec<ResBarrier> {
        b.chunks_exact(Self::SIZE)
            .map(|c| match u32_at(c, 0) {
                0 => ResBarrier::Transition {
                    resource: u64_at(c, 8),
                    subresource: u32_at(c, 16),
                    before: u32_at(c, 20),
                    after: u32_at(c, 24),
                    flags: u32_at(c, 4),
                },
                1 => ResBarrier::Aliasing { before: u64_at(c, 8), after: u64_at(c, 16) },
                2 => ResBarrier::Uav { resource: u64_at(c, 8) },
                k => ResBarrier::Other(k),
            })
            .collect()
    }
}

/// `D3D12_BARRIER_GROUP` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RawBarrierGroup {
    pub kind: u32,
    pub num_barriers: u32,
    pub barriers_ptr: u64,
}

/// `D3D12_GLOBAL_BARRIER` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RawGlobalBarrier {
    pub sync_before: u32,
    pub sync_after: u32,
    pub access_before: u32,
    pub access_after: u32,
}

/// `D3D12_BARRIER_SUBRESOURCE_RANGE` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RawBarrierSubresourceRange {
    pub index_or_first_mip_level: u32,
    pub num_mip_levels: u32,
    pub first_array_slice: u32,
    pub num_array_slices: u32,
    pub first_plane: u32,
    pub num_planes: u32,
}

/// `D3D12_TEXTURE_BARRIER` (64 bytes, 8-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RawTextureBarrier {
    pub sync_before: u32,
    pub sync_after: u32,
    pub access_before: u32,
    pub access_after: u32,
    pub layout_before: u32,
    pub layout_after: u32,
    pub resource: u64,
    pub subresources: RawBarrierSubresourceRange,
    pub flags: u32,
    pub _pad: u32,
}

/// `D3D12_BUFFER_BARRIER` (40 bytes, 8-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RawBufferBarrier {
    pub sync_before: u32,
    pub sync_after: u32,
    pub access_before: u32,
    pub access_after: u32,
    pub resource: u64,
    pub offset: u64,
    pub size: u64,
}

/// One enhanced barrier (`D3D12_GLOBAL/TEXTURE/BUFFER_BARRIER`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupBarrier {
    Global { sync: [u32; 2], access: [u32; 2] },
    Texture { resource: u64, sync: [u32; 2], access: [u32; 2], layout: [u32; 2], subresources: [u32; 6], flags: u32 },
    Buffer { resource: u64, sync: [u32; 2], access: [u32; 2], offset: u64, size: u64 },
}

impl GroupBarrier {
    /// Sizes by group type (global, texture, buffer).
    pub const SIZES: [usize; 3] = [
        std::mem::size_of::<RawGlobalBarrier>(),
        std::mem::size_of::<RawTextureBarrier>(),
        std::mem::size_of::<RawBufferBarrier>(),
    ];

    /// Decodes enhanced barriers of `kind` (`0` global, `1` texture, `2` buffer) from their
    /// recorded `D3D12_*_BARRIER` byte array through `#[repr(C)]` layouts (preserving every word,
    /// including `D3D12_TEXTURE_BARRIER::Flags`).
    pub fn parse(kind: u32, b: &[u8]) -> Vec<GroupBarrier> {
        match kind {
            0 => b
                .chunks_exact(std::mem::size_of::<RawGlobalBarrier>())
                .map(|c| {
                    // SAFETY: `c` is exactly `size_of::<RawGlobalBarrier>()` bytes and every field is `u32`.
                    let r = unsafe { std::ptr::read_unaligned(c.as_ptr().cast::<RawGlobalBarrier>()) };
                    GroupBarrier::Global { sync: [r.sync_before, r.sync_after], access: [r.access_before, r.access_after] }
                })
                .collect(),
            1 => b
                .chunks_exact(std::mem::size_of::<RawTextureBarrier>())
                .map(|c| {
                    // SAFETY: `c` is exactly `size_of::<RawTextureBarrier>()` bytes and every field is an integer.
                    let r = unsafe { std::ptr::read_unaligned(c.as_ptr().cast::<RawTextureBarrier>()) };
                    let s = r.subresources;
                    GroupBarrier::Texture {
                        resource: r.resource,
                        sync: [r.sync_before, r.sync_after],
                        access: [r.access_before, r.access_after],
                        layout: [r.layout_before, r.layout_after],
                        subresources: [s.index_or_first_mip_level, s.num_mip_levels, s.first_array_slice, s.num_array_slices, s.first_plane, s.num_planes],
                        flags: r.flags,
                    }
                })
                .collect(),
            2 => b
                .chunks_exact(std::mem::size_of::<RawBufferBarrier>())
                .map(|c| {
                    // SAFETY: `c` is exactly `size_of::<RawBufferBarrier>()` bytes and every field is an integer.
                    let r = unsafe { std::ptr::read_unaligned(c.as_ptr().cast::<RawBufferBarrier>()) };
                    GroupBarrier::Buffer {
                        resource: r.resource,
                        sync: [r.sync_before, r.sync_after],
                        access: [r.access_before, r.access_after],
                        offset: r.offset,
                        size: r.size,
                    }
                })
                .collect(),
            _ => Vec::new(),
        }
    }
}

impl RawBarrierGroup {
    pub const SIZE: usize = std::mem::size_of::<Self>();

    /// Decodes a `D3D12_BARRIER_GROUP` header from the first `Self::SIZE` bytes of `b`.
    pub fn parse(b: &[u8]) -> Option<Self> {
        if b.len() < Self::SIZE {
            return None;
        }
        // SAFETY: `b.len() >= size_of::<Self>()` and every field is an integer.
        Some(unsafe { std::ptr::read_unaligned(b.as_ptr().cast::<Self>()) })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BarrierGroup {
    /// 0 global, 1 texture, 2 buffer.
    pub kind: u32,
    pub barriers: Vec<GroupBarrier>,
}

/// A `D3D12_TEXTURE_COPY_LOCATION`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TexLoc {
    pub resource: u64,
    pub what: TexLocKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TexLocKind {
    Subresource(u32),
    Placed { offset: u64, format: u32, width: u32, height: u32, depth: u32, row_pitch: u32 },
}

impl TexLoc {
    pub fn parse(b: &[u8]) -> Option<TexLoc> {
        if b.len() < 20 {
            return None;
        }
        let what = match u32_at(b, 8) {
            0 => TexLocKind::Subresource(u32_at(b, 16)),
            _ => TexLocKind::Placed {
                offset: u64_at(b, 16),
                format: u32_at(b, 24),
                width: u32_at(b, 28),
                height: u32_at(b, 32),
                depth: u32_at(b, 36),
                row_pitch: u32_at(b, 40),
            },
        };
        Some(TexLoc { resource: u64_at(b, 0), what })
    }
}

/// `D3D12_RESOURCE_DESC` (56 bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceDesc {
    /// 1 buffer, 2 1D, 3 2D, 4 3D.
    pub dimension: u32,
    pub alignment: u64,
    pub width: u64,
    pub height: u32,
    pub depth_or_array: u16,
    pub mips: u16,
    pub format: u32,
    pub samples: u32,
    pub quality: u32,
    pub layout: u32,
    pub flags: u32,
}

impl ResourceDesc {
    pub const SIZE: usize = 56;

    /// Mip levels of a texture: `MipLevels`, the full chain for 0 (D3D12 semantics, as victory-gpu
    /// resource.rs `mip_count`). Every user of a texture's level count goes through this.
    pub fn mip_levels(&self) -> u32 {
        match self.mips {
            0 => {
                let h = if self.dimension == 2 { 1 } else { u64::from(self.height) };
                let d = if self.dimension == 4 { u64::from(self.depth_or_array) } else { 1 };
                64 - self.width.max(h).max(d).max(1).leading_zeros()
            }
            n => u32::from(n),
        }
    }
    pub fn parse(b: &[u8]) -> Option<ResourceDesc> {
        (b.len() >= Self::SIZE).then(|| {
            let w: [u32; 14] = std::array::from_fn(|i| u32_at(b, i * 4));
            Self::from_words(&w)
        })
    }

    /// Decodes a `ResourceDesc` directly from 14 little-endian `u32` words (matching `parse`).
    #[inline]
    pub fn from_words(w: &[u32; 14]) -> ResourceDesc {
        ResourceDesc {
            dimension: w[0],
            alignment: u64::from(w[2]) | (u64::from(w[3]) << 32),
            width: u64::from(w[4]) | (u64::from(w[5]) << 32),
            height: w[6],
            depth_or_array: w[7] as u16,
            mips: (w[7] >> 16) as u16,
            format: w[8],
            samples: w[9],
            quality: w[10],
            layout: w[11],
            flags: w[12],
        }
    }

    /// The `flags` field (`w[12]`) of a 14-word `ResourceDesc` without decoding the rest.
    #[inline]
    pub const fn flags_of_words(w: &[u32; 14]) -> u32 {
        w[12]
    }

    pub fn is_buffer(&self) -> bool {
        self.dimension == 1
    }
}

/// The hand-written offsets above against `#[repr(C)]` mirrors of the D3D12 structs (sizes as in
/// d3d12.h): a mismatch fails here.
#[cfg(test)]
mod layout {
    use std::mem::{offset_of, size_of};

    #[repr(C)]
    struct ResourceDescRaw {
        dimension: u32,
        _pad: u32,
        alignment: u64,
        width: u64,
        height: u32,
        depth_or_array: u16,
        mips: u16,
        format: u32,
        samples: u32,
        quality: u32,
        layout: u32,
        flags: u32,
        _tail: u32,
    }

    #[test]
    fn from_words_matches_parse_and_flags_offset() {
        let w: [u32; 14] = [3, 0x1111, 0x10000, 0, 1920, 0, 1080, (5 << 16) | 6, 87, 1, 0, 2, 0x5, 0x2222];
        let mut bytes = [0u8; 56];
        for (i, word) in w.iter().enumerate() {
            bytes[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
        let parsed = super::ResourceDesc::parse(&bytes).unwrap();
        let direct = super::ResourceDesc::from_words(&w);
        assert_eq!(parsed, direct);
        assert_eq!(super::ResourceDesc::flags_of_words(&w), parsed.flags);
        assert_eq!(size_of::<ResourceDescRaw>(), super::ResourceDesc::SIZE);
        assert_eq!(offset_of!(ResourceDescRaw, flags), 12 * 4);
    }

    #[repr(C)]
    struct IndexBufferView { location: u64, size: u32, format: u32 }
    #[repr(C)]
    struct VertexBufferView { location: u64, size: u32, stride: u32 }
    #[repr(C)]
    struct ResourceDesc { dimension: u32, alignment: u64, width: u64, height: u32, depth_or_array: u16, mips: u16, format: u32, count: u32, quality: u32, layout: u32, flags: u32 }
    #[repr(C)]
    struct TransitionBarrier { resource: u64, subresource: u32, before: u32, after: u32 }
    #[repr(C)]
    struct ResourceBarrier { kind: u32, flags: u32, union: TransitionBarrier }
    #[repr(C)]
    struct SubresourceRange { mip: u32, mips: u32, slice: u32, slices: u32, plane: u32, planes: u32 }
    #[repr(C)]
    struct TextureBarrier { sync: [u32; 2], access: [u32; 2], layout: [u32; 2], resource: u64, subresources: SubresourceRange, flags: u32 }
    #[repr(C)]
    struct BufferBarrier { sync: [u32; 2], access: [u32; 2], resource: u64, offset: u64, size: u64 }
    #[repr(C)]
    struct Footprint { format: u32, width: u32, height: u32, depth: u32, row_pitch: u32 }
    #[repr(C)]
    struct PlacedFootprint { offset: u64, footprint: Footprint }
    #[repr(C)]
    struct CopyLocation { resource: u64, kind: u32, union: PlacedFootprint }
    #[repr(C)]
    struct Viewport { x: f32, y: f32, w: f32, h: f32, min: f32, max: f32 }

    #[test]
    fn offsets_match_the_d3d12_structs() {
        assert_eq!((size_of::<IndexBufferView>(), offset_of!(IndexBufferView, size), offset_of!(IndexBufferView, format)), (16, 8, 12));
        assert_eq!((size_of::<VertexBufferView>(), offset_of!(VertexBufferView, stride)), (super::VertexView::SIZE, 12));
        assert_eq!(size_of::<ResourceDesc>(), super::ResourceDesc::SIZE);
        assert_eq!(
            [offset_of!(ResourceDesc, alignment), offset_of!(ResourceDesc, width), offset_of!(ResourceDesc, height), offset_of!(ResourceDesc, depth_or_array), offset_of!(ResourceDesc, mips), offset_of!(ResourceDesc, format), offset_of!(ResourceDesc, count), offset_of!(ResourceDesc, quality), offset_of!(ResourceDesc, layout), offset_of!(ResourceDesc, flags)],
            [8, 16, 24, 28, 30, 32, 36, 40, 44, 48]
        );
        let t = offset_of!(ResourceBarrier, union);
        assert_eq!((size_of::<ResourceBarrier>(), t, t + offset_of!(TransitionBarrier, subresource), t + offset_of!(TransitionBarrier, before), t + offset_of!(TransitionBarrier, after)), (super::ResBarrier::SIZE, 8, 16, 20, 24));
        assert_eq!((size_of::<TextureBarrier>(), offset_of!(TextureBarrier, layout), offset_of!(TextureBarrier, resource), offset_of!(TextureBarrier, subresources), offset_of!(TextureBarrier, flags)), (super::GroupBarrier::SIZES[1], 16, 24, 32, 56));
        assert_eq!((size_of::<BufferBarrier>(), offset_of!(BufferBarrier, resource), offset_of!(BufferBarrier, offset), offset_of!(BufferBarrier, size)), (super::GroupBarrier::SIZES[2], 16, 24, 32));
        assert_eq!(super::GroupBarrier::SIZES, [16, 64, 40]);
        assert_eq!(
            (
                size_of::<super::RawBarrierGroup>(),
                offset_of!(super::RawBarrierGroup, kind),
                offset_of!(super::RawBarrierGroup, num_barriers),
                offset_of!(super::RawBarrierGroup, barriers_ptr),
            ),
            (16, 0, 4, 8)
        );
        assert_eq!(
            (
                offset_of!(super::RawTextureBarrier, layout_before),
                offset_of!(super::RawTextureBarrier, resource),
                offset_of!(super::RawTextureBarrier, subresources),
                offset_of!(super::RawTextureBarrier, flags),
            ),
            (16, 24, 32, 56)
        );
        let u = offset_of!(CopyLocation, union);
        assert_eq!((offset_of!(CopyLocation, kind), u, u + offset_of!(PlacedFootprint, footprint), u + 8 + offset_of!(Footprint, row_pitch)), (8, 16, 24, 40));
        assert_eq!(size_of::<Viewport>(), super::Viewport::SIZE);
    }

    #[test]
    fn group_barriers_decode_all_fields_including_texture_flags() {
        let g = super::RawGlobalBarrier { sync_before: 0x1, sync_after: 0x2, access_before: 0x4, access_after: 0x8 };
        // SAFETY: `g` is `#[repr(C)]` plain integers.
        let gb = unsafe { std::slice::from_raw_parts((&g as *const super::RawGlobalBarrier).cast::<u8>(), size_of::<super::RawGlobalBarrier>()) };
        assert_eq!(super::GroupBarrier::parse(0, gb), vec![super::GroupBarrier::Global { sync: [0x1, 0x2], access: [0x4, 0x8] }]);

        let t = super::RawTextureBarrier {
            sync_before: 0x10,
            sync_after: 0x20,
            access_before: 0x40,
            access_after: 0x80,
            layout_before: 0xFFFF_FFFF, // D3D12_BARRIER_LAYOUT_UNDEFINED
            layout_after: 5,            // D3D12_BARRIER_LAYOUT_RENDER_TARGET
            resource: 0x1234_5678_9ABC_DEF0,
            subresources: super::RawBarrierSubresourceRange {
                index_or_first_mip_level: 1,
                num_mip_levels: 4,
                first_array_slice: 2,
                num_array_slices: 6,
                first_plane: 0,
                num_planes: 2,
            },
            flags: 1, // D3D12_TEXTURE_BARRIER_FLAG_DISCARD
            _pad: 0,
        };
        // SAFETY: `t` is `#[repr(C)]` plain integers.
        let tb = unsafe { std::slice::from_raw_parts((&t as *const super::RawTextureBarrier).cast::<u8>(), size_of::<super::RawTextureBarrier>()) };
        assert_eq!(
            super::GroupBarrier::parse(1, tb),
            vec![super::GroupBarrier::Texture {
                resource: 0x1234_5678_9ABC_DEF0,
                sync: [0x10, 0x20],
                access: [0x40, 0x80],
                layout: [0xFFFF_FFFF, 5],
                subresources: [1, 4, 2, 6, 0, 2],
                flags: 1,
            }]
        );

        let b = super::RawBufferBarrier { sync_before: 1, sync_after: 2, access_before: 3, access_after: 4, resource: 0xDEAD_BEEF, offset: 0x1000, size: 0x4000 };
        // SAFETY: `b` is `#[repr(C)]` plain integers.
        let bb = unsafe { std::slice::from_raw_parts((&b as *const super::RawBufferBarrier).cast::<u8>(), size_of::<super::RawBufferBarrier>()) };
        assert_eq!(
            super::GroupBarrier::parse(2, bb),
            vec![super::GroupBarrier::Buffer { resource: 0xDEAD_BEEF, sync: [1, 2], access: [3, 4], offset: 0x1000, size: 0x4000 }]
        );

        assert!(super::GroupBarrier::parse(3, tb).is_empty());
        assert!(super::GroupBarrier::parse(1, &tb[..63]).is_empty());

        let hdr = super::RawBarrierGroup { kind: 1, num_barriers: 3, barriers_ptr: 0x7FFF_0000 };
        // SAFETY: `hdr` is `#[repr(C)]` plain integers.
        let hb = unsafe { std::slice::from_raw_parts((&hdr as *const super::RawBarrierGroup).cast::<u8>(), size_of::<super::RawBarrierGroup>()) };
        let parsed = super::RawBarrierGroup::parse(hb).unwrap();
        assert_eq!((parsed.kind, parsed.num_barriers, parsed.barriers_ptr), (1, 3, 0x7FFF_0000));
    }
}

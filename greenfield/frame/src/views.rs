//! `views.bin`: the host view table at the window's start (format from
//! `descriptor.rs` `views_bytes` / `set_views` on the capture branch).
//!
//! Title descriptor slots hold `[tag, i, generation]`; the tag is `vVIE`
//! and the top two bits of `generation` say how to read the rest:
//! 0 = table entry `i` (valid while `generation` is that entry's),
//! 1 = a constant buffer view named whole (address + size in the payload),
//! 2 = a view of placed memory (address + shape number in the payload).

use crate::rd::*;

pub const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");
pub const RTV_TAG: u32 = u32::from_le_bytes(*b"vRTV");
pub const DSV_TAG: u32 = u32::from_le_bytes(*b"vDSV");
const KIND_SHIFT: u32 = 30;
const GENERATIONS: u32 = (1 << KIND_SHIFT) - 1;
const CONSTANT: u32 = 1;
const PLACED: u32 = 2;
const CONSTANT_ADDRESS_BITS: u32 = 47;
const PLACED_ADDRESS_BITS: u32 = 40;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum View {
    /// Constant buffer: GPU address and size.
    Constant { address: u64, size: u32 },
    /// Shader resource: resource object, description (none: the resource's own).
    Shader { resource: u64, desc: Option<[u32; 10]> },
    Unordered { resource: u64, counter: u64, desc: Option<[u32; 10]> },
    Sampler([u32; 13]),
    ConsoleSampler([u32; 27]),
    /// A view of memory without a resource object: unordered?, the resource
    /// description words, then the view's (words 10 and 11 are the address).
    Placed { unordered: bool, resource: [u32; 14], desc: [u32; 16] },
}

impl View {
    /// The resource objects the view names (`[0, 0]` for views without a resource object).
    #[inline]
    pub fn resources(&self) -> [u64; 2] {
        self.as_ref().resources()
    }

    /// Borrowed view of `self` without cloning payload arrays.
    #[inline]
    pub fn as_ref(&self) -> ViewRef<'_> {
        match self {
            View::Constant { address, size } => ViewRef::Constant { address: *address, size: *size },
            View::Shader { resource, desc } => ViewRef::Shader { resource: *resource, desc: desc.as_ref() },
            View::Unordered { resource, counter, desc } => {
                ViewRef::Unordered { resource: *resource, counter: *counter, desc: desc.as_ref() }
            }
            View::Sampler(w) => ViewRef::Sampler(w),
            View::ConsoleSampler(w) => ViewRef::ConsoleSampler(w),
            View::Placed { unordered, resource, desc } => ViewRef::Placed {
                unordered: *unordered,
                address: u64::from(desc[10]) | u64::from(desc[11]) << 32,
                resource,
                desc: desc[..10].try_into().expect("16-word placed desc"),
                tail: desc[12..].try_into().expect("16-word placed desc"),
                meta: None,
            },
        }
    }

    /// The memory address of a placed view.
    pub fn placed_address(&self) -> Option<u64> {
        match self {
            View::Placed { desc, .. } => Some(u64::from(desc[10]) | u64::from(desc[11]) << 32),
            _ => None,
        }
    }
}

/// Pre-decoded metadata for a placed [`Shape`], computed once when a shape arrives (`Call::ViewShape`
/// or `ViewTable::parse`) so hot placed-texture slot writes avoid stripping filler words and
/// re-decoding `ResourceDesc` on every miss.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlacedShape {
    /// True for shapes populated by `ViewShape` / `parse`; false for unfilled gap entries.
    pub valid: bool,
    /// Shape number in [`ViewTable::shapes`].
    pub shape_index: u32,
    /// Resource description words with stack-filler words `[1]` and `[13]` zeroed (`without_filler`).
    pub key_words: [u32; 14],
    /// Pre-decoded `D3D12_RESOURCE_DESC` from `key_words`.
    pub resource_desc: crate::d3d::ResourceDesc,
    /// First mip level (`victory-gpu` `resource::first_mip`: shader views of 2D textures only).
    pub first_mip: u32,
    /// Whether this placed texture is filled from title memory (`flags & 7 == 0`).
    pub filled: bool,
}

impl Default for PlacedShape {
    fn default() -> Self {
        Self {
            valid: false,
            shape_index: 0,
            key_words: [0; 14],
            resource_desc: crate::d3d::ResourceDesc::from_words(&[0; 14]),
            first_mip: 0,
            filled: true,
        }
    }
}

impl PlacedShape {
    /// Strips layout filler words (`[1]` and `[13]`) matching `victory-gpu`'s `without_filler`.
    #[inline]
    pub const fn strip_filler(mut words: [u32; 14]) -> [u32; 14] {
        words[1] = 0;
        words[13] = 0;
        words
    }

    pub fn from_shape(shape_index: u32, &(unordered, resource, rest): &Shape) -> Self {
        let key_words = Self::strip_filler(resource);
        let resource_desc = crate::d3d::ResourceDesc::from_words(&key_words);
        let first_mip = if !unordered && rest[1] == 4 { rest[4].min(15) } else { 0 };
        let filled = resource_desc.flags & 7 == 0;
        Self { valid: true, shape_index, key_words, resource_desc, first_mip, filled }
    }
}

/// Borrowed counterpart of [`View`] returned by [`ViewTable::resolve_ref`] without cloning.
#[derive(Clone, Copy, Debug, Eq)]
pub enum ViewRef<'a> {
    Constant { address: u64, size: u32 },
    Shader { resource: u64, desc: Option<&'a [u32; 10]> },
    Unordered { resource: u64, counter: u64, desc: Option<&'a [u32; 10]> },
    Sampler(&'a [u32; 13]),
    ConsoleSampler(&'a [u32; 27]),
    Placed {
        unordered: bool,
        address: u64,
        resource: &'a [u32; 14],
        desc: &'a [u32; 10],
        tail: &'a [u32; 4],
        /// Pre-decoded metadata when resolved from `ViewTable::shapes`; `None` for table entries.
        meta: Option<&'a PlacedShape>,
    },
}

impl PartialEq for ViewRef<'_> {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Constant { address: a1, size: s1 }, Self::Constant { address: a2, size: s2 }) => a1 == a2 && s1 == s2,
            (Self::Shader { resource: r1, desc: d1 }, Self::Shader { resource: r2, desc: d2 }) => r1 == r2 && d1 == d2,
            (Self::Unordered { resource: r1, counter: c1, desc: d1 }, Self::Unordered { resource: r2, counter: c2, desc: d2 }) => r1 == r2 && c1 == c2 && d1 == d2,
            (Self::Sampler(a), Self::Sampler(b)) => a == b,
            (Self::ConsoleSampler(a), Self::ConsoleSampler(b)) => a == b,
            (
                Self::Placed { unordered: u1, address: a1, resource: r1, desc: d1, tail: t1, .. },
                Self::Placed { unordered: u2, address: a2, resource: r2, desc: d2, tail: t2, .. },
            ) => u1 == u2 && a1 == a2 && r1 == r2 && d1 == d2 && t1 == t2,
            _ => false,
        }
    }
}

impl ViewRef<'_> {
    /// The resource objects the view names (`[0, 0]` for views without a resource object).
    #[inline]
    pub fn resources(self) -> [u64; 2] {
        match self {
            ViewRef::Shader { resource, .. } => [resource, 0],
            ViewRef::Unordered { resource, counter, .. } => [resource, counter],
            _ => [0, 0],
        }
    }

    pub fn to_owned(self) -> View {
        match self {
            ViewRef::Constant { address, size } => View::Constant { address, size },
            ViewRef::Shader { resource, desc } => View::Shader { resource, desc: desc.copied() },
            ViewRef::Unordered { resource, counter, desc } => {
                View::Unordered { resource, counter, desc: desc.copied() }
            }
            ViewRef::Sampler(w) => View::Sampler(*w),
            ViewRef::ConsoleSampler(w) => View::ConsoleSampler(*w),
            ViewRef::Placed { unordered, address, resource, desc, tail, .. } => {
                let mut full = [0u32; 16];
                full[..10].copy_from_slice(desc);
                (full[10], full[11]) = (address as u32, (address >> 32) as u32);
                full[12..].copy_from_slice(tail);
                View::Placed { unordered, resource: *resource, desc: full }
            }
        }
    }
}

pub type Shape = (bool, [u32; 14], [u32; 14]);

#[derive(Default, Debug)]
pub struct ViewTable {
    pub entries: Vec<(View, u32)>,
    pub free: Vec<u32>,
    pub shapes: Vec<Shape>,
    shape_meta: Vec<PlacedShape>,
}

struct Cur<'a>(&'a [u8]);

impl Cur<'_> {
    fn u8(&mut self) -> Option<u8> {
        let (&b, r) = self.0.split_first()?;
        self.0 = r;
        Some(b)
    }
    fn u32(&mut self) -> Option<u32> {
        let (h, r) = self.0.split_at_checked(4)?;
        self.0 = r;
        Some(u32::from_le_bytes(h.try_into().ok()?))
    }
    fn u64(&mut self) -> Option<u64> {
        let (h, r) = self.0.split_at_checked(8)?;
        self.0 = r;
        Some(u64::from_le_bytes(h.try_into().ok()?))
    }
    fn words<const N: usize>(&mut self) -> Option<[u32; N]> {
        let mut w = [0u32; N];
        for x in &mut w {
            *x = self.u32()?;
        }
        Some(w)
    }
}

impl ViewTable {
    /// Parses `views.bin`; `None` when it does not parse exactly.
    pub fn parse(data: &[u8]) -> Option<ViewTable> {
        let d = &mut Cur(data);
        let mut t = ViewTable::default();
        let n = d.u32()?;
        for _ in 0..n {
            let generation = d.u32()?;
            t.entries.push((Self::view(d)?, generation));
        }
        let free = d.u32()?;
        for _ in 0..free {
            t.free.push(d.u32()?);
        }
        let shapes = d.u32()?;
        for n in 0..shapes {
            let s = Self::shape(d)?;
            t.shape_meta.push(PlacedShape::from_shape(n, &s));
            t.shapes.push(s);
        }
        d.0.is_empty().then_some(t)
    }

    /// One view in the `views.bin` encoding: a kind byte, then its fields.
    fn view(d: &mut Cur<'_>) -> Option<View> {
        Some(match d.u8()? {
            0 => View::Constant { address: d.u64()?, size: d.u32()? },
            1 => {
                let resource = d.u64()?;
                let some = d.u8()? != 0;
                let w = d.words::<10>()?;
                View::Shader { resource, desc: some.then_some(w) }
            }
            2 => {
                let resource = d.u64()?;
                let counter = d.u64()?;
                let some = d.u8()? != 0;
                let w = d.words::<10>()?;
                View::Unordered { resource, counter, desc: some.then_some(w) }
            }
            3 => View::Sampler(d.words::<13>()?),
            4 => View::ConsoleSampler(d.words::<27>()?),
            5 => {
                let unordered = d.u8()? != 0;
                View::Placed { unordered, resource: d.words::<14>()?, desc: d.words::<16>()? }
            }
            _ => return None,
        })
    }

    fn shape(d: &mut Cur<'_>) -> Option<Shape> {
        let u = d.u8()? != 0;
        Some((u, d.words::<14>()?, d.words::<14>()?))
    }

    /// Applies a live view-table event (`Call::ViewEntry`, `ViewShape`, `ViewForget`; victory-gpu
    /// sends them under its table's lock, so applied in stream order the table is victory-gpu's
    /// at that point and [`ViewTable::resolve`] answers as its `view_at` does). False for other
    /// calls and for events that do not parse.
    pub fn apply(&mut self, call: &crate::decode::Call<'_>) -> bool {
        use crate::decode::Call;
        match *call {
            Call::ViewEntry { i, generation, view: Some(b) } => {
                let d = &mut Cur(b);
                let Some(view) = Self::view(d).filter(|_| d.0.is_empty()) else { return false };
                let slot = self.slot(i);
                *slot = (view, generation);
                true
            }
            Call::ViewForget { i, generation } => {
                self.slot(i).1 = generation;
                true
            }
            Call::ViewShape { number, shape: Some(b) } => {
                let d = &mut Cur(b);
                let Some(shape) = Self::shape(d).filter(|_| d.0.is_empty()) else { return false };
                let n = number as usize;
                if self.shapes.len() <= n {
                    self.shapes.resize(n + 1, (false, [0; 14], [0; 14]));
                    self.shape_meta.resize(n + 1, PlacedShape::default());
                }
                self.shape_meta[n] = PlacedShape::from_shape(number, &shape);
                self.shapes[n] = shape;
                true
            }
            _ => false,
        }
    }

    /// Entry `i`, the table grown to hold it (filler entries match no record: their generation
    /// has the kind bits set).
    fn slot(&mut self, i: u32) -> &mut (View, u32) {
        let i = i as usize;
        if self.entries.len() <= i {
            self.entries.resize(i + 1, (View::Constant { address: 0, size: 0 }, u32::MAX));
        }
        &mut self.entries[i]
    }

    /// The view a slot's three words name, without cloning payload arrays.
    #[inline]
    pub fn resolve_ref(&self, slot: [u32; 3]) -> ResolvedRef<'_> {
        let [tag, i, generation] = slot;
        if tag != VIEW_TAG {
            return ResolvedRef::NotAView(tag);
        }
        match generation >> KIND_SHIFT {
            0 => match self.entries.get(i as usize) {
                None => ResolvedRef::BeyondTable,
                Some((v, current)) if *current == generation => ResolvedRef::View(v.as_ref()),
                Some(_) => ResolvedRef::Stale,
            },
            CONSTANT => {
                let payload = u64::from(generation & GENERATIONS) << 32 | u64::from(i);
                let code = (payload >> CONSTANT_ADDRESS_BITS) as u32;
                let size = if code >> 14 == 0 { code } else { (code & 0x3fff) << 8 };
                ResolvedRef::View(ViewRef::Constant { address: payload & ((1 << CONSTANT_ADDRESS_BITS) - 1), size })
            }
            PLACED => {
                let payload = u64::from(generation & GENERATIONS) << 32 | u64::from(i);
                let address = payload & ((1 << PLACED_ADDRESS_BITS) - 1);
                let shape_i = (payload >> PLACED_ADDRESS_BITS) as usize;
                match self.shapes.get(shape_i) {
                    None => ResolvedRef::BadShape,
                    Some((unordered, resource, rest)) => ResolvedRef::View(ViewRef::Placed {
                        unordered: *unordered,
                        address,
                        resource,
                        desc: rest[..10].try_into().expect("14-word shape desc"),
                        tail: rest[10..].try_into().expect("14-word shape desc"),
                        meta: self.shape_meta.get(shape_i).filter(|m| m.valid),
                    }),
                }
            }
            _ => ResolvedRef::Stale,
        }
    }

    /// The view a slot's three words name, as the title's run would read it.
    pub fn resolve(&self, slot: [u32; 3]) -> Resolved {
        self.resolve_ref(slot).to_owned()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResolvedRef<'a> {
    View(ViewRef<'a>),
    /// The slot's tag is not `vVIE` (a render target record, or empty).
    NotAView(u32),
    /// Table entry past the window-start table (made inside the window).
    BeyondTable,
    /// The entry's generation moved on (or an unknown kind).
    Stale,
    BadShape,
}

impl ResolvedRef<'_> {
    pub fn to_owned(self) -> Resolved {
        match self {
            ResolvedRef::View(v) => Resolved::View(v.to_owned()),
            ResolvedRef::NotAView(t) => Resolved::NotAView(t),
            ResolvedRef::BeyondTable => Resolved::BeyondTable,
            ResolvedRef::Stale => Resolved::Stale,
            ResolvedRef::BadShape => Resolved::BadShape,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Resolved {
    View(View),
    /// The slot's tag is not `vVIE` (a render target record, or empty).
    NotAView(u32),
    /// Table entry past the window-start table (made inside the window).
    BeyondTable,
    /// The entry's generation moved on (or an unknown kind).
    Stale,
    BadShape,
}

impl Resolved {
    #[inline]
    pub fn as_ref(&self) -> ResolvedRef<'_> {
        match self {
            Resolved::View(v) => ResolvedRef::View(v.as_ref()),
            Resolved::NotAView(t) => ResolvedRef::NotAView(*t),
            Resolved::BeyondTable => ResolvedRef::BeyondTable,
            Resolved::Stale => ResolvedRef::Stale,
            Resolved::BadShape => ResolvedRef::BadShape,
        }
    }
}

/// A render target or depth view record in descriptor memory (112 bytes at
/// most): tag, described flag, resource object, six description words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetRecord {
    pub tag: u32,
    pub described: bool,
    pub resource: u64,
    pub desc: [u32; 6],
}

impl TargetRecord {
    pub const SIZE: usize = 40;
    pub fn parse(b: &[u8]) -> Option<TargetRecord> {
        if b.len() < Self::SIZE {
            return None;
        }
        let tag = u32_at(b, 0);
        if tag != RTV_TAG && tag != DSV_TAG {
            return None;
        }
        let mut desc = [0u32; 6];
        for (i, d) in desc.iter_mut().enumerate() {
            *d = u32_at(b, 16 + 4 * i);
        }
        Some(TargetRecord { tag, described: u32_at(b, 4) != 0, resource: u64_at(b, 8), desc })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::Call;

    fn shader_view_bytes(resource: u64, desc: [u32; 10]) -> Vec<u8> {
        let mut b = vec![1];
        b.extend_from_slice(&resource.to_le_bytes());
        b.push(1);
        desc.iter().for_each(|w| b.extend_from_slice(&w.to_le_bytes()));
        b
    }

    /// The live table events, applied in order, resolve as victory-gpu's `view_at` does.
    #[test]
    fn table_events_resolve_like_view_at() {
        let mut t = ViewTable::default();
        let v = shader_view_bytes(0x1234, [28, 4, 0, 1, 0, 0, 0, 0, 0, 0]);
        // Entry 2 first (entries can arrive out of order across a gap).
        assert!(t.apply(&Call::ViewEntry { i: 2, generation: 1, view: Some(&v) }));
        assert!(matches!(t.resolve([VIEW_TAG, 2, 1]), Resolved::View(View::Shader { resource: 0x1234, .. })));
        // The gap matches no record.
        assert_eq!(t.resolve([VIEW_TAG, 0, 1]), Resolved::Stale);
        assert_eq!(t.resolve([VIEW_TAG, 9, 1]), Resolved::BeyondTable);
        // Freed: the old generation goes stale; reused with the new one, it names the new view.
        assert!(t.apply(&Call::ViewForget { i: 2, generation: 2 }));
        assert_eq!(t.resolve([VIEW_TAG, 2, 1]), Resolved::Stale);
        let w = shader_view_bytes(0x5678, [0; 10]);
        assert!(t.apply(&Call::ViewEntry { i: 2, generation: 2, view: Some(&w) }));
        assert!(matches!(t.resolve([VIEW_TAG, 2, 2]), Resolved::View(View::Shader { resource: 0x5678, .. })));
        // Trailing bytes: refused.
        let mut bad = w.clone();
        bad.push(0);
        assert!(!t.apply(&Call::ViewEntry { i: 3, generation: 1, view: Some(&bad) }));
    }

    #[test]
    fn shape_events_number_placed_views() {
        let mut t = ViewTable::default();
        let mut s = vec![1u8];
        (0..28u32).for_each(|w| s.extend_from_slice(&w.to_le_bytes()));
        assert!(t.apply(&Call::ViewShape { number: 0, shape: Some(&s) }));
        // A placed record: shape 0 at address 0x10000.
        let payload: u64 = 0x10000;
        let slot = [VIEW_TAG, payload as u32, PLACED << KIND_SHIFT | (payload >> 32) as u32];
        match t.resolve(slot) {
            Resolved::View(v @ View::Placed { unordered: true, .. }) => assert_eq!(v.placed_address(), Some(0x10000)),
            other => panic!("{other:?}"),
        }
        let other_shape = [VIEW_TAG, payload as u32, PLACED << KIND_SHIFT | (1 << (PLACED_ADDRESS_BITS - 32))];
        assert_eq!(t.resolve(other_shape), Resolved::BadShape);
    }

    #[test]
    fn resolve_ref_and_resources_match_owned_across_all_variants() {
        let mut t = ViewTable::default();
        let shader = shader_view_bytes(0x1234, [28, 4, 0, 1, 0, 0, 0, 0, 0, 0]);
        assert!(t.apply(&Call::ViewEntry { i: 0, generation: 1, view: Some(&shader) }));

        let mut uav = vec![2u8];
        uav.extend_from_slice(&0xaaaa_u64.to_le_bytes());
        uav.extend_from_slice(&0xbbbb_u64.to_le_bytes());
        uav.push(0);
        [0u32; 10].iter().for_each(|w| uav.extend_from_slice(&w.to_le_bytes()));
        assert!(t.apply(&Call::ViewEntry { i: 1, generation: 5, view: Some(&uav) }));

        let mut shape = vec![1u8];
        (100..128u32).for_each(|w| shape.extend_from_slice(&w.to_le_bytes()));
        assert!(t.apply(&Call::ViewShape { number: 0, shape: Some(&shape) }));

        let const_addr = 0x12_3456_7890_u64;
        let const_payload = const_addr | (64u64 << CONSTANT_ADDRESS_BITS);
        let placed_addr = 0xabcd_0000_u64;
        let samples = [
            [0, 0, 0],
            [0x3f80_0000, 1, 2],
            [VIEW_TAG, 0, 1],
            [VIEW_TAG, 1, 5],
            [VIEW_TAG, 0, 99],
            [VIEW_TAG, 42, 1],
            [VIEW_TAG, const_payload as u32, (CONSTANT << KIND_SHIFT) | (const_payload >> 32) as u32],
            [VIEW_TAG, placed_addr as u32, (PLACED << KIND_SHIFT) | (placed_addr >> 32) as u32],
            [VIEW_TAG, placed_addr as u32, (PLACED << KIND_SHIFT) | (1 << (PLACED_ADDRESS_BITS - 32))],
            [VIEW_TAG, 0, 3 << KIND_SHIFT],
        ];
        for slot in samples {
            let owned = t.resolve(slot);
            let borrowed = t.resolve_ref(slot);
            assert_eq!(borrowed.to_owned(), owned, "slot {slot:x?}");
            assert_eq!(owned.as_ref(), borrowed, "as_ref mismatch for {slot:x?}");
            if let (Resolved::View(v), ResolvedRef::View(vr)) = (&owned, borrowed) {
                assert_eq!(v.resources(), vr.resources());
            }
        }
        assert_eq!(View::Constant { address: 0x100, size: 64 }.resources(), [0, 0]);
        assert_eq!(View::Shader { resource: 0x1234, desc: None }.resources(), [0x1234, 0]);
        assert_eq!(View::Unordered { resource: 0xaaaa, counter: 0xbbbb, desc: None }.resources(), [0xaaaa, 0xbbbb]);
    }

    #[test]
    fn placed_shape_predecodes_filler_desc_mip_and_gap_validity() {
        let mut t = ViewTable::default();
        let res_words: [u32; 14] = [3, 0xdead_beef, 0x10000, 0, 1920, 0, 1080, (5 << 16) | 1, 87, 1, 0, 2, 0, 0xcafe_babe];
        let mut desc_words = [0u32; 14];
        desc_words[1] = 4; // 2D SRV
        desc_words[4] = 3; // first mip = 3
        let mut shape = vec![0u8]; // unordered = false (SRV)
        res_words.iter().chain(desc_words.iter()).for_each(|w| shape.extend_from_slice(&w.to_le_bytes()));
        // Insert at shape 2 leaving 0 and 1 as unfilled gaps.
        assert!(t.apply(&Call::ViewShape { number: 2, shape: Some(&shape) }));

        let addr = 0x2000_0000u64;
        let mk_slot = |shape_no: u64| {
            let payload = addr | (shape_no << PLACED_ADDRESS_BITS);
            [VIEW_TAG, payload as u32, (PLACED << KIND_SHIFT) | (payload >> 32) as u32]
        };
        // Gap shape 0 must NOT carry valid pre-decoded metadata.
        match t.resolve_ref(mk_slot(0)) {
            ResolvedRef::View(ViewRef::Placed { meta, .. }) => assert!(meta.is_none()),
            other => panic!("{other:?}"),
        }
        // Shape 2 carries exact pre-decoded metadata.
        match t.resolve_ref(mk_slot(2)) {
            ResolvedRef::View(ViewRef::Placed { meta: Some(m), .. }) => {
                assert!(m.valid && m.shape_index == 2);
                assert_eq!(m.key_words[1], 0);
                assert_eq!(m.key_words[13], 0);
                assert_eq!(m.resource_desc, crate::d3d::ResourceDesc::from_words(&m.key_words));
                assert_eq!(m.first_mip, 3);
                assert!(m.filled);
            }
            other => panic!("{other:?}"),
        }
    }
}

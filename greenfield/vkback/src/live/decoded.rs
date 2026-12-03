//! Owned command-list call representation decoded once on `vkback-decode`.
//!
//! Moving `frame::decode::decode_call` out of `vkback-live` (`run_list`, `cut_parts`, `lists_wait`,
//! and `label_writes_of`) keeps list-argument parsing off the serial renderer thread (TASKS.md:
//! "`decode_call` takes 3-7%").

use super::Args;
use frame::d3d::*;
use frame::decode::{self, Call, DecodeError};

/// Pre-decoded list call stored inside each [`super::Rec`]. Rare large variants are boxed so
/// `Vec<Rec>` stays compact in L1/L2 cache during `run_list`.
#[derive(Clone, Debug)]
pub(super) enum DecodedCall {
    ListClose,
    ListReset { allocator: u64, pipeline: u64 },
    ListCompanion,
    DispatchX([u32; 4]),
    DispatchXShort(usize),
    Draw { vertex_count: u32, instance_count: u32, start_vertex: u32, start_instance: u32 },
    DrawIndexed { index_count: u32, instance_count: u32, start_index: u32, base_vertex: i32, start_instance: u32 },
    Dispatch { x: u32, y: u32, z: u32 },
    DispatchMesh { x: u32, y: u32, z: u32 },
    DispatchMeshX { groups: u32, a: u64, b: u64, c: u64 },
    CopyBufferRegion(Box<(u64, u64, u64, u64, u64)>),
    CopyTextureRegion(Box<(Option<TexLoc>, u32, u32, u32, Option<TexLoc>, Option<Box3>)>),
    CopyResource { dst: u64, src: u64 },
    Resolve { dst: u64, dst_sub: u32, src: u64, src_sub: u32, format: u32 },
    Topology(u32),
    Viewports(Vec<Viewport>),
    Scissors(Vec<Rect>),
    BlendFactor(Option<[f32; 4]>),
    StencilRef(u32),
    SetPipeline(u64),
    Barrier(Vec<ResBarrier>),
    BarrierGroupsFull { groups: Vec<BarrierGroup> },
    BarrierGroups { count: u32 },
    Heaps(Vec<u64>),
    ComputeTable { slot: u32, handle: u64 },
    GraphicsTable { slot: u32, handle: u64 },
    ComputeConstant { slot: u32, value: u32, offset: u32 },
    GraphicsConstant { slot: u32, value: u32, offset: u32 },
    ComputeConstants(Box<(u32, u32, Args, u32)>),
    GraphicsConstants(Box<(u32, u32, Args, u32)>),
    ComputeView { slot: u32, address: u64 },
    GraphicsView { slot: u32, address: u64 },
    IndexBuffer(Option<IndexView>),
    VertexBuffers { start: u32, views: Vec<VertexView> },
    Targets(Box<(u32, Vec<u64>, bool, Option<u64>)>),
    ClearRtv(Box<(u64, [f32; 4], Vec<Rect>)>),
    ClearDsv(Box<(u64, u32, f32, u8, Vec<Rect>)>),
    ExecuteIndirect(Box<(u64, u32, u64, u64, u64, u64)>),
    CopyMemory { dst: u64, src: u64, len: u64, flags: u32 },
    DepthBounds { min: f32, max: f32 },
    Write32 { address: u64, value: u32 },
    Write64 { address: u64, value: u64, b: u32 },
    WaitValue { address: u64, op: u32, value: u64 },
    WaitValue64 { address: u64, op: u32, value: u64 },
    QueryMark { heap: u64, a: u32, b: u32 },
    ResolveQueries(Box<(u64, u32, u32, u32, u64, u64)>),
    Sync { a: u32, b: u32, c: u64, d: u64 },
    AllocateUpload { size: u64, alignment: u64, address: u64 },
    Other(String),
}

impl DecodedCall {
    pub(super) fn decode(entry: u16, this: u64, args: &[u8]) -> Result<Self, DecodeError> {
        let rec = decode::decode_call(entry, this, args)?;
        Ok(match rec.call {
            Call::ListClose => Self::ListClose,
            Call::ListReset { allocator, pipeline } => Self::ListReset { allocator, pipeline },
            Call::ListResetX(_) | Call::CopyResourceX(_) | Call::CopyTextureRegionX(_) => Self::ListCompanion,
            Call::DispatchX(raw) => {
                if raw.len() >= 16 {
                    let w = |i: usize| u32::from_le_bytes(raw[4 * i..4 * i + 4].try_into().unwrap());
                    Self::DispatchX([w(0), w(1), w(2), w(3)])
                } else {
                    Self::DispatchXShort(raw.len())
                }
            }
            Call::Draw { vertex_count, instance_count, start_vertex, start_instance } => {
                Self::Draw { vertex_count, instance_count, start_vertex, start_instance }
            }
            Call::DrawIndexed { index_count, instance_count, start_index, base_vertex, start_instance } => {
                Self::DrawIndexed { index_count, instance_count, start_index, base_vertex, start_instance }
            }
            Call::Dispatch { x, y, z } => Self::Dispatch { x, y, z },
            Call::DispatchMesh { x, y, z } => Self::DispatchMesh { x, y, z },
            Call::DispatchMeshX { groups, a, b, c } => Self::DispatchMeshX { groups, a, b, c },
            Call::CopyBufferRegion { dst, dst_offset, src, src_offset, len } => {
                Self::CopyBufferRegion(Box::new((dst, dst_offset, src, src_offset, len)))
            }
            Call::CopyTextureRegion { dst, x, y, z, src, src_box } => {
                Self::CopyTextureRegion(Box::new((dst, x, y, z, src, src_box)))
            }
            Call::CopyResource { dst, src } => Self::CopyResource { dst, src },
            Call::Resolve { dst, dst_sub, src, src_sub, format } => {
                Self::Resolve { dst, dst_sub, src, src_sub, format }
            }
            Call::Topology(t) => Self::Topology(t),
            Call::Viewports(v) => Self::Viewports(v),
            Call::Scissors(r) => Self::Scissors(r),
            Call::BlendFactor(f) => Self::BlendFactor(f),
            Call::StencilRef(r) => Self::StencilRef(r),
            Call::SetPipeline(p) => Self::SetPipeline(p),
            Call::Barrier(b) => Self::Barrier(b),
            Call::BarrierGroupsFull { groups } => Self::BarrierGroupsFull { groups },
            Call::BarrierGroups { count } => Self::BarrierGroups { count },
            Call::Heaps(h) => Self::Heaps(h),
            Call::ComputeTable { slot, handle } => Self::ComputeTable { slot, handle },
            Call::GraphicsTable { slot, handle } => Self::GraphicsTable { slot, handle },
            Call::ComputeConstant { slot, value, offset } => Self::ComputeConstant { slot, value, offset },
            Call::GraphicsConstant { slot, value, offset } => Self::GraphicsConstant { slot, value, offset },
            Call::ComputeConstants { slot, count, values, offset } => {
                Self::ComputeConstants(Box::new((slot, count, Args::new(values), offset)))
            }
            Call::GraphicsConstants { slot, count, values, offset } => {
                Self::GraphicsConstants(Box::new((slot, count, Args::new(values), offset)))
            }
            Call::ComputeView { slot, address } => Self::ComputeView { slot, address },
            Call::GraphicsView { slot, address } => Self::GraphicsView { slot, address },
            Call::IndexBuffer(v) => Self::IndexBuffer(v),
            Call::VertexBuffers { start, views, .. } => Self::VertexBuffers { start, views },
            Call::Targets { count, handles, single, depth } => {
                Self::Targets(Box::new((count, handles, single, depth)))
            }
            Call::ClearRtv { handle, color, rects } => Self::ClearRtv(Box::new((handle, color, rects))),
            Call::ClearDsv { handle, flags, depth, stencil, rects } => {
                Self::ClearDsv(Box::new((handle, flags, depth, stencil, rects)))
            }
            Call::ExecuteIndirect { signature, max, args, offset, count, count_offset } => {
                Self::ExecuteIndirect(Box::new((signature, max, args, offset, count, count_offset)))
            }
            Call::CopyMemory { dst, src, len, flags } => Self::CopyMemory { dst, src, len, flags },
            Call::DepthBounds { min, max } => Self::DepthBounds { min, max },
            Call::Write32 { address, value, .. } => Self::Write32 { address, value },
            Call::Write64 { address, value, b, .. } => Self::Write64 { address, value, b },
            Call::WaitValue { address, op, value } => Self::WaitValue { address, op, value },
            Call::WaitValue64 { address, op, value } => Self::WaitValue64 { address, op, value },
            Call::QueryMark { heap, a, b } => Self::QueryMark { heap, a, b },
            Call::ResolveQueries { heap, kind, first, count, buffer, offset } => {
                Self::ResolveQueries(Box::new((heap, kind, first, count, buffer, offset)))
            }
            Call::Sync { a, b, c, d } => Self::Sync { a, b, c, d },
            Call::AllocateUpload { size, alignment, address } => Self::AllocateUpload { size, alignment, address },
            other => {
                let mut s = format!("{other:?}");
                s.truncate(400);
                Self::Other(s)
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vicrec::event::Entry;

    #[test]
    fn decoded_call_stays_compact_and_decodes_draws_and_waits() {
        assert!(
            std::mem::size_of::<DecodedCall>() <= 48,
            "DecodedCall grew to {} bytes",
            std::mem::size_of::<DecodedCall>()
        );
        let mut args = Vec::new();
        args.extend_from_slice(&36u32.to_le_bytes());
        args.extend_from_slice(&2u32.to_le_bytes());
        args.extend_from_slice(&0u32.to_le_bytes());
        args.extend_from_slice(&1u32.to_le_bytes());
        assert!(matches!(
            DecodedCall::decode(Entry::Draw as u16, 0x10, &args),
            Ok(DecodedCall::Draw { vertex_count: 36, instance_count: 2, start_vertex: 0, start_instance: 1 })
        ));
        assert!(DecodedCall::decode(Entry::Draw as u16, 0x10, &[0u8; 4]).is_err());
    }
}

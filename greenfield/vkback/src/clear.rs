//! Render target and depth clears: the clear value per view format and clear rectangles, as
//! vkd3d-proton (the D3D12 path hands both to it: victory-gpu list.rs:1369-1470 `clear_rtv`,
//! `clear_dsv` call ClearRenderTargetView / ClearDepthStencilView with the title's rects).

use crate::fmt;
use ash::vk;
use frame::backend::TargetRef;

/// What vkd3d-proton makes of the four floats ClearRenderTargetView takes, for a view of format
/// `fmt` (command.c:15856 `d3d12_command_list_ClearRenderTargetView`): integer formats get the
/// values converted and clamped to the channel's range (NaN and below 0 -> 0; `clamp_float_to_uint32`,
/// `clamp_float_to_sint32`), half floats are clamped to the largest finite value, unorm/snorm get NaN
/// as 0 (`copy_and_clamp_clear_color`). Passing the float bits to an integer image cleared R8_UINT to
/// 0 for 1.0 and to 255 for 0.5 (parity.md rank 9).
pub(crate) fn color_value(fmt: vk::Format, c: [f32; 4]) -> vk::ClearColorValue {
    use vk::Format as F;
    let uint_max = match fmt {
        F::R8_UINT | F::R8G8_UINT | F::R8G8B8A8_UINT => Some(u32::from(u8::MAX)),
        F::R16_UINT | F::R16G16_UINT | F::R16G16B16A16_UINT => Some(u32::from(u16::MAX)),
        F::R32_UINT | F::R32G32_UINT | F::R32G32B32_UINT | F::R32G32B32A32_UINT | F::A2B10G10R10_UINT_PACK32 => Some(u32::MAX),
        _ => None,
    };
    if let Some(max) = uint_max {
        return vk::ClearColorValue { uint32: c.map(|v| to_uint(v, max)) };
    }
    let sint = match fmt {
        F::R8_SINT | F::R8G8_SINT | F::R8G8B8A8_SINT => Some((i32::from(i8::MIN), i32::from(i8::MAX))),
        F::R16_SINT | F::R16G16_SINT | F::R16G16B16A16_SINT => Some((i32::from(i16::MIN), i32::from(i16::MAX))),
        F::R32_SINT | F::R32G32_SINT | F::R32G32B32_SINT | F::R32G32B32A32_SINT => Some((i32::MIN, i32::MAX)),
        _ => None,
    };
    if let Some((min, max)) = sint {
        return vk::ClearColorValue { int32: c.map(|v| to_sint(v, min, max)) };
    }
    let float32 = match fmt {
        F::R16_SFLOAT | F::R16G16_SFLOAT | F::R16G16B16_SFLOAT | F::R16G16B16A16_SFLOAT => c.map(|v| narrow(v, 65504.0, false, false)),
        F::B10G11R11_UFLOAT_PACK32 => [narrow(c[0], 65024.0, true, false), narrow(c[1], 65024.0, true, false), narrow(c[2], 64512.0, true, false), 0.0],
        F::E5B9G9R9_UFLOAT_PACK32 => [narrow(c[0], 511.0 * 128.0, true, true), narrow(c[1], 511.0 * 128.0, true, true), narrow(c[2], 511.0 * 128.0, true, true), 0.0],
        F::R8_UNORM | F::A8_UNORM_KHR | F::R8G8_UNORM | F::R8G8B8A8_UNORM | F::R8G8B8A8_SRGB | F::B8G8R8A8_UNORM | F::B8G8R8A8_SRGB | F::R16_UNORM | F::R16G16_UNORM | F::R16G16B16A16_UNORM | F::R8_SNORM | F::R8G8_SNORM | F::R8G8B8A8_SNORM | F::R16_SNORM | F::R16G16_SNORM | F::R16G16B16A16_SNORM => {
            c.map(|v| if v.is_nan() { 0.0 } else { v })
        }
        _ => c,
    };
    vk::ClearColorValue { float32 }
}

/// command.c:15756 `clamp_float_to_uint32`.
fn to_uint(v: f32, max: u32) -> u32 {
    let v = if v >= 0.0 { v } else { 0.0 };
    if v >= max as f32 { max } else { v as u32 }
}

/// command.c:15769 `clamp_float_to_sint32`.
fn to_sint(v: f32, min: i32, max: i32) -> i32 {
    let v = if v.is_nan() { 0.0 } else { v };
    if v >= max as f32 {
        max
    } else if v <= min as f32 {
        min
    } else {
        v as i32
    }
}

/// command.c `clamp_float_to_narrow_float`.
fn narrow(v: f32, max: f32, ufloat: bool, flush: bool) -> f32 {
    if ufloat && v < 0.0 {
        return 0.0;
    }
    if v.is_nan() {
        return if flush { 0.0 } else { v };
    }
    if v.is_infinite() {
        return if flush { max } else { v };
    }
    let v = v.min(max);
    if ufloat { v } else { v.max(-max) }
}

/// The title's clear rectangles clipped to the subresource (`vk_rect_from_d3d12`, command.c:3510;
/// empty ones dropped). None when there are none or one covers it all (a whole clear,
/// `d3d12_rect_fully_covers_region`, command.c:15652).
pub(crate) fn clip(rects: &[frame::d3d::Rect], extent: vk::Extent2D) -> Option<Vec<vk::Rect2D>> {
    let (w, h) = (extent.width as i32, extent.height as i32);
    if rects.is_empty() || rects.iter().any(|r| r.left <= 0 && r.top <= 0 && r.right >= w && r.bottom >= h) {
        return None;
    }
    Some(
        rects
            .iter()
            .filter_map(|r| {
                let (l, t, rr, b) = (r.left.max(0), r.top.max(0), r.right.min(w), r.bottom.min(h));
                (l < rr && t < b).then(|| vk::Rect2D { offset: vk::Offset2D { x: l, y: t }, extent: vk::Extent2D { width: (rr - l) as u32, height: (b - t) as u32 } })
            })
            .collect(),
    )
}

/// Subresource identity of a deferred whole-surface clear (`PendingClear`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct ClearKey {
    pub(crate) resource: u64,
    pub(crate) mip: u32,
    pub(crate) layer: u32,
    pub(crate) layers: u32,
    pub(crate) extent: vk::Extent2D,
    pub(crate) view_fmt: vk::Format,
}

/// One deferred whole-subresource clear awaiting either `AttachmentLoadOp::CLEAR` on the next
/// matching render pass or an explicit `vkCmdClear*Image` flush (`vkd3d-proton`
/// `libs/vkd3d/command.c:15576-15643` `d3d12_command_list_defer_attachment_clear`).
#[derive(Clone, Copy)]
pub(crate) struct PendingClear {
    pub(crate) key: ClearKey,
    pub(crate) image: vk::Image,
    pub(crate) aspect: vk::ImageAspectFlags,
    pub(crate) color: vk::ClearColorValue,
    pub(crate) depth_stencil: vk::ClearDepthStencilValue,
}

/// Queue of deferred whole-subresource clears for the current command list.
#[derive(Default)]
pub(crate) struct PendingClears {
    entries: Vec<PendingClear>,
}

impl PendingClears {
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// True if any pending clear targets the same resource on a different subresource/format
    /// (`vkd3d-proton` `command.c:15587-15603` flushes earlier subresource clears first).
    pub(crate) fn overlaps_other_subresource(&self, key: ClearKey) -> bool {
        self.entries.iter().any(|c| c.key.resource == key.resource && c.key != key)
    }

    /// Defers a whole-subresource color clear, overwriting any prior pending clear of the exact
    /// same subresource (`vkd3d-proton` `command.c:15605-15614`).
    pub(crate) fn push_color(&mut self, key: ClearKey, image: vk::Image, color: vk::ClearColorValue) {
        if let Some(c) = self.entries.iter_mut().find(|c| c.key == key) {
            c.image = image;
            c.aspect = vk::ImageAspectFlags::COLOR;
            c.color = color;
            return;
        }
        self.entries.push(PendingClear {
            key,
            image,
            aspect: vk::ImageAspectFlags::COLOR,
            color,
            depth_stencil: vk::ClearDepthStencilValue::default(),
        });
    }

    /// Defers a whole-subresource depth/stencil clear, merging aspects independently when the
    /// exact same subresource already has a pending clear (`vkd3d-proton` `command.c:15615-15623`).
    pub(crate) fn push_depth(&mut self, key: ClearKey, image: vk::Image, aspect: vk::ImageAspectFlags, depth_stencil: vk::ClearDepthStencilValue) {
        if let Some(c) = self.entries.iter_mut().find(|c| c.key == key) {
            c.image = image;
            if aspect.contains(vk::ImageAspectFlags::DEPTH) {
                c.depth_stencil.depth = depth_stencil.depth;
                c.aspect |= vk::ImageAspectFlags::DEPTH;
            }
            if aspect.contains(vk::ImageAspectFlags::STENCIL) {
                c.depth_stencil.stencil = depth_stencil.stencil;
                c.aspect |= vk::ImageAspectFlags::STENCIL;
            }
            return;
        }
        self.entries.push(PendingClear {
            key,
            image,
            aspect,
            color: vk::ClearColorValue::default(),
            depth_stencil,
        });
    }

    /// Consumes a pending color clear for a render-pass attachment only when the pass's render
    /// area and layer count match the cleared subresource exactly (`vkd3d-proton`
    /// `command.c:5621-5638`).
    pub(crate) fn take_color_for(&mut self, key: ClearKey, render_area: vk::Extent2D, pass_layers: u32) -> Option<vk::ClearColorValue> {
        if key.extent != render_area || key.layers != pass_layers {
            return None;
        }
        let idx = self.entries.iter().position(|c| c.key == key && c.aspect == vk::ImageAspectFlags::COLOR)?;
        Some(self.entries.swap_remove(idx).color)
    }

    /// Consumes a pending depth/stencil clear for a render-pass attachment only when the pass's
    /// render area, layer count, and available stencil attachment cover every pending aspect
    /// (`vkd3d-proton` `command.c:5621-5670`).
    pub(crate) fn take_depth_for(
        &mut self,
        key: ClearKey,
        render_area: vk::Extent2D,
        pass_layers: u32,
        has_stencil: bool,
    ) -> Option<(vk::ImageAspectFlags, vk::ClearDepthStencilValue)> {
        if key.extent != render_area || key.layers != pass_layers {
            return None;
        }
        let idx = self.entries.iter().position(|c| {
            c.key == key
                && c.aspect.intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
                && (has_stencil || !c.aspect.contains(vk::ImageAspectFlags::STENCIL))
        })?;
        let c = self.entries.swap_remove(idx);
        Some((c.aspect, c.depth_stencil))
    }

    /// Drains all pending clears for `resource` in submission order.
    pub(crate) fn drain_for(&mut self, resource: u64) -> Vec<PendingClear> {
        let mut out = Vec::new();
        let mut keep = Vec::with_capacity(self.entries.len());
        for c in self.entries.drain(..) {
            if c.key.resource == resource {
                out.push(c);
            } else {
                keep.push(c);
            }
        }
        self.entries = keep;
        out
    }

    /// Drains all pending clears in submission order.
    pub(crate) fn drain_all(&mut self) -> Vec<PendingClear> {
        std::mem::take(&mut self.entries)
    }

    /// Drops any pending clears for a destroyed resource.
    pub(crate) fn discard_for(&mut self, resource: u64) {
        self.entries.retain(|c| c.key.resource != resource);
    }
}

impl crate::VulkanBackend {
    /// Emits a list of drained deferred clears as `vkCmdClearColorImage` /
    /// `vkCmdClearDepthStencilImage` outside any render pass.
    fn emit_pending_clears(&mut self, cb: vk::CommandBuffer, clears: Vec<PendingClear>) -> bool {
        if clears.is_empty() {
            return false;
        }
        self.end_pass(cb);
        for c in clears {
            let range = vk::ImageSubresourceRange::default()
                .aspect_mask(c.aspect)
                .base_mip_level(c.key.mip)
                .level_count(1)
                .base_array_layer(c.key.layer)
                .layer_count(c.key.layers);
            if c.aspect.contains(vk::ImageAspectFlags::COLOR) {
                // SAFETY: `cb` is recording outside any render pass, `c.image` is a live color
                // image in `GENERAL` layout, and `range` was validated by `target_sub`.
                unsafe { self.vk.cmd_clear_color_image(cb, c.image, vk::ImageLayout::GENERAL, &c.color, &[range]) };
            } else if !c.aspect.is_empty() {
                // SAFETY: `cb` is recording outside any render pass, `c.image` is a live
                // depth/stencil image in `GENERAL` layout, and `c.aspect` matches its format.
                unsafe { self.vk.cmd_clear_depth_stencil_image(cb, c.image, vk::ImageLayout::GENERAL, &c.depth_stencil, &[range]) };
            }
            self.att_written.insert(c.key.resource);
        }
        self.since.0 |= vk::PipelineStageFlags2::ALL_TRANSFER;
        self.since.1 |= vk::AccessFlags2::TRANSFER_WRITE;
        true
    }

    /// Flushes all pending deferred clears into `cb`. Returns true if any clear was emitted.
    pub(crate) fn flush_pending_clears(&mut self, cb: vk::CommandBuffer) -> bool {
        if self.pending_clears.is_empty() {
            return false;
        }
        let clears = self.pending_clears.drain_all();
        self.emit_pending_clears(cb, clears)
    }

    /// Flushes any pending deferred clears on `resource` into `cb`. Returns true if any ran.
    pub(crate) fn flush_pending_clears_for(&mut self, cb: vk::CommandBuffer, resource: u64) -> bool {
        if self.pending_clears.is_empty() {
            return false;
        }
        let clears = self.pending_clears.drain_for(resource);
        self.emit_pending_clears(cb, clears)
    }

    /// Orders freshly flushed `vkCmdClear*Image` writes before subsequent graphics reads/writes.
    fn clear_to_gfx_barrier(&mut self, cb: vk::CommandBuffer) {
        let b = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_GRAPHICS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
        // SAFETY: `cb` is recording outside any render pass and `b` is a valid memory barrier.
        unsafe { self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&b)) };
        self.sync_stats.barriers += 1;
    }

    /// Coalesces matching pending clears into `AttachmentLoadOp::CLEAR` on the attachments of the
    /// render pass about to begin, and flushes any remaining unconsumed pending clears with a
    /// transfer-to-graphics barrier before `vkCmdBeginRendering` (`vkd3d-proton`
    /// `command.c:5617-5670` and `5807-5884`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_pending_clears(
        &mut self,
        cb: vk::CommandBuffer,
        ext: vk::Extent2D,
        pass_layers: u32,
        color_targets: &[Option<TargetRef>],
        colors: &mut [vk::RenderingAttachmentInfo],
        depth_att: &mut Option<vk::RenderingAttachmentInfo>,
        stencil_att: &mut Option<vk::RenderingAttachmentInfo>,
    ) {
        if self.pending_clears.is_empty() {
            return;
        }
        for (target, att) in color_targets.iter().zip(colors.iter_mut()) {
            let Some(t) = target else { continue };
            let Ok((_, view_fmt, mip, layer, layers, t_ext, _)) = self.target_sub(t) else { continue };
            let key = ClearKey { resource: t.resource, mip, layer, layers, extent: t_ext, view_fmt };
            if let Some(color) = self.pending_clears.take_color_for(key, ext, pass_layers) {
                att.load_op = vk::AttachmentLoadOp::CLEAR;
                att.clear_value = vk::ClearValue { color };
            }
        }
        if let Some(t) = self.rec.depth_target
            && let Ok((_, view_fmt, mip, layer, layers, t_ext, _)) = self.target_sub(&t)
        {
            let key = ClearKey { resource: t.resource, mip, layer, layers, extent: t_ext, view_fmt };
            if let Some((aspect, ds)) = self.pending_clears.take_depth_for(key, ext, pass_layers, stencil_att.is_some()) {
                if aspect.contains(vk::ImageAspectFlags::DEPTH)
                    && let Some(d) = depth_att.as_mut()
                {
                    d.load_op = vk::AttachmentLoadOp::CLEAR;
                    d.clear_value = vk::ClearValue { depth_stencil: ds };
                }
                if aspect.contains(vk::ImageAspectFlags::STENCIL)
                    && let Some(s) = stencil_att.as_mut()
                {
                    s.load_op = vk::AttachmentLoadOp::CLEAR;
                    s.clear_value = vk::ClearValue { depth_stencil: ds };
                }
            }
        }
        if self.flush_pending_clears(cb) {
            self.clear_to_gfx_barrier(cb);
        }
    }

    /// Applies any coalesced pending clears (flushing the rest with a barrier) and begins the
    /// dynamic rendering pass for `draw_call_inner`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn begin_render_pass(
        &mut self,
        cb: vk::CommandBuffer,
        ext: vk::Extent2D,
        att_layers: u32,
        keep: bool,
        has_stencil: bool,
        color_targets: &[Option<TargetRef>],
        colors: &mut [vk::RenderingAttachmentInfo],
        mut depth_att: Option<vk::RenderingAttachmentInfo>,
    ) {
        let pass_layers = if att_layers == u32::MAX { 1 } else { att_layers };
        let mut stencil_att = depth_att.filter(|_| has_stencil);
        self.apply_pending_clears(cb, ext, pass_layers, color_targets, colors, &mut depth_att, &mut stencil_att);
        let mut ri = vk::RenderingInfo::default()
            .render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent: ext })
            .layer_count(pass_layers)
            .color_attachments(colors);
        if let Some(d) = depth_att.as_ref() {
            ri = ri.depth_attachment(d);
        }
        if let Some(s) = stencil_att.as_ref() {
            ri = ri.stencil_attachment(s);
        }
        // SAFETY: `cb` is recording outside any render pass and every attachment view in `ri` is
        // live in `GENERAL` layout with extent >= `ext` and layer count >= `pass_layers`.
        unsafe {
            if self.qstats {
                self.vk.cmd_reset_query_pool(cb, self.qpool, 0, 1);
            }
            self.vk.cmd_begin_rendering(cb, &ri);
        }
        self.prof_render_pass(ext);
        if keep {
            self.pass_open = Some((self.rec.targets.clone(), self.rec.depth_target, ext));
        }
    }

    /// ClearRenderTargetView.
    pub(crate) fn clear_color(&mut self, t: TargetRef, color: [f32; 4], rects: &[frame::d3d::Rect]) {
        let Some(cb) = self.cb else { return };
        self.clear_att = Some(t.resource);
        let cb = self.pre_op(cb, "op: clear");
        if !self.touched.contains(&t.resource) {
            self.touched.push(t.resource);
        }
        let Some(img) = self.images.get(&t.resource) else {
            self.fail("clear of a target without image", || format!("{:#x}", t.resource));
            return;
        };
        let (image, dim) = (img.image, img.desc.dimension);
        // The view's subresources only, as ClearRenderTargetView clears them (3D: the image's
        // own layer count is 1, so the whole mip); the value as the view's format takes it.
        let sub = self.target_sub(&t);
        let (mip, layer, layers) = match sub {
            Ok((_, _, m, l, n, ..)) if dim != 4 => (m, l, n),
            Ok((_, _, m, ..)) => (m, 0, 1),
            Err(_) => (0, 0, 1),
        };
        let view_fmt = sub.as_ref().map_or(vk::Format::UNDEFINED, |s| s.1);
        // The value as vkd3d-proton converts it for the view's format. `clear_convert` off
        // (VKB_CLEAR_CONVERT=0) passes the float bits as before, for A/B runs.
        let c = if self.clear_convert { color_value(view_fmt, color) } else { vk::ClearColorValue { float32: color } };
        if let Some(r) = sub.as_ref().ok().and_then(|s| clip(rects, s.5)) {
            if self.flush_pending_clears_for(cb, t.resource) {
                self.clear_to_gfx_barrier(cb);
            }
            if self.clear_rects(cb, &t, vk::ImageAspectFlags::COLOR, vk::ClearValue { color: c }, &r, false) {
                self.dirty = true;
                self.sync_op(|| format!("clear rtv rects {:#x}", t.resource));
                return;
            }
        } else if self.batch
            && !self.qstats
            && self.precise
            && dim != 4
            && let Ok((_, _, _, _, _, extent, _)) = sub
        {
            let key = ClearKey { resource: t.resource, mip, layer, layers, extent, view_fmt };
            let flushed = if self.pending_clears.overlaps_other_subresource(key) {
                self.flush_pending_clears_for(cb, t.resource)
            } else {
                false
            };
            self.pending_clears.push_color(key, image, c);
            if !flushed {
                self.att_written.remove(&t.resource);
            }
            self.dirty = true;
            return;
        }
        self.flush_pending_clears_for(cb, t.resource);
        let range = vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).base_mip_level(mip).level_count(1).base_array_layer(layer).layer_count(layers);
        // SAFETY: `cb` is recording outside any render pass and `image` is a valid color image in `GENERAL` layout.
        unsafe { self.vk.cmd_clear_color_image(cb, image, vk::ImageLayout::GENERAL, &c, &[range]) };
        self.dirty = true;
        self.sync_op(|| format!("clear rtv {:#x}", t.resource));
    }
    /// ClearDepthStencilView (flags: 1 depth, 2 stencil).
    pub(crate) fn clear_depth(&mut self, t: TargetRef, flags: u32, depth: f32, stencil: u8, rects: &[frame::d3d::Rect]) {
        self.depth_written(t.resource, [flags & 1 != 0, flags & 2 != 0]);
        let Some(cb) = self.cb else { return };
        self.clear_att = Some(t.resource);
        let cb = self.pre_op(cb, "op: clear");
        if !self.touched.contains(&t.resource) {
            self.touched.push(t.resource);
        }
        let Some(img) = self.images.get(&t.resource) else {
            self.fail("clear of a target without image", || format!("{:#x}", t.resource));
            return;
        };
        let (image, dim, stencil_fmt) = (img.image, img.desc.dimension, fmt::has_stencil(img.fmt));
        let mut aspect = vk::ImageAspectFlags::empty();
        if flags & 1 != 0 {
            aspect |= vk::ImageAspectFlags::DEPTH;
        }
        if flags & 2 != 0 && stencil_fmt {
            aspect |= vk::ImageAspectFlags::STENCIL;
        }
        let sub = self.target_sub(&t);
        let (mip, layer, layers) = sub.as_ref().map_or((0, 0, 1), |&(_, _, m, l, n, ..)| (m, l, n));
        let c = vk::ClearDepthStencilValue { depth, stencil: u32::from(stencil) };
        if let Some(r) = sub.as_ref().ok().and_then(|s| clip(rects, s.5)) {
            if self.flush_pending_clears_for(cb, t.resource) {
                self.clear_to_gfx_barrier(cb);
            }
            if self.clear_rects(cb, &t, aspect, vk::ClearValue { depth_stencil: c }, &r, stencil_fmt) {
                self.dirty = true;
                self.sync_op(|| format!("clear dsv rects {:#x}", t.resource));
                return;
            }
        } else if self.batch
            && !self.qstats
            && self.precise
            && dim != 4
            && !aspect.is_empty()
            && let Ok((_, view_fmt, _, _, _, extent, _)) = sub
        {
            let key = ClearKey { resource: t.resource, mip, layer, layers, extent, view_fmt };
            let flushed = if self.pending_clears.overlaps_other_subresource(key) {
                self.flush_pending_clears_for(cb, t.resource)
            } else {
                false
            };
            self.pending_clears.push_depth(key, image, aspect, c);
            if !flushed {
                self.att_written.remove(&t.resource);
            }
            self.dirty = true;
            return;
        }
        self.flush_pending_clears_for(cb, t.resource);
        let range = vk::ImageSubresourceRange::default().aspect_mask(aspect).base_mip_level(mip).level_count(1).base_array_layer(layer).layer_count(layers);
        // SAFETY: `cb` is recording outside any render pass and `image` is a valid depth/stencil image in `GENERAL` layout.
        unsafe { self.vk.cmd_clear_depth_stencil_image(cb, image, vk::ImageLayout::GENERAL, &c, &[range]) };
        self.dirty = true;
        self.sync_op(|| format!("clear dsv {:#x}", t.resource));
    }

    /// Clears `rects` of target `t` (its view's subresource, every layer of it) with
    /// vkCmdClearAttachments in a render pass of its own, as vkd3d-proton's clears of part of an
    /// image (`d3d12_command_list_clear_attachment_inline`, command.c:3606). Whether it could.
    pub(crate) fn clear_rects(&mut self, cb: vk::CommandBuffer, t: &frame::backend::TargetRef, aspect: vk::ImageAspectFlags, value: vk::ClearValue, rects: &[vk::Rect2D], stencil_too: bool) -> bool {
        let (view, ext, layers) = match self.attach_view(t) {
            Ok(v) => v,
            Err(e) => {
                self.fail("clear rects: no attachment view (whole clear instead)", || e);
                return false;
            }
        };
        if rects.is_empty() {
            self.fail("clear rects: all outside the subresource (nothing cleared)", || format!("{:#x}", t.resource));
            return true;
        }
        self.note("clear rects: part of a target cleared (vkCmdClearAttachments)", || format!("{:#x} {} rects, first {:?}, extent {}x{}", t.resource, rects.len(), rects[0], ext.width, ext.height));
        let layers = if layers == u32::MAX { 1 } else { layers.max(1) };
        self.end_pass(cb);
        let att = vk::RenderingAttachmentInfo::default().image_view(view).image_layout(vk::ImageLayout::GENERAL).load_op(vk::AttachmentLoadOp::LOAD).store_op(vk::AttachmentStoreOp::STORE);
        let colors = [att];
        let mut ri = vk::RenderingInfo::default().render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent: ext }).layer_count(layers);
        if aspect.contains(vk::ImageAspectFlags::COLOR) {
            ri = ri.color_attachments(&colors);
        } else {
            ri = ri.depth_attachment(&colors[0]);
            if stencil_too {
                ri = ri.stencil_attachment(&colors[0]);
            }
        }
        let clear = [vk::ClearAttachment { aspect_mask: aspect, color_attachment: 0, clear_value: value }];
        let cr: Vec<vk::ClearRect> = rects.iter().map(|&rect| vk::ClearRect { rect, base_array_layer: 0, layer_count: layers }).collect();
        unsafe {
            self.vk.cmd_begin_rendering(cb, &ri);
            self.vk.cmd_clear_attachments(cb, &clear, &cr);
            self.vk.cmd_end_rendering(cb);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use frame::d3d::Rect;

    #[test]
    fn integer_targets_get_converted_values() {
        let v = color_value(vk::Format::R8_UINT, [1.0, 0.5, 300.0, f32::NAN]);
        assert_eq!(unsafe { v.uint32 }, [1, 0, 255, 0]);
        let v = color_value(vk::Format::R32_UINT, [4_000_000_000.0, -1.0, 7.9, 1e20]);
        assert_eq!(unsafe { v.uint32 }, [4_000_000_000, 0, 7, u32::MAX]);
        let v = color_value(vk::Format::R16G16_SINT, [-40000.0, 40000.0, -3.7, f32::NAN]);
        assert_eq!(unsafe { v.int32 }, [-32768, 32767, -3, 0]);
    }

    #[test]
    fn float_targets_are_clamped_as_vkd3d_does() {
        let v = color_value(vk::Format::R16G16B16A16_SFLOAT, [1e6, -1e6, 0.25, f32::INFINITY]);
        assert_eq!(unsafe { v.float32 }, [65504.0, -65504.0, 0.25, f32::INFINITY]);
        let v = color_value(vk::Format::B10G11R11_UFLOAT_PACK32, [-1.0, 1e6, 1e6, 1.0]);
        assert_eq!(unsafe { v.float32 }, [0.0, 65024.0, 64512.0, 0.0]);
        let v = color_value(vk::Format::R8G8B8A8_UNORM, [f32::NAN, 0.5, 2.0, 1.0]);
        assert_eq!(unsafe { v.float32 }, [0.0, 0.5, 2.0, 1.0]);
        let v = color_value(vk::Format::R32_SFLOAT, [3.5, 0.0, 0.0, 1.0]);
        assert_eq!(unsafe { v.float32 }, [3.5, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn rects_are_clipped_and_a_full_one_clears_all() {
        let ext = vk::Extent2D { width: 100, height: 50 };
        assert!(clip(&[], ext).is_none());
        assert!(clip(&[Rect { left: -5, top: 0, right: 200, bottom: 50 }], ext).is_none());
        let r = clip(&[Rect { left: 10, top: -3, right: 120, bottom: 20 }, Rect { left: 30, top: 30, right: 30, bottom: 40 }], ext).unwrap();
        assert_eq!(r, vec![vk::Rect2D { offset: vk::Offset2D { x: 10, y: 0 }, extent: vk::Extent2D { width: 90, height: 20 } }]);
    }

    #[test]
    fn pending_color_clear_coalesces_only_on_exact_match_and_is_bit_exact() {
        let mut pc = PendingClears::default();
        let ext = vk::Extent2D { width: 1920, height: 1080 };
        let key = ClearKey { resource: 0x10, mip: 0, layer: 0, layers: 2, extent: ext, view_fmt: vk::Format::R32G32B32A32_UINT };
        let val = color_value(vk::Format::R32G32B32A32_UINT, [4_000_000_000.0, 0.0, 7.0, 1e20]);
        pc.push_color(key, vk::Image::null(), val);

        // Smaller render area or mismatched layer count must NOT coalesce.
        assert!(pc.take_color_for(key, vk::Extent2D { width: 1280, height: 720 }, 2).is_none());
        assert!(pc.take_color_for(key, ext, 1).is_none());
        // Different format or mip must NOT coalesce.
        let other_fmt = ClearKey { view_fmt: vk::Format::R32G32B32A32_SINT, ..key };
        assert!(pc.take_color_for(other_fmt, ext, 2).is_none());
        let other_mip = ClearKey { mip: 1, ..key };
        assert!(pc.take_color_for(other_mip, ext, 2).is_none());
        assert!(!pc.is_empty());

        // Exact match consumes the entry and preserves uint32 bits exactly.
        let taken = pc.take_color_for(key, ext, 2).expect("exact match coalesces");
        assert_eq!(unsafe { taken.uint32 }, [4_000_000_000, 0, 7, u32::MAX]);
        assert!(pc.is_empty());
    }

    #[test]
    fn pending_depth_and_stencil_clears_merge_and_preserve_independent_aspects() {
        let mut pc = PendingClears::default();
        let ext = vk::Extent2D { width: 2560, height: 1440 };
        let key = ClearKey { resource: 0x20, mip: 0, layer: 0, layers: 1, extent: ext, view_fmt: vk::Format::D32_SFLOAT_S8_UINT };

        // Depth-only clear must leave stencil untouched.
        pc.push_depth(key, vk::Image::null(), vk::ImageAspectFlags::DEPTH, vk::ClearDepthStencilValue { depth: 0.25, stencil: 0x99 });
        let (aspect, ds) = pc.take_depth_for(key, ext, 1, true).expect("depth-only coalesces");
        assert_eq!(aspect, vk::ImageAspectFlags::DEPTH);
        assert_eq!(ds.depth.to_bits(), 0.25f32.to_bits());

        // Sequential depth then stencil clears on the same subresource merge bit-exact values.
        pc.push_depth(key, vk::Image::null(), vk::ImageAspectFlags::DEPTH, vk::ClearDepthStencilValue { depth: 0.0, stencil: 0x11 });
        pc.push_depth(key, vk::Image::null(), vk::ImageAspectFlags::STENCIL, vk::ClearDepthStencilValue { depth: 1.0, stencil: 0xAB });
        // Without a stencil attachment, a pending stencil clear must not be silently consumed.
        assert!(pc.take_depth_for(key, ext, 1, false).is_none());
        let (aspect, ds) = pc.take_depth_for(key, ext, 1, true).expect("merged depth+stencil coalesces");
        assert_eq!(aspect, vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL);
        assert_eq!(ds.depth.to_bits(), 0.0f32.to_bits());
        assert_eq!(ds.stencil, 0xAB);
        assert!(pc.is_empty());
    }

    #[test]
    fn pending_clears_detect_subresource_overlap_and_overwrite_same_subresource() {
        let mut pc = PendingClears::default();
        let ext0 = vk::Extent2D { width: 512, height: 512 };
        let ext1 = vk::Extent2D { width: 256, height: 256 };
        let k0 = ClearKey { resource: 0x30, mip: 0, layer: 0, layers: 1, extent: ext0, view_fmt: vk::Format::R16G16B16A16_SFLOAT };
        let k1 = ClearKey { resource: 0x30, mip: 1, layer: 0, layers: 1, extent: ext1, view_fmt: vk::Format::R16G16B16A16_SFLOAT };

        pc.push_color(k0, vk::Image::null(), vk::ClearColorValue { float32: [1.0, 2.0, 3.0, 4.0] });
        assert!(!pc.overlaps_other_subresource(k0));
        assert!(pc.overlaps_other_subresource(k1));

        // Repeated clear on same subresource keeps the latest value.
        pc.push_color(k0, vk::Image::null(), vk::ClearColorValue { float32: [5.0, 6.0, 7.0, 8.0] });
        let drained = pc.drain_for(0x30);
        assert_eq!(drained.len(), 1);
        assert_eq!(unsafe { drained[0].color.float32 }, [5.0, 6.0, 7.0, 8.0]);
        assert!(pc.is_empty());
    }
}

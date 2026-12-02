//! Making an image for a texture (`make_image`: a placed or object texture, its memory, its first fill) and the
//! indexes `destroy_object` uses to let one go. Moved out of lib.rs unchanged (AGENTS.md rule 4, image-create).

use crate::*;

/// The early returns of `make_linear_in_place`, in counter order. A device limit and a choice of ours
/// both show up here; the names say what happened, not who is to blame (TASKS "count the reasons").
pub(crate) const LINEAR_SKIP_REASONS: [&str; 18] = [
    "not 2D", "render target", "MSAA", "array", "mips", "format unmapped", "depth or BC format",
    "no texture info", "source not title memory", "info tiling/mips/layers", "title bytes short",
    "no umem memory", "format features", "external query", "layout or memory", "create image failed",
    "bind failed", "barrier failed",
];

/// Linear textures bound in place (`made`) and why the other attempts took a copying image instead: one counter
/// per early return of `make_linear_in_place`, counted per attempt (the same texture can be attempted more than
/// once), shown with the tiling counts (rule 32).
#[derive(Default)]
pub(crate) struct InPlace {
    pub(crate) made: u64,
    pub(crate) skips: [u64; LINEAR_SKIP_REASONS.len()],
}

/// Maximum retired streaming images held in [`ImgPool`] for immediate reuse.
const MAX_POOL_IMAGES: usize = 128;
/// Maximum total arena bytes held in [`ImgPool`] (32 MiB; drained immediately on memory pressure).
const MAX_POOL_BYTES: u64 = 32 << 20;
/// Largest single image kept in [`ImgPool`] (8 MiB; bigger images return to the arena at once).
const MAX_ENTRY_BYTES: u64 = 8 << 20;

/// Exact Vulkan creation key + heap placement of a reusable arena-backed streaming texture image.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct ImgReuseKey {
    pub(crate) ty: vk::ImageType,
    pub(crate) fmt: vk::Format,
    pub(crate) extent: vk::Extent3D,
    pub(crate) mips: u32,
    pub(crate) layers: u32,
    pub(crate) samples: u32,
    pub(crate) usage: vk::ImageUsageFlags,
    pub(crate) flags: vk::ImageCreateFlags,
    pub(crate) gtt: bool,
}

/// Bounded pool of retired, GPU-idle, arena-backed streaming `vk::Image` handles (already in
/// `GENERAL` layout with all old views destroyed) keyed by [`ImgReuseKey`].
#[derive(Default)]
pub(crate) struct ImgPool {
    by_key: fx::FxMap<ImgReuseKey, Vec<(Img, u64)>>,
    order: std::collections::VecDeque<(ImgReuseKey, vk::Image, u64)>,
    count: usize,
    bytes: u64,
}

impl ImgPool {
    /// Parks a retired arena-backed image for reuse and returns any images that must be destroyed
    /// immediately (either the entry itself if it exceeds `MAX_ENTRY_BYTES`, or oldest entries
    /// evicted to stay within `MAX_POOL_IMAGES` / `MAX_POOL_BYTES`).
    pub(crate) fn push(&mut self, key: ImgReuseKey, img: Img, bytes: u64) -> Vec<Img> {
        if bytes > MAX_ENTRY_BYTES {
            return vec![img];
        }
        let mut evicted = Vec::new();
        while (self.count >= MAX_POOL_IMAGES || self.bytes + bytes > MAX_POOL_BYTES)
            && let Some((old_key, old_handle, old_bytes)) = self.order.pop_front()
        {
            if let Some(bucket) = self.by_key.get_mut(&old_key)
                && let Some(pos) = bucket.iter().position(|(i, _)| i.image == old_handle)
            {
                let (old_img, _) = bucket.remove(pos);
                if bucket.is_empty() {
                    self.by_key.remove(&old_key);
                }
                self.count -= 1;
                self.bytes -= old_bytes;
                evicted.push(old_img);
            }
        }
        self.by_key.entry(key).or_default().push((img, bytes));
        self.order.push_back((key, img.image, bytes));
        self.count += 1;
        self.bytes += bytes;
        evicted
    }

    /// Takes a pooled image matching `key` exactly (LIFO for cache warmth).
    pub(crate) fn take(&mut self, key: &ImgReuseKey) -> Option<Img> {
        let bucket = self.by_key.get_mut(key)?;
        let (img, bytes) = bucket.pop()?;
        if bucket.is_empty() {
            self.by_key.remove(key);
        }
        self.count -= 1;
        self.bytes -= bytes;
        // Lazily drop stale `order` entries only if `order` grows past 2x `count` + 64.
        if self.order.len() > self.count * 2 + 64 {
            let live: fx::FxSet<vk::Image> = self.by_key.values().flat_map(|v| v.iter().map(|(i, _)| i.image)).collect();
            self.order.retain(|(_, h, _)| live.contains(h));
        }
        Some(img)
    }

    /// Drains pooled images matching `gtt_filter` (`None` = all heaps, `Some(true)` = GTT only,
    /// `Some(false)` = VRAM only).
    pub(crate) fn drain(&mut self, gtt_filter: Option<bool>) -> Vec<Img> {
        let mut out = Vec::new();
        match gtt_filter {
            None => {
                for (_, bucket) in self.by_key.drain() {
                    out.extend(bucket.into_iter().map(|(i, _)| i));
                }
                self.order.clear();
                self.count = 0;
                self.bytes = 0;
            }
            Some(want_gtt) => {
                let keys: Vec<ImgReuseKey> = self.by_key.keys().copied().filter(|k| k.gtt == want_gtt).collect();
                for k in keys {
                    if let Some(bucket) = self.by_key.remove(&k) {
                        for (img, bytes) in bucket {
                            self.count -= 1;
                            self.bytes -= bytes;
                            out.push(img);
                        }
                    }
                }
                self.order.retain(|(k, _, _)| k.gtt != want_gtt);
            }
        }
        out
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.count == 0
    }
}

/// Per-device immutable format-properties caches + bounded retired-image reuse pool.
#[derive(Default)]
pub(crate) struct ImgCache {
    fmt_props: fx::FxMap<vk::Format, vk::FormatProperties>,
    linear_ext_ok: fx::FxMap<(vk::Format, bool), bool>,
    live_keys: fx::FxMap<vk::Image, ImgReuseKey>,
    pool: ImgPool,
}

impl VulkanBackend {
    /// Cached `vkGetPhysicalDeviceFormatProperties` for `fmt` (immutable for the physical device).
    pub(crate) fn format_props(&mut self, fmt: vk::Format) -> vk::FormatProperties {
        if let Some(&p) = self.img_cache.fmt_props.get(&fmt) {
            return p;
        }
        // SAFETY: `self.d.phys` is a live physical device on `self.d.instance`.
        let p = unsafe { self.d.instance.get_physical_device_format_properties(self.d.phys, fmt) };
        self.img_cache.fmt_props.insert(fmt, p);
        p
    }

    /// Destroys one GPU-idle `Img`, freeing its device memory / arena slice and updating `life`.
    fn destroy_idle_image(&mut self, i: Img) {
        // SAFETY: the caller guarantees no in-flight GPU work references `i.image` or `i.mem`.
        unsafe {
            self.d.dev.destroy_image(i.image, None);
            self.d.dev.free_memory(i.mem, None);
        }
        if let Some(p) = self.arena_of.remove(&i.image) {
            self.arena.free(p);
        }
        self.life.image_freed(i.image);
    }

    /// Finishes retired entries whose timeline serial has passed: destroys views and either parks
    /// reusable arena-backed streaming textures in `img_cache.pool` or destroys them immediately.
    pub(crate) fn retire_passed_images(&mut self, passed: Vec<(u64, Vec<vk::ImageView>, Option<Img>)>) {
        for (_, views, img) in passed {
            for v in views {
                // SAFETY: timeline serial passed, so no in-flight GPU work reads `v`.
                unsafe { self.d.dev.destroy_image_view(v, None) };
            }
            if let Some(i) = img {
                let key = self.img_cache.live_keys.remove(&i.image);
                if self.live
                    && let Some(key) = key
                    && i.mem == vk::DeviceMemory::null()
                    && let Some(&(_, _, bytes)) = self.arena_of.get(&i.image)
                {
                    let evicted = self.img_cache.pool.push(key, i, bytes);
                    for old in evicted {
                        self.destroy_idle_image(old);
                    }
                } else {
                    self.destroy_idle_image(i);
                }
            }
        }
    }

    /// Drains pooled retired images (`gtt`: `None` = all heaps, `Some(true)` = GTT, `Some(false)` = VRAM)
    /// and returns their arena slices immediately.
    pub(crate) fn drain_img_pool(&mut self, gtt: Option<bool>) {
        if self.img_cache.pool.is_empty() {
            return;
        }
        let drained = self.img_cache.pool.drain(gtt);
        for i in drained {
            self.destroy_idle_image(i);
        }
    }

    pub(crate) fn make_image(&mut self, desc: &ResourceDesc, id: u64, key: Option<frame::texture::TexKey>) -> Result<Img, String> {
        // Past the VRAM line, a texture filled from title memory goes to GTT (`texture_place`, srclife.rs); taken here
        // so no other image takes it.
        let gtt_wanted = std::mem::take(&mut self.life.next_in_gtt);
        if let Some(k) = key.filter(|_| self.live) {
            let t0 = crate::tick::Tick::now();
            let made = self.make_linear_in_place(desc, k)?;
            self.pf("img:  linear in place (try)", t0);
            if let Some(img) = made {
                self.tex_in_place.made += 1; self.arena.made(img.image, self.serial);
                return Ok(img);
            }
        }
        let depth_cap = desc.flags & 2 != 0;
        let (fmt, bpp) = fmt::dxgi(desc.format, depth_cap).ok_or_else(|| format!("DXGI format {} unmapped", desc.format))?;
        let is_depth = fmt::is_depth(fmt);
        let (ty, extent, layers) = match desc.dimension {
            2 => (vk::ImageType::TYPE_1D, vk::Extent3D { width: desc.width as u32, height: 1, depth: 1 }, u32::from(desc.depth_or_array)),
            3 => (vk::ImageType::TYPE_2D, vk::Extent3D { width: desc.width as u32, height: desc.height, depth: 1 }, u32::from(desc.depth_or_array)),
            4 => (vk::ImageType::TYPE_3D, vk::Extent3D { width: desc.width as u32, height: desc.height, depth: u32::from(desc.depth_or_array) }, 1),
            _ => return Err("not a texture".into()),
        };
        let mut mips = desc.mip_levels();
        if desc.mips == 0 {
            // Counted: MipLevels 0 used to make one level here while the fill counted the chain.
            self.note("texture with MipLevels 0 (full chain)", || format!("{}x{} fmt {} -> {mips} levels", desc.width, desc.height, desc.format));
        }
        let (mut extent, mut base) = (extent, 0);
        // A placed texture read from a level other than 0: only the levels from there on.
        if let (true, Some(k @ frame::texture::TexKey::Placed { .. }), Some(&first)) = (self.live && desc.flags & 7 == 0, key, self.held_from.get(&id)) {
            base = self.tex.as_mut().and_then(|p| p(&k)).map_or(0, |(info, _)| info.base_level(first)).min(mips - 1);
            if base > 0 {
                extent = vk::Extent3D { width: (extent.width >> base).max(1), height: (extent.height >> base).max(1), depth: 1 };
                mips -= base;
                self.base_images += 1;
            }
        }
        let tp = crate::tick::Tick::now();
        let props = self.format_props(fmt).optimal_tiling_features;
        self.pf("img:   of which format properties (vkGetPhysicalDeviceFormatProperties)", tp);
        let mut usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
        let extended = self.storage_needs_extended_usage(desc, fmt, props);
        if props.contains(vk::FormatFeatureFlags::STORAGE_IMAGE) || extended {
            usage |= vk::ImageUsageFlags::STORAGE;
        }
        self.census_target(desc, fmt, is_depth || props.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT));
        if is_depth {
            usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
        } else if props.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT) {
            usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
        }
        let mut flags = vk::ImageCreateFlags::MUTABLE_FORMAT;
        if extended {
            flags |= vk::ImageCreateFlags::EXTENDED_USAGE;
        }
        if ty == vk::ImageType::TYPE_2D && layers % 6 == 0 && extent.width == extent.height {
            flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
        }
        if ty == vk::ImageType::TYPE_3D {
            flags |= vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE;
        }
        let samples = desc.samples.max(1);
        let reuse_key = (self.live && desc.flags & 7 == 0 && !is_depth).then_some(ImgReuseKey {
            ty,
            fmt,
            extent,
            mips,
            layers,
            samples,
            usage,
            flags,
            gtt: gtt_wanted,
        });
        if let Some(rk) = reuse_key
            && let Some(mut img) = self.img_cache.pool.take(&rk)
        {
            self.img_cache.live_keys.insert(img.image, rk);
            img.desc = *desc;
            img.base = base;
            self.arena.made(img.image, self.serial);
            self.pf_count("img:  reused from pool (count only)");
            let t0 = crate::tick::Tick::now();
            self.upload(id, &img, key)?;
            self.pf("img:  upload (provider, fill prepare, record)", t0);
            if !self.tex_filled(id) {
                if crate::fmt::is_bc(fmt) {
                    self.clear_compressed(img.image, desc, mips, layers)?;
                } else {
                    let image = img.image;
                    let range = vk::ImageSubresourceRange::default().aspect_mask(aspect_of(fmt, true)).level_count(vk::REMAINING_MIP_LEVELS).layer_count(vk::REMAINING_ARRAY_LAYERS);
                    let clear_color = vk::ClearColorValue::default();
                    self.record_setup(|d, cb| {
                        // SAFETY: `image` is already in `GENERAL` layout and `cb` is recording setup work.
                        unsafe { d.dev.cmd_clear_color_image(cb, image, vk::ImageLayout::GENERAL, &clear_color, &[range]) };
                    })?;
                }
            }
            return Ok(img);
        }
        let ci = vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(ty)
            .format(fmt)
            .extent(extent)
            .mip_levels(mips)
            .array_layers(layers)
            .samples(vk::SampleCountFlags::from_raw(samples))
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        unsafe {
            let t0 = crate::tick::Tick::now();
            let image = self.d.dev.create_image(&ci, None).map_err(|e| format!("create_image {desc:?}: {e}"))?;
            self.pf("img:   of which vkCreateImage", t0);
            let tq = crate::tick::Tick::now();
            let req = self.d.dev.get_image_memory_requirements(image);
            self.pf("img:   of which vkGetImageMemoryRequirements", tq);
            let tq = crate::tick::Tick::now();
            // Live: from a block (one allocation per 256 MiB, not per image); its memory is null in
            // the Img and goes back to the arena with the image.
            let gtt = gtt_wanted.then(|| self.gtt_memory_type(req.memory_type_bits)).flatten();
            let ty = gtt.or_else(|| self.d.find_mem(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL));
            let sub = if self.live { ty.and_then(|ty| self.arena_memory(image, ty, req)) } else { None };
            let mem = match sub {
                Some((m, off, piece)) => {
                    let tb = crate::tick::Tick::now();
                    self.d.dev.bind_image_memory(image, m, off).map_err(|e| e.to_string())?;
                    self.pf("img:    of which vkBindImageMemory", tb);
                    self.arena_of.insert(image, piece);
                    if gtt.is_some() {
                        self.life.in_gtt(image, req.size);
                    }
                    if let Some(rk) = reuse_key {
                        let actual_rk = ImgReuseKey { gtt: gtt.is_some(), ..rk };
                        self.img_cache.live_keys.insert(image, actual_rk);
                    }
                    vk::DeviceMemory::null()
                }
                None => {
                    let mem = self.own_memory(req, image)?;
                    self.d.dev.bind_image_memory(image, mem, 0).map_err(|e| e.to_string())?;
                    mem
                }
            };
            self.pf("img:   of which arena/own memory + vkBindImageMemory", tq);
            self.pf("img:  vkCreateImage + memory (arena or own)", t0);
            let aspect = aspect_of(fmt, false);
            let range = vk::ImageSubresourceRange::default().aspect_mask(aspect_of(fmt, true)).level_count(vk::REMAINING_MIP_LEVELS).layer_count(vk::REMAINING_ARRAY_LAYERS);
            let clear_color = vk::ClearColorValue::default();
            let clear_depth = vk::ClearDepthStencilValue { depth: 0.0, stencil: 0 };
            // Live: the clear only for images no fill covers (a filled texture is all overwritten).
            let live = self.live;
            self.record_setup(|d, cb| {
                let b = vk::ImageMemoryBarrier::default()
                    .image(image)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .dst_access_mask(vk::AccessFlags::MEMORY_WRITE)
                    .subresource_range(range);
                d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &[b]);
                if !live && !crate::fmt::is_bc(fmt) {
                    if is_depth {
                        d.dev.cmd_clear_depth_stencil_image(cb, image, vk::ImageLayout::GENERAL, &clear_depth, &[range]);
                    } else {
                        d.dev.cmd_clear_color_image(cb, image, vk::ImageLayout::GENERAL, &clear_color, &[range]);
                    }
                }
            })?;
            if !live && crate::fmt::is_bc(fmt) { self.clear_compressed(image, desc, mips, layers)?; }
            let _ = aspect;
            let img = Img { image, mem, desc: *desc, fmt, bpp, layers, mips, depth: is_depth, base };
            let t0 = crate::tick::Tick::now();
            self.upload(id, &img, key)?;
            self.pf("img:  upload (provider, fill prepare, record)", t0);
            if live && !self.tex_filled(id) {
                if crate::fmt::is_bc(fmt) {
                    self.clear_compressed(image, desc, mips, layers)?;
                } else {
                    self.record_setup(|d, cb| {
                        if is_depth {
                            d.dev.cmd_clear_depth_stencil_image(cb, image, vk::ImageLayout::GENERAL, &clear_depth, &[range]);
                        } else {
                            d.dev.cmd_clear_color_image(cb, image, vk::ImageLayout::GENERAL, &clear_color, &[range]);
                        }
                    })?;
                }
            }
            Ok(img)
        }
    }

    /// Live: a linear console texture as a linear-tiling image bound over its own title memory
    /// (umem): no fill, no refresh, the title's writes are the image's, and shaders' writes through
    /// unordered views are the title's (one memory, as on the console: the ocean's linear maps the
    /// CPU reads for buoyancy, texback.rs). Only where the layouts agree: 2D, one mip and layer, not
    /// block compressed, not a render target or depth, the driver's row pitch equal to the console's
    /// (256-byte rows), the memory type and alignment fitting. `None`: made the usual way (filled).
    pub(crate) fn make_linear_in_place(&mut self, desc: &ResourceDesc, k: frame::texture::TexKey) -> Result<Option<Img>, String> {
        const TARGET: u32 = 1 | 2;
        const UNORDERED: u32 = 4;
        if desc.dimension != 3 { self.tex_in_place.skips[0] += 1; return Ok(None); }
        if desc.flags & TARGET != 0 { self.tex_in_place.skips[1] += 1; return Ok(None); }
        if desc.samples > 1 { self.tex_in_place.skips[2] += 1; return Ok(None); }
        if desc.depth_or_array > 1 { self.tex_in_place.skips[3] += 1; return Ok(None); }
        if desc.mip_levels() > 1 { self.tex_in_place.skips[4] += 1; return Ok(None); }
        let uav = desc.flags & UNORDERED != 0;
        let Some((fmt, bpp)) = fmt::dxgi(desc.format, false) else { self.tex_in_place.skips[5] += 1; return Ok(None) };
        if fmt::is_depth(fmt) || fmt::is_bc(fmt) {
            self.tex_in_place.skips[6] += 1;
            return Ok(None);
        }
        let Some(info) = self.tex.as_mut().and_then(|p| p(&k)).map(|(i, _)| i) else { self.tex_in_place.skips[7] += 1; return Ok(None) };
        let frame::texture::Source::TitleMemory { address, tiled_bytes } = info.source else { self.tex_in_place.skips[8] += 1; return Ok(None) };
        if info.tiling != frame::texture::Tiling::Linear || info.mips != 1 || info.layers != 1 {
            self.tex_in_place.skips[9] += 1;
            return Ok(None);
        }
        let (w, h) = (desc.width as u32, desc.height.max(1));
        let pitch = (u64::from(w) * u64::from(bpp)).next_multiple_of(256);
        if tiled_bytes < pitch * u64::from(h) {
            self.tex_in_place.skips[10] += 1;
            return Ok(None);
        }
        let Some((mem, off, remaining, ty)) = self.tm.as_ref().and_then(|t| t.m.memory_of(address as usize)) else { self.tex_in_place.skips[11] += 1; return Ok(None) };
        let feats = self.format_props(fmt).linear_tiling_features;
        if !feats.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE) || (uav && !feats.contains(vk::FormatFeatureFlags::STORAGE_IMAGE)) {
            self.tex_in_place.skips[12] += 1;
            return Ok(None);
        }
        // Unordered views store to it; ClearUnorderedAccessView clears it as a transfer. A host.bin
        // footprint copies into it too, so the destination usage is not conditional on `uav`.
        let usage = if uav { vk::ImageUsageFlags::STORAGE } else { vk::ImageUsageFlags::empty() };
        let img_usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST | usage;
        // The title's memory is exported (umem::EXPORT, an opaque fd), so the image declares that
        // handle type (VUID-vkBindImageMemory-memory-02728) and the driver must support it for this
        // image (VUID-VkExportMemoryAllocateInfo-handleTypes-09860). RADV supports it for every linear
        // 2D colour format checked; where a driver does not, the usual (copying) image is made.
        let ext_ok = if let Some(&cached) = self.img_cache.linear_ext_ok.get(&(fmt, uav)) {
            cached
        } else {
            let mut ext_info = vk::PhysicalDeviceExternalImageFormatInfo::default().handle_type(umem::EXPORT);
            let fmt_info = vk::PhysicalDeviceImageFormatInfo2::default()
                .format(fmt)
                .ty(vk::ImageType::TYPE_2D)
                .tiling(vk::ImageTiling::LINEAR)
                .usage(img_usage)
                .flags(vk::ImageCreateFlags::MUTABLE_FORMAT)
                .push_next(&mut ext_info);
            let mut ext_props = vk::ExternalImageFormatProperties::default();
            let mut props = vk::ImageFormatProperties2::default().push_next(&mut ext_props);
            // SAFETY: `self.d.phys` is a live physical device and `fmt_info`/`props` are valid structs.
            let ok = unsafe { self.d.instance.get_physical_device_image_format_properties2(self.d.phys, &fmt_info, &mut props) }.is_ok()
                && ext_props.external_memory_properties.compatible_handle_types.contains(umem::EXPORT);
            self.img_cache.linear_ext_ok.insert((fmt, uav), ok);
            ok
        };
        if !ext_ok {
            self.tex_in_place.skips[13] += 1;
            self.note("linear texture not in place: the driver offers no image of the exported handle type", || format!("{w}x{h} fmt {fmt:?}"));
            return Ok(None);
        }
        let mut ext_mem = vk::ExternalMemoryImageCreateInfo::default().handle_types(umem::EXPORT);
        let ci = vk::ImageCreateInfo::default()
            .flags(vk::ImageCreateFlags::MUTABLE_FORMAT)
            .image_type(vk::ImageType::TYPE_2D)
            .format(fmt)
            .extent(vk::Extent3D { width: w, height: h, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::LINEAR)
            .usage(img_usage)
            // An image with external handle types starts UNDEFINED (VUID-VkImageCreateInfo-pNext-01443).
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut ext_mem);
        unsafe {
            let Ok(image) = self.d.dev.create_image(&ci, None) else { self.tex_in_place.skips[15] += 1; return Ok(None) };
            let layout = self.d.dev.get_image_subresource_layout(image, vk::ImageSubresource { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, array_layer: 0 });
            let req = self.d.dev.get_image_memory_requirements(image);
            let fits = layout.offset == 0 && layout.row_pitch == pitch && req.memory_type_bits & (1 << ty) != 0 && off % req.alignment.max(1) == 0 && req.size <= remaining;
            if !fits {
                self.tex_in_place.skips[14] += 1;
                self.note("linear texture not in place (layout or memory does not fit)", || format!("{w}x{h} fmt {} pitch {pitch} driver {} off {off:#x} align {:#x} size {}/{remaining}", desc.format, layout.row_pitch, req.alignment, req.size));
                self.d.dev.destroy_image(image, None);
                return Ok(None);
            }
            if self.d.dev.bind_image_memory(image, mem, off).is_err() {
                self.tex_in_place.skips[16] += 1;
                self.d.dev.destroy_image(image, None);
                return Ok(None);
            }
            // The contents are the title's, written outside this image: acquired from the external
            // queue family in GENERAL, the layout linear data is in (a transition from UNDEFINED would
            // leave them undefined). No metadata on a linear image, so the driver does no work.
            let family = self.d.family;
            let barrier = self.record_setup(|d, cb| {
                let b = vk::ImageMemoryBarrier::default()
                    .image(image)
                    .old_layout(vk::ImageLayout::GENERAL)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
                    .dst_queue_family_index(family)
                    .dst_access_mask(vk::AccessFlags::MEMORY_READ)
                    .subresource_range(vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1));
                d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &[b]);
            });
            if let Err(e) = barrier {
                self.tex_in_place.skips[17] += 1;
                return Err(e);
            }
            self.count_tiling(&info);
            // The memory is umem's: never freed with the image (a null memory frees nothing).
            Ok(Some(Img { image, mem: vk::DeviceMemory::null(), desc: *desc, fmt, bpp, layers: 1, mips: 1, depth: false, base: 0 }))
        }
    }

    /// The non-zero early-return counts, for the stats line next to `tiling: linear` (rule 32).
    pub(crate) fn linear_skip_report(&self) -> String {
        LINEAR_SKIP_REASONS.iter().zip(self.tex_in_place.skips).filter(|(_, n)| *n != 0)
            .map(|(name, n)| format!("{name} {n}")).collect::<Vec<_>>().join(", ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    fn dummy_img(raw: u64) -> Img {
        Img {
            image: vk::Image::from_raw(raw),
            mem: vk::DeviceMemory::null(),
            desc: ResourceDesc { dimension: 3, alignment: 0, width: 256, height: 256, depth_or_array: 1, mips: 1, format: 87, samples: 1, quality: 0, layout: 0, flags: 0 },
            fmt: vk::Format::B8G8R8A8_UNORM,
            bpp: 4,
            layers: 1,
            mips: 1,
            depth: false,
            base: 0,
        }
    }

    fn key(width: u32, gtt: bool) -> ImgReuseKey {
        ImgReuseKey {
            ty: vk::ImageType::TYPE_2D,
            fmt: vk::Format::B8G8R8A8_UNORM,
            extent: vk::Extent3D { width, height: 256, depth: 1 },
            mips: 1,
            layers: 1,
            samples: 1,
            usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            flags: vk::ImageCreateFlags::MUTABLE_FORMAT,
            gtt,
        }
    }

    #[test]
    fn img_pool_reuses_exact_key_respects_caps_and_drains_by_heap() {
        let mut pool = ImgPool::default();
        let k_vram = key(256, false);
        let k_gtt = key(256, true);
        let k_other = key(512, false);

        // Oversized entry (> MAX_ENTRY_BYTES) is returned immediately without pooling.
        let big = pool.push(k_vram, dummy_img(1), MAX_ENTRY_BYTES + 1);
        assert_eq!(big.len(), 1);
        assert!(pool.is_empty());

        // Exact key matches LIFO; different heap or extent does not match.
        assert!(pool.push(k_vram, dummy_img(10), 256 << 10).is_empty());
        assert!(pool.push(k_vram, dummy_img(11), 256 << 10).is_empty());
        assert!(pool.push(k_gtt, dummy_img(20), 256 << 10).is_empty());
        assert!(pool.take(&k_other).is_none());
        assert_eq!(pool.take(&k_vram).unwrap().image.as_raw(), 11);
        assert_eq!(pool.take(&k_gtt).unwrap().image.as_raw(), 20);
        assert!(pool.take(&k_gtt).is_none());

        // Byte cap evicts oldest entries FIFO so pooled bytes never exceed MAX_POOL_BYTES.
        let mut evicted_total = 0;
        for i in 0..8u64 {
            evicted_total += pool.push(k_vram, dummy_img(100 + i), 6 << 20).len();
        }
        assert!(evicted_total > 0);
        assert!(pool.bytes <= MAX_POOL_BYTES);
        assert!(pool.count <= MAX_POOL_IMAGES);

        // Heap-selective drain frees only the requested heap.
        assert!(pool.push(k_gtt, dummy_img(200), 1 << 20).is_empty());
        let gtt_drained = pool.drain(Some(true));
        assert_eq!(gtt_drained.len(), 1);
        assert_eq!(gtt_drained[0].image.as_raw(), 200);
        assert!(!pool.is_empty());
        assert!(!pool.drain(None).is_empty());
        assert!(pool.is_empty());
    }
}

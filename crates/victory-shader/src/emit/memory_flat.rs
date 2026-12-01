//! Loads of title memory by address that share one view over the title window.
//!
//! [`Lower::memory`] picks a view over the title window by an address's 2 GiB slice (a heap handle
//! with each lane's own index). Console code reads a node's fields with a run of
//! `global_load_dword* v, v[a:a+1], off offset:N` from one register pair; one handle per load gave
//! each its own waterfall loop on RADV (f22a76fc, the frame's costliest ray walker: 376 loops,
//! gpu-time.md "Title memory by address"). Here a run takes one view at its first load's address
//! and reads every load at that byte plus its offset's difference. A lane whose load lies in
//! another slice than the first's takes that load again through its own view, exactly as before,
//! after all loads of the run: fix-ups between the loads would split them into one waterfall each
//! again (probe `<scratch>/gpu3/probe/ba` modes 10 and 11). Every lane reads the same bytes as with
//! one view per load: in the first load's slice, `(lo + off) & MASK` is `(lo + off0) & MASK + (off -
//! off0)`. (Since flatimpl a view reaches 64 KiB past its slice, so the fix-up is all but never
//! taken; it keeps the run exact at a slice's end.)

use super::{Attr, Bin, Lower, V, Why, pred};
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{Inst, Program, Reg};
use crate::native::NativeProgram;
use crate::resource::MEMORY;
use super::super::shader::{FLAT_SLICE_BITS, FLAT_VIEW_BYTES};

/// Bytes each slice view reaches past its 2 GiB slice (`FLAT_VIEW_BYTES` in `emit::shader`).
const OVERHANG: i32 = (FLAT_VIEW_BYTES - (1u64 << FLAT_SLICE_BITS)) as i32;

/// Whether loads by address in `p` may go through the read-only binding of the views over title
/// memory (vkback writes both bindings of every view): the program never stores by address (no `global_store_*` or `global_atomic_*`; a program with a spilled user-data table,
/// the structure builder, also stores through its root views by address).
/// shortcut: a store through a descriptor (a UAV over title memory) followed by a load by address
/// of the same bytes in the same thread could be reordered by the host compiler; the 14 programs
/// that read by address only store results through typed UAVs and counters (gpu-3 census,
/// `<scratch>/gpu3/sh/native`). A census of every by-address program's UAV ranges against what it
/// walks would prove it.
pub(super) fn memory_reads_read_only(native: &NativeProgram, p: &Program) -> bool {
    !crate::spill::is_spilled(native)
        && !p.blocks.iter().flat_map(|b| &b.insts).any(|i| {
            let n = i.name();
            n.starts_with("global_store_") || n.starts_with("global_atomic_")
        })
}

/// Dwords of a `global_load_dword*` or `global_store_dword*`.
fn dwords_suffix(rest: &str) -> Option<u8> {
    match rest {
        "dword" => Some(1),
        "dwordx2" => Some(2),
        "dwordx3" => Some(3),
        "dwordx4" => Some(4),
        _ => None,
    }
}

/// A load by address in the shape a run takes: (address VGPR, offset, dwords, first result VGPR).
fn plain_load(inst: &Inst) -> Option<(u8, i32, u8, u8)> {
    let Fields::Flat {
        dst: Some(Operand::Vector { reg: dst, .. }),
        addr: Some(Operand::Vector { reg: addr, .. }),
        saddr,
        offset,
        lds: false,
        ..
    } = &inst.fields
    else {
        return None;
    };
    if !matches!(saddr, None | Some(Operand::Scalar { code: NULL, .. })) {
        return None;
    }
    Some((*addr, i32::from(*offset), dwords_suffix(inst.name().strip_prefix("global_load_")?)?, *dst))
}

/// A store by address in the shape a run takes: (address VGPR, offset, dwords, first data VGPR).
fn plain_store(inst: &Inst) -> Option<(u8, i32, u8, u8)> {
    let Fields::Flat {
        addr: Some(Operand::Vector { reg: addr, .. }),
        data: Some(Operand::Vector { reg: dreg, .. }),
        saddr,
        offset,
        lds: false,
        ..
    } = &inst.fields
    else {
        return None;
    };
    if !matches!(saddr, None | Some(Operand::Scalar { code: NULL, .. })) {
        return None;
    }
    Some((*addr, i32::from(*offset), dwords_suffix(inst.name().strip_prefix("global_store_")?)?, *dreg))
}

/// Pure non-memory, non-control-flow instruction safe to skip when grouping flat loads or stores.
fn is_pure_alu(name: &str) -> bool {
    if name == "s_nop" || name.starts_with("s_waitcnt") {
        return true;
    }
    if name.starts_with("v_") {
        return true;
    }
    if name.starts_with("s_") {
        return !(name.starts_with("s_load")
            || name.starts_with("s_buffer_load")
            || name.starts_with("s_store")
            || name.starts_with("s_buffer_store")
            || name.starts_with("s_atomic")
            || name.starts_with("s_buffer_atomic")
            || name.starts_with("s_branch")
            || name.starts_with("s_cbranch")
            || name.starts_with("s_setpc")
            || name.starts_with("s_swappc")
            || name.starts_with("s_call")
            || name.starts_with("s_barrier")
            || name.starts_with("s_sendmsg")
            || name.starts_with("s_endpgm")
            || name.starts_with("s_trap")
            || name.starts_with("s_sethalt")
            || name.starts_with("s_dcache")
            || name.starts_with("s_gl1")
            || name.starts_with("s_kill"));
    }
    false
}

/// Instruction that never writes memory, synchronizes, or alters control flow, so a later
/// `global_load_*` from an already-computed SSA address pair may safely hoist above it.
fn is_load_hoist_safe(name: &str) -> bool {
    is_pure_alu(name)
        || name.starts_with("s_load_")
        || name.starts_with("s_buffer_load_")
        || name.starts_with("global_load_")
        || name.starts_with("buffer_load_")
        || name.starts_with("tbuffer_load_")
        || name.starts_with("flat_load_")
        || name.starts_with("scratch_load_")
        || name.starts_with("ds_read")
        || name.starts_with("image_load")
        || name.starts_with("image_sample")
        || name.starts_with("image_gather")
        || name.starts_with("image_get_")
}

impl<'a> Lower<'a> {
    /// The loads by address that share the view of the one at `(b, i)`: it and any later
    /// `global_load_*` in the same block (within [`OVERHANG`] of the run's minimum offset) that
    /// read the same SSA address register pair, under the same guard, outside whole-wave sections,
    /// with only non-memory-writing instructions in between.
    pub(super) fn flat_load_run(&self, b: usize, i: usize) -> Vec<usize> {
        let insts = &self.x.p.blocks[b].insts;
        let address = |inst: &Inst| {
            let (reg, off, n, dst) = plain_load(inst)?;
            Some(((inst.read(Reg::V(reg))?, inst.read(Reg::V(reg + 1))?), off, n, dst))
        };
        let Some((first, off0, n0, _)) = address(&insts[i]) else {
            return vec![i];
        };
        let guard = self.x.st.guards[b][i];
        let sections = self.sections.get(&b);
        let mut run = vec![i];
        let mut min_off = off0;
        let mut max_end = off0.saturating_add(4 * i32::from(n0));
        // SSA values defined by skipped intervening instructions: when `guard.is_some()`, a
        // hoisted load's guarded `write` reads its old destination VGPR (`inst.read`), which must
        // already be lowered before `i`.
        let mut intervening_defs = Vec::new();
        for (j, inst) in insts.iter().enumerate().skip(i + 1) {
            if sections.is_some_and(|s| s.contains_key(&j)) {
                break;
            }
            if !self.flat_done.contains(&(b, j))
                && let Some((addr, off, n, dst)) = address(inst)
                && addr == first
                && self.scalar.get(&(b, j)).is_some_and(|a| a.param == MEMORY)
                && self.x.st.guards[b][j] == guard
            {
                let new_min = min_off.min(off);
                let new_max = max_end.max(off.saturating_add(4 * i32::from(n)));
                let fits = new_max.saturating_sub(new_min) <= OVERHANG;
                let guarded_ok = guard.is_none()
                    || (0..n).all(|k| {
                        inst.read(Reg::V(dst + k))
                            .is_none_or(|v| !intervening_defs.contains(&v))
                    });
                if fits && guarded_ok {
                    min_off = new_min;
                    max_end = new_max;
                    run.push(j);
                    continue;
                }
            }
            if !is_load_hoist_safe(inst.name()) {
                break;
            }
            if guard.is_some() {
                for &(_, val) in &inst.writes {
                    intervening_defs.push(val);
                }
            }
        }
        run
    }

    /// The stores by address that share the view of the one at `(b, i)`: `global_store_*` in the
    /// same block (only pure ALU / `s_nop` / `s_waitcnt` between them, whose defs do not feed a
    /// store's data VGPRs) to the same SSA address pair, under the same guard, within [`OVERHANG`].
    pub(super) fn flat_store_run(&self, b: usize, i: usize) -> Vec<usize> {
        let insts = &self.x.p.blocks[b].insts;
        let store_info = |inst: &Inst| {
            let (reg, off, n, dreg) = plain_store(inst)?;
            Some(((inst.read(Reg::V(reg))?, inst.read(Reg::V(reg + 1))?), off, n, dreg))
        };
        let Some((first, off0, n0, _)) = store_info(&insts[i]) else {
            return vec![i];
        };
        let guard = self.x.st.guards[b][i];
        let sections = self.sections.get(&b);
        let mut run = vec![i];
        let mut min_off = off0;
        let mut max_end = off0.saturating_add(4 * i32::from(n0));
        let mut intervening_defs = Vec::new();
        for (j, inst) in insts.iter().enumerate().skip(i + 1) {
            if sections.is_some_and(|s| s.contains_key(&j)) {
                break;
            }
            if !self.flat_done.contains(&(b, j))
                && let Some((addr, off, n, dreg)) = store_info(inst)
                && addr == first
                && self.scalar.get(&(b, j)).is_some_and(|a| a.param == MEMORY)
                && self.x.st.guards[b][j] == guard
            {
                let new_min = min_off.min(off);
                let new_max = max_end.max(off.saturating_add(4 * i32::from(n)));
                let fits = new_max.saturating_sub(new_min) <= OVERHANG;
                let data_ready = (0..n).all(|k| {
                    inst.read(Reg::V(dreg + k))
                        .is_none_or(|v| !intervening_defs.contains(&v))
                });
                if fits && data_ready {
                    min_off = new_min;
                    max_end = new_max;
                    run.push(j);
                    continue;
                }
                // Stop so relative store order is never reordered.
                break;
            }
            if !is_pure_alu(inst.name()) {
                break;
            }
            for &(_, val) in &inst.writes {
                intervening_defs.push(val);
            }
        }
        run
    }

    /// Lowers the run of stores `run` (in block `b`, [`Self::flat_store_run`]) at its first store:
    /// one writable view at `min(offset)`, one guard branch, and each store emitted in order.
    pub(super) fn memory_store_run(&mut self, b: usize, run: &[usize]) -> Result<(), Why> {
        let insts: &'a [Inst] = &self.x.p.blocks[b].insts;
        let first = &insts[run[0]];
        let (areg, ..) = plain_store(first).ok_or("a global store")?;
        let word = |l: &mut Self, k: u8| -> Result<V, Why> {
            let v = first.read(Reg::V(areg + k)).ok_or("a global address")?;
            l.i32_of(v)
        };
        let (lo, hi) = (word(self, 0)?, word(self, 1)?);
        let guard = self.effect_guard(b, run[0])?;
        let mut parts: Vec<(i32, u8, Vec<V>)> = Vec::with_capacity(run.len());
        for &j in run {
            let inst = &insts[j];
            let (_, off, n, _) = plain_store(inst).ok_or("a global store")?;
            let Fields::Flat { data: Some(d), .. } = &inst.fields else {
                return Err("global store data");
            };
            let vals = self.vgprs(inst, d, n)?;
            parts.push((off, n, vals));
        }
        for &j in &run[1..] {
            self.flat_done.insert((b, j));
        }
        let off0 = parts.iter().map(|(o, _, _)| *o).min().unwrap_or(0);
        let (lo0, hi0) = self.address_plus(lo, hi, off0);
        let (h, byte) = self.memory(lo0, hi0, guard, true);
        self.memory_shared += run.len() as u32 - 1;
        let (i32t, void) = (self.s.t.i32, self.s.t.void);
        let (iu, align) = (self.s.m.undef(i32t), self.s.m.i32(4));
        let at = self.begin_guarded(guard);
        for (off, n, vals) in parts {
            let byte_k = match off - off0 {
                0 => byte,
                d => {
                    let k = self.s.m.i32(d as u32);
                    self.s.m.bin(self.cur, Bin::Add, byte, k)
                }
            };
            let mut args = vec![h, byte_k, iu];
            args.extend(&vals);
            args.resize(3 + 4, iu);
            args.push(self.s.m.i8((1u8 << n) - 1));
            args.push(align);
            self.s
                .op(self.cur, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &args);
        }
        self.end_guarded(at, &[]);
        Ok(())
    }

    /// Lowers the run of loads `run` (in block `b`, [`Self::flat_load_run`]) at its first load:
    /// one view ([`Self::memory_loads`]), then each load's results written in order.
    pub(super) fn memory_load_run(&mut self, b: usize, run: &[usize]) -> Result<(), Why> {
        let insts: &'a [Inst] = &self.x.p.blocks[b].insts;
        let first = &insts[run[0]];
        let (areg, ..) = plain_load(first).ok_or("a global load")?;
        let word = |l: &mut Self, k: u8| -> Result<V, Why> {
            let v = first.read(Reg::V(areg + k)).ok_or("a global address")?;
            l.i32_of(v)
        };
        let (lo, hi) = (word(self, 0)?, word(self, 1)?);
        let guard = self.effect_guard(b, run[0])?;
        let parts: Vec<(i32, u8)> = run
            .iter()
            .map(|&j| plain_load(&insts[j]).map(|(_, off, n, _)| (off, n)).ok_or("a global load"))
            .collect::<Result<_, _>>()?;
        for &j in &run[1..] {
            self.flat_done.insert((b, j));
        }
        let words = self.memory_loads(lo, hi, &parts, guard);
        for (&j, words) in run.iter().zip(words) {
            let inst = &insts[j];
            let (.., dst) = plain_load(inst).ok_or("a global load")?;
            for (k, x) in words.into_iter().enumerate() {
                self.write(inst, Reg::V(dst + k as u8), x, guard);
            }
        }
        Ok(())
    }

    /// Loads of `n` dwords each at title address `lo`, `hi` plus `off`, for each `(off, n)` of
    /// `parts`, through one view at the first part's address: every part at that byte plus its
    /// offset's difference, all in one block; then, for each later part, the lanes whose address
    /// lies in another slice than the first part's load it again through their own view (as
    /// [`Self::memory`] per part does). `guard`: the lanes that run, for the past-the-window count.
    /// Goes on in another block.
    pub(super) fn memory_loads(&mut self, lo: V, hi: V, parts: &[(i32, u8)], guard: Option<V>) -> Vec<Vec<V>> {
        let (i32t, res) = (self.s.t.i32, self.s.t.res_ret);
        let (iu, align) = (self.s.m.undef(i32t), self.s.m.i32(4));
        let load = |l: &mut Self, h: V, byte: V, n: u8| -> Vec<V> {
            let c = l.cur;
            let mask = l.s.m.i8((1u8 << n) - 1);
            let r = l.s.op(c, "rawBufferLoad.f32", Attr::ReadOnly, res, 139, &[h, byte, iu, mask, align]);
            (0..n)
                .map(|k| {
                    let x = l.s.m.extract(c, r, u32::from(k));
                    l.as_int(x)
                })
                .collect()
        };
        let off0 = parts.iter().map(|&(o, _)| o).min().unwrap_or(0);
        let (lo0, hi0) = self.address_plus(lo, hi, off0);
        let (h, byte) = self.memory(lo0, hi0, guard, false);
        self.memory_shared += parts.len() as u32 - 1;
        let mut words = Vec::with_capacity(parts.len());
        for &(off, n) in parts {
            let byte = match off - off0 {
                0 => byte,
                d => {
                    let k = self.s.m.i32(d as u32);
                    self.s.m.bin(self.cur, Bin::Add, byte, k)
                }
            };
            words.push(load(self, h, byte, n));
        }
        let needs_fixup = |off: i32, n: u8| match off.checked_sub(off0) {
            Some(d) if d >= 0 => d.saturating_add(4 * i32::from(n)) > OVERHANG,
            _ => true,
        };
        if !parts.iter().any(|&(off, n)| needs_fixup(off, n)) {
            return words;
        }
        let mask = self.s.m.i32((1 << FLAT_SLICE_BITS) - 1);
        let within = self.s.m.bin(self.cur, Bin::And, lo0, mask);
        for (k, &(off, n)) in parts.iter().enumerate() {
            if !needs_fixup(off, n) {
                continue;
            }
            let d = off - off0;
            // Off the anchor's slice + overhang: load through this part's own view.
            let c = self.cur;
            let kd = self.s.m.i32(d as u32);
            let at = self.s.m.bin(c, Bin::Add, within, kd);
            let slice = self.s.m.i32(1 << FLAT_SLICE_BITS);
            let off_page = self.s.m.cmp(c, pred::IUGE, at, slice);
            let fix = self.begin_guarded(Some(off_page));
            let (lo_k, hi_k) = self.address_plus(lo, hi, off);
            let (h_k, byte_k) = self.memory(lo_k, hi_k, guard, false);
            let own = load(self, h_k, byte_k, n);
            let pairs: Vec<(V, V)> = own.into_iter().zip(words[k].iter().copied()).collect();
            words[k] = self.end_guarded(fix, &pairs);
        }
        words
    }
}

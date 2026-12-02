//! Submissions to the queue: the setup job (image init, uploads, texture fills) and the batches
//! `submit` holds back, through the submission thread (`start_submitter`) or, without one, here.
//! Moved out of lib.rs (2026-11-27, streaming agent; rule 4).

use crate::dev::{self, Buf};
use crate::{lat, VulkanBackend, LAT_QUERIES};
use ash::vk;

/// What the submission thread is handed, in queue order.
pub(crate) enum Job {
    /// Command buffers, signalling the timeline at the serial (merged with the batches next to them).
    /// The ticket, when present, is the descriptor helper round these lists read (`descjob`).
    /// Taped command buffers come with the batches that record them (`tape::resolve`).
    Batch(Vec<vk::CommandBuffer>, u64, Option<crate::descjob::Ticket>, Vec<std::sync::Arc<crate::tape::Batch>>),
    /// Queue work of its own, run in order with the batches: the present's blit and
    /// vkQueuePresent (vkd3d-proton's `VKD3D_SUBMISSION_QUEUE_USING_CALLBACK`, `queue_call`).
    Call(Box<dyn FnOnce() + Send>),
}

/// The submission thread's handle (`VulkanBackend::start_submitter`).
pub(crate) struct Submitter {
    pub(crate) tx: std::sync::mpsc::Sender<Job>,
    pub(crate) state: std::sync::Arc<(std::sync::Mutex<SubState>, std::sync::Condvar)>,
    pub(crate) gate: std::sync::Arc<RemapGate>,
}

/// Releases deferred page-mapping remaps (`maporder::release`) as soon as `dev::submit_on` has
/// handed every prior submission (`after_serial`) to the GPU queue, without queuing a `Job::Call`
/// behind presents or forcing extra `vkQueueSubmit` flushes.
pub(crate) struct RemapGate {
    submitted: std::sync::atomic::AtomicU64,
    pending: std::sync::Mutex<RemapPending>,
}

#[derive(Default)]
struct RemapPending {
    list: Vec<(u64, u64)>,
    closed: bool,
}

impl RemapGate {
    pub(crate) fn new(submitted: u64) -> Self {
        Self {
            submitted: std::sync::atomic::AtomicU64::new(submitted),
            pending: std::sync::Mutex::new(RemapPending::default()),
        }
    }

    /// Calls `release(seq)` immediately if `after_serial` was already submitted (or the gate is
    /// closed); otherwise defers it until [`Self::advance`] reaches `after_serial`.
    pub(crate) fn release_or_defer(&self, after_serial: u64, seq: u64, release: impl FnOnce(u64)) {
        use std::sync::atomic::Ordering;
        if self.submitted.load(Ordering::Acquire) >= after_serial {
            release(seq);
            return;
        }
        let mut g = umem::lockwait::lock(&self.pending).unwrap_or_else(|p| p.into_inner());
        if g.closed || self.submitted.load(Ordering::Acquire) >= after_serial {
            drop(g);
            release(seq);
            return;
        }
        g.list.push((after_serial, seq));
    }

    /// Records that `serial` has been submitted (`dev::submit_on` returned and published
    /// `reader_submitted`) and releases every deferred remap with `after_serial <= serial`.
    pub(crate) fn advance(&self, serial: u64, mut release: impl FnMut(u64)) {
        use std::sync::atomic::Ordering;
        let now = self.submitted.fetch_max(serial, Ordering::AcqRel).max(serial);
        let ready: Vec<u64> = {
            let mut g = umem::lockwait::lock(&self.pending).unwrap_or_else(|p| p.into_inner());
            if g.list.is_empty() {
                return;
            }
            let mut due = Vec::new();
            g.list.retain(|&(after, seq)| {
                if after <= now {
                    due.push(seq);
                    false
                } else {
                    true
                }
            });
            due
        };
        for seq in ready {
            release(seq);
        }
    }

    /// Marks the submission thread ended and releases any remaining deferred remaps so shutdown
    /// cannot hang.
    pub(crate) fn close(&self, mut release: impl FnMut(u64)) {
        let rest: Vec<u64> = {
            let mut g = umem::lockwait::lock(&self.pending).unwrap_or_else(|p| p.into_inner());
            g.closed = true;
            g.list.drain(..).map(|(_, seq)| seq).collect()
        };
        for seq in rest {
            release(seq);
        }
    }
}

#[derive(Default)]
pub(crate) struct SubState {
    /// Handed over and not submitted yet.
    pending: usize,
    submits: u64,
    pub(crate) failed: bool,
    /// Calls run and their time on the submission thread (the profile line reads and resets them).
    pub(crate) calls: u64,
    pub(crate) call_time: std::time::Duration,
    /// The thread's own time since the profile line last asked: in `dev::submit_on` (umem's bind
    /// flush and vkQueueSubmit; count: submissions) and waiting for the taped lists' replay
    /// (`tape::resolve`; count: batches). Its wait for the descriptor bytes made aside has its own
    /// label (descjob.rs). What delays a submission after the renderer handed it over (cpu-perf-1:
    /// each of the ~18 a present reaches the GPU 1.5-4 ms after its Execute ended, and the title
    /// waits for some).
    pub(crate) own: [(u64, std::time::Duration); 2],
}

impl VulkanBackend {
    /// Ends the setup command buffer for a submission: (command buffers in submission order, their temporary
    /// buffers). The fills go into the setup buffer, or into a taped command buffer after it, which the
    /// recording threads replay while the renderer goes on. A setup job's texture fills (a detile dispatch and
    /// a buffer-to-image copy each, up to 256) recorded into Vulkan on the renderer at the job's flush cost
    /// 3.2 ms a flush, ~360 ms per 45 s of the boat stream-in and up to 40 ms in one Execute (image-create
    /// r1/r2, `take_setup`), most of it RADV's copy emission; taped, the recording threads replay them as the
    /// lists' commands (VKB_REC_THREADS), the same commands in the same order. It was the A/B switch
    /// `VKB_FILL_TAPE`, removed in the merge (rule 28; image-create ABBA: take_setup 15-16 against 423-460 ms).
    pub(crate) fn take_setup(&mut self) -> Option<(Vec<vk::CommandBuffer>, Vec<Buf>)> {
        let cb = self.setup?;
        let fills = std::mem::take(&mut self.setup_fills);
        self.setup_bytes = 0;
        let mut out = vec![cb];
        if !fills.is_empty() {
            // Taped only where the submission goes through the submission thread, which waits for the
            // replay (`flush_setup`, `submit` hand the tapes over with the batch).
            let taped = self.submitter.is_some() && self.batch && self.vk.taping(true);
            let fcb = if taped { self.vk.store.open() } else { cb };
            // One barrier per phase for all the job's fills: detile dispatches, then copies.
            let q = self.fill_clock_start(fcb);
            self.record_fill_phases_marked(fcb, &fills);
            if let Some(q) = q {
                self.fill_clock_end(fcb, q, fills.len() as u32);
            }
            if taped {
                // The fills after the setup buffer's pieces (its closing barrier orders them: image
                // layouts, clears), and this barrier orders the batch's lists after the fills, as the
                // setup buffer's own closing barrier did when they were recorded into it.
                self.barrier_all(fcb);
                self.vk.end(fcb);
                out.push(fcb);
                self.pf_count("rec:  setup flush: fills taped (count only)");
            }
        }
        self.setup = None;
        self.barrier_all(cb);
        unsafe { self.d.dev.end_command_buffer(cb) }.ok()?;
        Some((out, std::mem::take(&mut self.setup_temps)))
    }

    /// The next timeline serial, for the batch about to be submitted. What is recorded from now on
    /// goes with the serial after it at the latest (`retire_image` and the temps rely on the same),
    /// so umem keeps the memory of a chunk that dies from now on until the timeline passes that
    /// value (`umem::Memory::reader_reserve`): recorded work that reaches a chunk's own memory
    /// (linear textures in place, the t255 copies) may still sit on the submission thread when the
    /// chunk's unbinding flush runs (umem binds.rs, devlost-3).
    pub(crate) fn bump_serial(&mut self) {
        self.serial += 1;
        if let Some(m) = &self.d.keep {
            m.reader_reserve(self.serial + 1);
        }
    }

    /// Live: submits the setup work now (no wait), ordered on the timeline like a batch. With the
    /// submission thread it goes there, behind what it holds, as `submit`'s batches do (vkd3d-proton
    /// sends every submission through its queue's worker, `d3d12_command_queue_submission_worker_main`):
    /// a setup job on the renderer first waited for that thread to drain and then spent ~2.5 ms in
    /// vkQueueSubmit, ~90 times per 5 s while textures stream in (streaming.md, b1).
    pub fn flush_setup(&mut self) {
        let t0 = crate::tick::Tick::now();
        let taken = self.take_setup();
        self.pf("rec:  setup flush: take_setup (fill phases recorded, ended)", t0);
        let Some((cbs, temps)) = taken else { return };
        if self.submitter.is_some() && self.batch {
            self.bump_serial();
            // A taped fill buffer goes to the recording threads now (as `submit`'s lists).
            let tapes = self.vk.take(&cbs, self.serial, self.timeline);
            self.vk.pending.borrow_mut().extend(tapes);
            {
                let mut h = self.held.borrow_mut();
                h.0.extend_from_slice(&cbs);
                h.1 = self.serial;
            }
            let t0 = crate::tick::Tick::now();
            self.flush_held();
            self.pf("rec:  setup flush: flush_held (to the submission thread)", t0);
            self.vk.ledger.submitted(&cbs, self.serial);
            self.inflight.push((self.serial, cbs));
            self.inflight_temps.push((self.serial, temps));
            return;
        }
        let t0 = crate::tick::Tick::now();
        self.flush_held();
        self.drain_submits();
        self.pf("wait: setup flush drains the submission thread", t0);
        self.bump_serial();
        // (Never taped here: `take_setup` tapes only with the submission thread.)
        let t0 = crate::tick::Tick::now();
        let r = self.submit_now(&cbs);
        self.pf("rec: vkQueueSubmit (setup)", t0);
        if let Err(e) = r {
            self.note("setup submit failed (device lost?)", || e.to_string());
            self.lost = true;
            // As in `submit`: no serial the timeline never reaches.
            self.serial -= 1;
            return;
        }
        self.vk.ledger.submitted(&cbs, self.serial);
        self.inflight.push((self.serial, cbs));
        self.inflight_temps.push((self.serial, temps));
    }

    /// Submits `cbs` directly on the renderer thread signalling `(self.timeline, self.serial)`
    /// and advances any submission thread [`RemapGate`] so deferred remaps never stall.
    pub(crate) fn submit_now(&self, cbs: &[vk::CommandBuffer]) -> ash::prelude::VkResult<()> {
        let r = self.d.submit(cbs, Some((self.timeline, self.serial)), vk::Fence::null());
        if let Some(sub) = &self.submitter {
            sub.gate.advance(self.serial, crate::maporder::release);
        }
        r
    }

    /// Releases deferred remap `seq` (`maporder::release`) once every submission recorded so far
    /// has been handed to the GPU queue (`dev::submit_on` returned and published `reader_submitted`):
    /// immediately on the renderer if already submitted, else right after `dev::submit_on` on the
    /// submission thread (never queued behind presents via `queue_call`).
    pub fn release_remap(&self, seq: u64) {
        self.flush_held();
        if let Some(sub) = &self.submitter {
            sub.gate.release_or_defer(self.serial, seq, crate::maporder::release);
        } else {
            crate::maporder::release(seq);
        }
    }

    /// Notes what the command-buffer ledger refused or found out of order (`cbpool.rs`, rule 5).
    pub(crate) fn cb_notes(&mut self) {
        for (kind, detail) in self.vk.ledger.take_bad() {
            self.note(kind, || detail);
        }
        for (kind, n, first) in crate::desccheck::take_notes() {
            self.note(kind, || format!("{first} ({n} so far)"));
        }
    }

    /// Submits what `submit` held back (one submission for all of it).
    pub fn flush_held(&self) {
        // The descriptor bytes made aside go first (`descjob`, victory-gpu `SyncedHeaps::drop`):
        // the submission thread waits for them; without it, the renderer. Writes made after
        // this are collected behind them, whether or not an Execute is under way (a setup flush
        // comes in the middle of one: descjob's order rule).
        let ticket = if self.submitter.is_some() { self.aside_send() } else {
            self.aside_join();
            None
        };
        let (cbs, serial) = {
            let mut h = self.held.borrow_mut();
            if h.0.is_empty() {
                return;
            }
            (std::mem::take(&mut h.0), h.1)
        };
        let mut cbs = cbs;
        let tapes = std::mem::take(&mut *self.vk.pending.borrow_mut());
        let n = cbs.len() as u64;
        if self.lat_pool != vk::QueryPool::null() {
            // GPU start and end of this submission (timestamps in two small command buffers
            // around it), read in `retire`.
            let q = (self.lat_next.get() % (LAT_QUERIES / 2)) * 2;
            self.lat_next.set(self.lat_next.get() + 1);
            unsafe {
                let ta = crate::tick::Tick::now();
                let two = [self.vk.alloc_real().unwrap(), self.vk.alloc_real().unwrap()];
                self.pf("rec:  latency pair allocated and begun", ta);
                self.vk.cmd_reset_query_pool(two[0], self.lat_pool, q, 2);
                self.vk.cmd_write_timestamp2(two[0], vk::PipelineStageFlags2::TOP_OF_PIPE, self.lat_pool, q);
                self.d.dev.end_command_buffer(two[0]).unwrap();
                self.vk.cmd_write_timestamp2(two[1], vk::PipelineStageFlags2::ALL_COMMANDS, self.lat_pool, q + 1);
                self.d.dev.end_command_buffer(two[1]).unwrap();
                self.vk.ledger.submitted(&two, serial);
                cbs.insert(0, two[0]);
                cbs.push(two[1]);
                self.lat_pending.borrow_mut().push((serial, q, [two[0], two[1]]));
            }
        }
        if let Some(sub) = &self.submitter {
            // The submission thread takes it (merging what queues up meanwhile).
            umem::lockwait::lock(&sub.state.0).unwrap_or_else(|p| p.into_inner()).pending += 1;
            if sub.tx.send(Job::Batch(cbs, serial, ticket, tapes)).is_err() {
                self.held_failed.set(true);
            }
            return;
        }
        let t0 = crate::tick::Tick::now();
        crate::tape::resolve(&mut cbs, &tapes);
        let r = self.d.submit(&cbs, Some((self.timeline, serial)), vk::Fence::null());
        self.pf("rec: vkQueueSubmit", t0);
        lat::ev("submit", serial, n);
        umem::bindlog_line(format_args!("submitted {serial}"));
        if r.is_err() {
            self.held_failed.set(true);
        }
    }

    /// Live: submissions go to a thread of their own, as vkd3d-proton's queues have one
    /// (`d3d12_command_queue_submission_worker_main`): a vkQueueSubmit costs about 1.5 ms here,
    /// mostly in the kernel, and off the renderer every Execute's work reaches the GPU at once.
    /// The thread merges what queues up while it is in a submission. Measured against merging on
    /// the renderer and against one submit per Execute: learnings vkback-live-cpu.md (p17, p24,
    /// p25).
    pub fn start_submitter(&mut self) {
        if self.submitter.is_some() {
            return;
        }
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let state: std::sync::Arc<(std::sync::Mutex<SubState>, std::sync::Condvar)> = Default::default();
        let gate = std::sync::Arc::new(RemapGate::new(self.serial));
        let (dev, queue, timeline, st, mem, gate_t) = (self.d.dev.clone(), self.d.queue, self.timeline, state.clone(), self.d.keep.clone(), gate.clone());
        let spawned = std::thread::Builder::new().name("vkback-submit".into()).spawn(move || {
            while let Ok(first) = rx.recv() {
                let mut jobs = vec![first];
                while let Ok(j) = rx.try_recv() {
                    jobs.push(j);
                }
                let n = jobs.len();
                let (mut cbs, mut serial, mut failed, mut submits) = (Vec::<vk::CommandBuffer>::new(), 0u64, false, 0u64);
                let (mut calls, mut call_time) = (0u64, std::time::Duration::ZERO);
                let own = std::cell::Cell::new([(0u64, std::time::Duration::ZERO); 2]);
                let add = |i: usize, t0: std::time::Instant| {
                    let mut o = own.get();
                    o[i] = (o[i].0 + 1, o[i].1 + t0.elapsed());
                    own.set(o);
                };
                // Lists and setup jobs alike: after umem's queued binds, publishing the serial (`dev::submit_on`).
                let mut ticket: Option<crate::descjob::Ticket> = None;
                let mut submit = |cbs: &mut Vec<vk::CommandBuffer>, serial: u64, ticket: &mut Option<crate::descjob::Ticket>| {
                    if cbs.is_empty() {
                        return;
                    }
                    // The descriptor bytes these read, made aside (`descjob`): the latest round is enough.
                    if let Some(t) = ticket.take() {
                        t.wait();
                    }
                    let t0 = std::time::Instant::now();
                    let r = dev::submit_on(&dev, queue, mem.as_deref(), cbs, Some((timeline, serial)), vk::Fence::null());
                    gate_t.advance(serial, crate::maporder::release);
                    add(0, t0);
                    lat::ev("submit", serial, cbs.len() as u64);
                    umem::bindlog_line(format_args!("submitted {serial}"));
                    failed |= r.is_err();
                    submits += 1;
                    cbs.clear();
                };
                for j in jobs {
                    match j {
                        Job::Batch(mut c, s, t, tapes) => {
                            let t0 = std::time::Instant::now();
                            crate::tape::resolve(&mut c, &tapes);
                            add(1, t0);
                            cbs.extend(c);
                            serial = serial.max(s);
                            if t.is_some() {
                                ticket = t;
                            }
                        }
                        // What came before it goes first (one submission), then the call.
                        Job::Call(f) => {
                            submit(&mut cbs, serial, &mut ticket);
                            let t0 = std::time::Instant::now();
                            f();
                            calls += 1;
                            call_time += t0.elapsed();
                        }
                    }
                }
                submit(&mut cbs, serial, &mut ticket);
                let mut g = umem::lockwait::lock(&st.0).unwrap_or_else(|p| p.into_inner());
                g.pending -= n;
                g.submits += submits;
                g.calls += calls;
                g.call_time += call_time;
                for (a, b) in g.own.iter_mut().zip(own.get()) {
                    *a = (a.0 + b.0, a.1 + b.1);
                }
                if failed {
                    g.failed = true;
                }
                st.1.notify_all();
            }
            gate_t.close(crate::maporder::release);
        });
        match spawned {
            Ok(_) => self.submitter = Some(Submitter { tx, state, gate }),
            // Deliberate fallback: submissions stay on the renderer (one per Execute), slower
            // but correct.
            Err(e) => self.note("no submission thread (submits stay on the renderer)", || e.to_string()),
        }
    }

    /// Runs `f` on the queue after everything submitted so far: on the submission thread when there
    /// is one (in order with the batches, without waiting for it), here otherwise. The port of
    /// vkd3d-proton's present (swapchain.c `dxgi_vk_swap_chain_Present` hands
    /// `dxgi_vk_swap_chain_present_callback` to the queue's submission worker with
    /// `d3d12_command_queue_enqueue_callback`, command.c:26432; the worker runs it at
    /// `VKD3D_SUBMISSION_QUEUE_USING_CALLBACK`, command.c:26653): the renderer no longer waits for
    /// the submission thread at every present, nor submits and presents under the queue lock.
    pub fn queue_call(&self, f: Box<dyn FnOnce() + Send>) {
        self.flush_held();
        if let Some(sub) = &self.submitter {
            umem::lockwait::lock(&sub.state.0).unwrap_or_else(|p| p.into_inner()).pending += 1;
            match sub.tx.send(Job::Call(f)) {
                Ok(()) => return,
                Err(std::sync::mpsc::SendError(job)) => {
                    // The thread is gone (it never is while the backend lives): run it here.
                    umem::lockwait::lock(&sub.state.0).unwrap_or_else(|p| p.into_inner()).pending -= 1;
                    if let Job::Call(f) = job {
                        f();
                    }
                    return;
                }
            }
        }
        f();
    }

    /// The submission thread's time since the last ask, as profile entries (label, (seconds,
    /// count)); not the renderer's time: the presents' blit submit and vkQueuePresent
    /// (`queue_call`), and its own by kind (`SubState::own`).
    pub(crate) fn submit_thread_prof(&self, v: &mut Vec<(&'static str, (f64, u64))>) {
        let Some(sub) = &self.submitter else { return };
        let mut g = umem::lockwait::lock(&sub.state.0).unwrap_or_else(|p| p.into_inner());
        let calls = (std::mem::take(&mut g.calls), std::mem::take(&mut g.call_time));
        let [submits, tapes] = std::mem::take(&mut g.own);
        drop(g);
        let labels = ["submit thread: present calls (blit submit, vkQueuePresent)", "submit thread: vkQueueSubmit (with umem's bind flush)", "submit thread: wait for the taped lists' replay"];
        for (k, (n, t)) in labels.into_iter().zip([calls, submits, tapes]) {
            if n > 0 {
                v.push((k, (t.as_secs_f64(), n)));
            }
        }
    }

    /// Waits until the submission thread has submitted everything handed to it (before any
    /// other submission to the queue, which must come after it).
    pub fn drain_submits(&self) {
        if let Some(sub) = &self.submitter {
            let mut g = umem::lockwait::lock(&sub.state.0).unwrap_or_else(|p| p.into_inner());
            while g.pending > 0 {
                g = sub.state.1.wait(g).unwrap_or_else(|p| p.into_inner());
            }
            if g.failed {
                self.held_failed.set(true);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::RemapGate;
    use std::sync::{Arc, Mutex};

    #[test]
    fn remap_gate_releases_immediately_when_already_submitted() {
        let gate = RemapGate::new(5);
        let mut got = Vec::new();
        gate.release_or_defer(0, 10, |s| got.push(s));
        gate.release_or_defer(5, 11, |s| got.push(s));
        assert_eq!(got, vec![10, 11]);
    }

    #[test]
    fn remap_gate_defers_until_serial_advances_and_preserves_order() {
        let gate = RemapGate::new(5);
        let got = Mutex::new(Vec::new());
        let push = |s| got.lock().unwrap().push(s);

        gate.release_or_defer(7, 100, push);
        gate.release_or_defer(6, 101, push);
        gate.release_or_defer(9, 102, push);
        assert!(got.lock().unwrap().is_empty());

        gate.advance(6, push);
        assert_eq!(*got.lock().unwrap(), vec![101]);

        gate.advance(7, push);
        assert_eq!(*got.lock().unwrap(), vec![101, 100]);

        // Closing drains remaining pending remaps and releases any future calls immediately.
        gate.close(push);
        assert_eq!(*got.lock().unwrap(), vec![101, 100, 102]);
        gate.release_or_defer(99, 103, push);
        assert_eq!(*got.lock().unwrap(), vec![101, 100, 102, 103]);
    }

    #[test]
    fn remap_gate_concurrent_release_and_advance_drops_nothing() {
        const N: u64 = 2000;
        let gate = Arc::new(RemapGate::new(0));
        let seen = Arc::new(Mutex::new(Vec::<u64>::with_capacity(N as usize)));

        let g2 = gate.clone();
        let s2 = seen.clone();
        let adv = std::thread::spawn(move || {
            for serial in 1..=N {
                g2.advance(serial, |seq| s2.lock().unwrap().push(seq));
            }
        });

        for seq in 1..=N {
            let s = seen.clone();
            gate.release_or_defer(seq, seq, move |x| s.lock().unwrap().push(x));
        }
        adv.join().unwrap();

        let mut got = seen.lock().unwrap().clone();
        got.sort_unstable();
        assert_eq!(got, (1..=N).collect::<Vec<_>>());
    }
}

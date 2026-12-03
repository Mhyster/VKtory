//! Cutting a list at its value waits into parts (victory-gpu `list::cut`), as indices into the
//! list's recording (`Cut`); moved out of live.rs (rule 4) when the parts stopped copying Recs.

use super::{decoded::DecodedCall, Rec, ValueWait};

/// Whether a call only sets state (replayed ahead of a later part of a cut list, so the part
/// starts with the state the list had there).
fn state_call(c: &DecodedCall) -> bool {
    matches!(
        c,
        DecodedCall::SetPipeline(_)
            | DecodedCall::Heaps { .. }
            | DecodedCall::Topology { .. }
            | DecodedCall::Viewports { .. }
            | DecodedCall::Scissors { .. }
            | DecodedCall::BlendFactor { .. }
            | DecodedCall::StencilRef { .. }
            | DecodedCall::DepthBounds { .. }
            | DecodedCall::Targets { .. }
            | DecodedCall::IndexBuffer { .. }
            | DecodedCall::VertexBuffers { .. }
            | DecodedCall::GraphicsConstant { .. }
            | DecodedCall::GraphicsConstants { .. }
            | DecodedCall::GraphicsTable { .. }
            | DecodedCall::GraphicsView { .. }
            | DecodedCall::ComputeConstant { .. }
            | DecodedCall::ComputeConstants { .. }
            | DecodedCall::ComputeTable { .. }
            | DecodedCall::ComputeView { .. }
    )
}

/// A part of a cut list (`cut_parts`), as indices into the list's recording: the list's reset,
/// the state calls before the part (replayed without their slot reads, done already), the part's
/// calls, the list's close. Indices instead of copies: the copied Recs (args, slots, targets) were
/// a fresh allocation per held part, and their first touches a quarter of the renderer's minor
/// faults in the dip (streaming.md, hand-off 3).
#[derive(Debug, PartialEq)]
pub(super) struct Cut {
    reset: Option<u32>,
    state: Vec<u32>,
    body: Vec<u32>,
    close: Option<u32>,
}

impl Cut {
    /// (index, with its slot reads), in the order the part runs.
    pub(super) fn picks(&self) -> impl Iterator<Item = (usize, bool)> + '_ {
        self.reset.map(|i| (i as usize, true)).into_iter()
            .chain(self.state.iter().map(|&i| (i as usize, false)))
            .chain(self.body.iter().map(|&i| (i as usize, true)))
            .chain(self.close.map(|i| (i as usize, true)))
    }
}

/// victory-gpu `list::cut`: a list cut at its value waits into parts, each with the waits it
/// starts behind. Each part is a list of its own: the list's reset, the state calls before the
/// part (without their slot reads, done already), the part's calls, the list's close. A wait
/// before any work joins the waits of the part it starts. A list without a reset and a close is
/// one part of all its calls.
pub(super) fn cut_parts(calls: &[Rec]) -> Vec<(Vec<ValueWait>, Cut)> {
    let reset = calls.iter().position(|c| matches!(c.call, Ok(DecodedCall::ListReset { .. })));
    let close = calls.iter().rposition(|c| matches!(c.call, Ok(DecodedCall::ListClose)));
    let (Some(reset), Some(close)) = (reset, close) else {
        return whole(calls.len());
    };
    let mut parts = vec![];
    let mut gate: Vec<ValueWait> = vec![];
    let mut state: Vec<u32> = vec![];
    let mut body: Vec<u32> = vec![];
    let mut body_works = false;
    let mut part_state = 0usize;
    let (reset_at, close_at) = (Some(reset as u32), Some(close as u32));
    for i in reset as u32 + 1..close as u32 {
        match &calls[i as usize].call {
            Ok(DecodedCall::WaitValue { address, op, value } | DecodedCall::WaitValue64 { address, op, value }) => {
                let wide = matches!(calls[i as usize].call, Ok(DecodedCall::WaitValue64 { .. }));
                let w = ValueWait { address: *address, op: *op, value: *value, wide };
                if body_works {
                    parts.push((std::mem::take(&mut gate), Cut { reset: reset_at, state: state[..part_state].to_vec(), body: std::mem::take(&mut body), close: close_at }));
                    body_works = false;
                    part_state = state.len();
                }
                gate.push(w);
            }
            Ok(d) => {
                if state_call(d) {
                    state.push(i);
                } else {
                    body_works = true;
                }
                body.push(i);
            }
            Err(_) => body.push(i),
        }
    }
    state.truncate(part_state);
    parts.push((gate, Cut { reset: reset_at, state, body, close: close_at }));
    parts
}

/// A list without a reset or a close: one part of all its calls, in order, with their slot reads
/// (an empty list: one empty part, as before).
fn whole(n: usize) -> Vec<(Vec<ValueWait>, Cut)> {
    vec![(vec![], Cut { reset: None, state: vec![], body: (0..n as u32).collect(), close: None })]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::live::{Args, Rec};
    use vicrec::event::Entry;

    fn rec(e: Entry, args: &[u8]) -> Rec {
        let entry = e as u16;
        let call = DecodedCall::decode(entry, 0, args).map_err(|err| Box::new((err, Args::new(args))));
        Rec { seq: 0, entry, this: 0, call, slots: vec![], targets: vec![] }
    }

    /// A list cut at a value wait: each part runs the reset, the state before it (without its slot
    /// reads), its own calls and the close; the wait itself runs in no part (victory-gpu `list::cut`).
    #[test]
    fn a_wait_cuts_a_list_into_parts_by_index() {
        let draw = [0u8; 16];
        let mut wait = vec![];
        wait.extend_from_slice(&0x1000u64.to_le_bytes());
        wait.extend_from_slice(&1u32.to_le_bytes());
        wait.extend_from_slice(&7u64.to_le_bytes());
        let calls = vec![
            rec(Entry::ListReset, &[0; 16]),
            rec(Entry::SetPipeline, &5u64.to_le_bytes()),
            rec(Entry::Draw, &draw),
            rec(Entry::WaitValue, &wait),
            rec(Entry::SetPipeline, &6u64.to_le_bytes()),
            rec(Entry::Draw, &draw),
            rec(Entry::ListClose, &[]),
        ];
        let parts = cut_parts(&calls);
        assert_eq!(parts.len(), 2);
        assert!(parts[0].0.is_empty());
        assert_eq!(parts[0].1.picks().collect::<Vec<_>>(), vec![(0, true), (1, true), (2, true), (6, true)]);
        assert_eq!(parts[1].0.len(), 1);
        assert_eq!((parts[1].0[0].address, parts[1].0[0].value), (0x1000, 7));
        assert_eq!(parts[1].1.picks().collect::<Vec<_>>(), vec![(0, true), (1, false), (4, true), (5, true), (6, true)]);
        // No reset and close: one part of every call.
        assert_eq!(cut_parts(&calls[1..3])[0].1.picks().collect::<Vec<_>>(), vec![(0, true), (1, true)]);
    }
}

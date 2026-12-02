//! Live: the textures the GPU writes (render target, depth, UAV) by the address of their title memory. A view
//! placed at such an address shows the texture (`alias_at`); the memory report's census (`rtsize.rs`) counts them.

use crate::fx::HashMap;
use std::collections::BTreeMap;

pub(crate) struct Targets {
    /// Live targets at each non-zero address, oldest to newest (so `alias_at` walks newest-first
    /// and removing a transient target restores an earlier live target at the same address).
    at: BTreeMap<u64, Vec<u64>>,
    /// The non-zero addresses in `at` holding each id, so `remove` updates only those entries.
    addrs: HashMap<u64, Vec<u64>>,
    /// The address each id was made at, kept when a later id shares the address in `at` (the census
    /// sizes every GPU-written texture over its own memory, not only the last one at each address).
    own: HashMap<u64, u64>,
    /// The frame (`frame_no`) each id was last named as a render target or depth target: the census tells textures
    /// over the same memory used in one frame from ones used apart. UAV writes are not in it.
    bound: HashMap<u64, u64>,
    /// Textures inserted at a non-zero address another live texture already occupied (the census finds 208 of 1,188 in a boat run).
    displaced: u64,
    /// Whether `bound` is kept: only the census reads it (`UMEM_MEMREPORT`), and it runs at every target change.
    census: bool,
}

impl Default for Targets {
    fn default() -> Self {
        Targets { at: BTreeMap::new(), addrs: HashMap::default(), own: HashMap::default(), bound: HashMap::default(), displaced: 0, census: umem::memreport::enabled() }
    }
}

impl Targets {
    /// Texture `id` was made at `address`. Address 0 is no title memory (`placed.rs`), so it is
    /// recorded only in `own` for diagnostics and never matched by `at` / `all_at`.
    pub(crate) fn insert(&mut self, address: u64, id: u64) {
        self.own.entry(id).or_insert(address);
        if address == 0 {
            return;
        }
        let stack = self.at.entry(address).or_default();
        if let Some(pos) = stack.iter().position(|&x| x == id) {
            // Re-inserting the newest texture at its address displaces nothing.
            if pos + 1 != stack.len() {
                stack.remove(pos);
                stack.push(id);
                self.displaced += 1;
            }
            return;
        }
        if !stack.is_empty() {
            self.displaced += 1;
        }
        stack.push(id);
        self.addrs.entry(id).or_default().push(address);
    }

    /// Later textures that shared a non-zero address another live texture already had.
    pub(crate) fn displaced(&self) -> u64 {
        self.displaced
    }

    /// All live textures at `address`, oldest to newest (empty for address 0).
    pub(crate) fn all_at(&self, address: u64) -> &[u64] {
        if address == 0 {
            return &[];
        }
        self.at.get(&address).map_or(&[], Vec::as_slice)
    }

    /// The texture last made at `address`.
    #[cfg(test)]
    pub(crate) fn at(&self, address: u64) -> Option<u64> {
        self.all_at(address).last().copied()
    }

    /// The address texture `id` was made at, whether or not a later texture took it.
    pub(crate) fn own(&self, id: u64) -> Option<u64> {
        self.own.get(&id).copied()
    }

    /// Textures `ids` are the render and depth targets of a list from frame `frame` on (kept for the census only).
    pub(crate) fn bound(&mut self, ids: impl Iterator<Item = u64>, frame: u64) {
        if !self.census {
            return;
        }
        for id in ids {
            if self.own.contains_key(&id) {
                self.bound.insert(id, frame);
            }
        }
    }

    /// The frame texture `id` was last a render or depth target in.
    pub(crate) fn bound_in(&self, id: u64) -> Option<u64> {
        self.bound.get(&id).copied()
    }

    /// Texture `id` is gone.
    pub(crate) fn remove(&mut self, id: u64) {
        self.own.remove(&id);
        self.bound.remove(&id);
        if let Some(addrs) = self.addrs.remove(&id) {
            for addr in addrs {
                if let Some(stack) = self.at.get_mut(&addr) {
                    stack.retain(|&x| x != id);
                    if stack.is_empty() {
                        self.at.remove(&addr);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Targets;

    #[test]
    fn aliased_targets_keep_newest_order_and_restore_on_remove() {
        let mut t = Targets::default();
        t.insert(0x1000, 1);
        t.insert(0x1000, 2);
        assert_eq!(t.at(0x1000), Some(2));
        assert_eq!(t.all_at(0x1000), &[1, 2]);
        assert_eq!((t.own(1), t.own(2)), (Some(0x1000), Some(0x1000)));
        t.remove(2);
        // Removing a transient target restores the earlier live target at that address.
        assert_eq!(t.at(0x1000), Some(1));
        assert_eq!(t.all_at(0x1000), &[1]);
        assert_eq!(t.own(1), Some(0x1000));
        t.remove(1);
        assert_eq!(t.at(0x1000), None);
        assert_eq!(t.own(1), None);
    }

    #[test]
    fn address_zero_never_aliases_targets() {
        let mut t = Targets::default();
        t.insert(0, 1);
        t.insert(0, 2);
        assert!(t.all_at(0).is_empty());
        assert_eq!(t.at(0), None);
        assert_eq!(t.displaced(), 0);
        assert_eq!((t.own(1), t.own(2)), (Some(0), Some(0)));
        t.remove(1);
        assert_eq!(t.own(1), None);
    }

    #[test]
    fn only_textures_with_an_address_are_marked_bound() {
        let mut t = Targets { census: true, ..Targets::default() };
        t.insert(0x1000, 1);
        t.bound([1, 2].into_iter(), 7);
        assert_eq!((t.bound_in(1), t.bound_in(2)), (Some(7), None));
        t.remove(1);
        assert_eq!(t.bound_in(1), None);
    }

    #[test]
    fn only_another_texture_at_the_address_counts_as_displaced() {
        let mut t = Targets::default();
        t.insert(0x1000, 1);
        t.insert(0x1000, 1);
        assert_eq!(t.displaced(), 0);
        t.insert(0x1000, 2);
        assert_eq!(t.displaced(), 1);
        // Re-inserting 1 promotes it to newest without duplicating it.
        t.insert(0x1000, 1);
        assert_eq!(t.all_at(0x1000), &[2, 1]);
        assert_eq!(t.displaced(), 2);
    }

    #[test]
    fn removing_an_id_frees_every_address_it_holds() {
        let mut t = Targets::default();
        t.insert(0x1000, 1);
        t.insert(0x2000, 1);
        t.insert(0x3000, 2);
        t.remove(1);
        assert_eq!((t.at(0x1000), t.at(0x2000), t.at(0x3000)), (None, None, Some(2)));
    }
}

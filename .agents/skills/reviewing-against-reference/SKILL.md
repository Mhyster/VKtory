---
name: reviewing-against-reference
description: "Runs the reference review from docs/AGENTS.md: reads a diff next to the matching D3D12-path (crates/victory-gpu) and vkd3d-proton code and reports where the change deviates. Use for changes that decode or map D3D12 semantics (descriptors, views, barriers, indirect operations, fences) and for any cache or skip of Vulkan state or calls, or when asked for a reference review."
---

# Reference review

`docs/AGENTS.md` ("Reviews", rules 12, 13 and 17) requires this review. It answers one question:
**where does this change deviate from the reference, and is each deviation deliberate and right for
the console?** It does not judge style or anything no rule covers.

The review is read-only: never edit files. When you author the change, hand the review to a
subagent (Task) with this skill's name, the diff or branch, and nothing about what you expect it to
find. A reviewer that is told the change is correct tends to agree with it.

## When it is required

- New code that decodes or maps D3D12 semantics: descriptors, views, barriers, indirect operations
  (ExecuteIndirect, indirect draws and dispatches), fences.
- Every cache or skip of Vulkan state or calls: binds, dynamic state, barriers, descriptor writes
  (rule 17).

Small fixes, diagnostics, tools and learnings need no reference review.

## The references

1. **The D3D12 path:** `crates/victory-gpu/src` in this repository. When it has no counterpart, check
   upstream VIctory history (rule 14): https://github.com/Marvisak/VIctory.
2. **vkd3d-proton:** not in the repository. Clone it outside the tree, at the build Proton ships
   (2576c0b, per `docs/learnings/vkd3d-fork.md`):
   `git clone https://github.com/HansKristian-Work/vkd3d-proton /tmp/vkd3d-proton && git -C /tmp/vkd3d-proton checkout 2576c0b`.
   The relevant code is mostly in `libs/vkd3d/` (`command.c`, `resource.c`, `state.c`, `device.c`).
3. **Known gaps:** `docs/learnings/parity.md` (one row per mechanism and its vkback status) and
   `docs/learnings/d3d12-path-gaps.md` (D3D12-path behaviour that vkback must not copy).

The reference is not ground truth (rule 13). The console and the title are. A deviation is fine when
it is deliberate, explained at the site, and correct for the console. A deviation is a finding when
it is accidental, unexplained, or copies a PC workaround that vkback does not need.

## How to review

Read only the diff and the reference code for each mechanism it touches. Don't read the rest of
vkback first: the point is to see the change the way the reference sees it.

For each behaviour the diff adds or changes:

1. Find the counterpart in victory-gpu, then vkd3d-proton. Quote it as file:line.
2. List every guard condition the reference checks before it acts: the flags, formats, limits, null
   cases and re-issue conditions. Check whether the diff carries over each one, deliberately leaves
   it out with a reason, or misses it.
3. For a cache or skip: name the reference function that does the same thing, and list every
   condition under which it re-issues the call, such as vkd3d-proton's "rebind all" after a pipeline
   change. Each condition must be mirrored (rule 17).
4. For a decoded struct: check that it decodes through a `repr(C)` mirror of the real header, with a
   test against real words, and not through hand-counted offsets (rule 7). Check alignment and
   unions in particular.
5. For a deviation: check that the site says why, and that the reason is about the console and not
   "it looks better" (rules 13, 15). Copying a D3D12 or vkd3d-proton limitation that vkback can
   handle natively is also a finding.
6. Check that the change updates the mechanism's row in `docs/learnings/parity.md`, and that the
   commit message names the counterpart and the guards it keeps and leaves out (rule 12).

## Report

One entry per deviation, most serious first:

- **Where:** the diff's file:line, and the reference's file:line with the guard quoted.
- **Deviation:** what the reference does and what the change does differently.
- **Verdict:** missed (a bug or a likely bug), deliberate and justified, or deliberate but unjustified
  (the site gives no console-based reason).
- **Smallest fix:** the guard to add, or the comment or learning that is missing.

Then list the mechanisms you checked that match the reference, with one line each, so the author can
see what was covered. Also list any mechanism whose counterpart you could not find, and say where you
looked. Don't say "matches the reference" without the file:line you compared against.

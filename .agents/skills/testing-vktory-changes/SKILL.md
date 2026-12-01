---
name: testing-vktory-changes
description: "Picks and runs the checks that prove a VKtory change: unit tests per crate, the asset and toggle policy checks, and which checks need the reference machine (GPU, Proton, the title). Use before calling any code change done, when asked to test or verify a change, or when briefing a verifying subagent."
---

# Testing VKtory changes

The definition of done is rule 27 in `docs/AGENTS.md`; this skill turns it into commands. Run every
check below that the change touches, then report what passed, and name each required check you
could not run and why. A check you skipped is never reported as passed.

## Where you are decides what you can run

An Amp orb (Linux, no GPU, no Proton, no title) runs the native unit tests and the policy checks.
Everything that needs the card, Proton or the game only runs on the reference machine
(Linux + RX 9070 XT + RADV, see README "Target system"). For those, say exactly which run is still
needed and hand it to the user with the command; do not substitute a weaker check for it.

## Checks that run anywhere (orb included)

Use `-j 6` (hard constraint in `docs/AGENTS.md`). In an orb, `.agents/setup` installed the toolchain;
`source ~/.bash_profile` first if `cargo` is not on PATH.

| Touched | Command (from the repository root) | Cost |
|---|---|---|
| `crates/victory-core`, `victory-formats`, `victory-shader`, `xtask` | `cargo test -j 6 -p <crate>` | ~1 min cold |
| `crates/victory-gpu`, `victory-pipeline`, `victory-game` | `cargo test -j 6 -p <crate>` | seconds |
| `greenfield/umem`, `frame`, `vkback` | `(cd greenfield && cargo test -j 6 -p <crate> --lib)` | ~30 s cold |
| Any `VKB_`/`UMEM_`/`VICTORY_` switch, any vkback file size, any `vkCmd*` | `(cd greenfield && cargo test -j 6 -p vkback --test policy)` | seconds |
| Every change | `cargo xtask policy` (asset policy: nothing from the title is committed) | seconds |

`--lib` on greenfield matters: umem's and vkback's other integration tests (`gpu.rs`, `*_probe.rs`,
`vk_replay_cli.rs`) need a GPU.

## Checks that need the Windows target

These crates only build or pass for `x86_64-pc-windows-msvc`; on Linux they fail or don't compile,
and that is not a regression:

- `victory-pe`: 4 `image::tests` read the test binary as a PE image, so they fail on a Linux ELF.
- `victory-loader`, `victory-hle`: depend on `windows_sys`. victory-hle's tests run under wine:
  `docs/tools.md`, "victory-hle unit tests under wine".

Building them is possible in an orb (`cargo xwin build -j 6 -p <crate> --target x86_64-pc-windows-msvc`);
running the tests needs wine/Proton.

## Checks that need the reference machine

| Change | Required check | Where it is described |
|---|---|---|
| `crates/victory-shader` (translator) | On-card tests under Proton (wave64, VALU, waterfall), and the whole-store DXIL diff before any game run | `docs/tools.md`: "victory-shader's Windows-only tests", "Whole-store DXIL diff" |
| Anything that can change the Vulkan calls of vkback/umem or the SPIR-V produced | Vulkan validation run, house scene, ~60 s, no VUID outside the docs/TASKS.md list (rule 30) | `docs/tools.md`: "Vulkan validation run" |
| Performance | Standard scene, A B B A, frame stats from `VKB_LAT` | `docs/AGENTS.md`, "Performance measurements" |
| Anything visible, any slot or descriptor write | Before/after screenshots at points keyed to the scene (rules 18, 25) | `docs/SCENES.md` |
| Checks covered by `VKB_STRICT` | A run with `VKB_STRICT=1` | rule 9 (d) |

## Writing tests

- A bug fix gets one regression test that fails without the fix. Decoders of title-provided structs
  get a test against real words (rule 7); a hardware-semantics fix covers the whole class of
  instructions, not one (rule 22).
- No test data from the title: no shaders, dumps or captures in fixtures (`docs/asset-policy.md`).
  `cargo xtask policy` checks it.

## Using this as a verifying subagent

When a change is done, a verifying subagent (Task) can run the orb checks while you write the pull
request text. Brief it with the diff or branch, the touched crates, and this skill's name; ask it for
each command run, its `test result:` line, and the reference-machine checks it could not run.

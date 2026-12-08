Per-game hook files (unified memory)
====================================

The memory system detects CPU writes to memory the GPU reads by page protection: the first store
after each upload faults. A hook file names the places where a game writes such data, so those
writes are signalled without a fault (src/runtime/cpu_signals.h). One file per game:

    config/hooks/<TITLE_ID>.hooks        e.g. CUSA02299.hooks

At start the log says what happened ("UMM hooks: ..."):
  - no file for the title          -> page protection only
  - a file                         -> each hook's `expect` bytes are compared with the game's code;
                                      a hook that differs (another build of the game) is skipped
                                      and its writes stay detected by protection
Protection stays on for everything a hook does not cover: a missed writer costs faults, never
stale GPU data. A file turns the signals on unless ORBIS_CPU_SIGNALS=0 (and a ring or bump line
turns the ring on unless ORBIS_CPU_RING=0).

Lines: `directive key=value key="value with spaces" ...`; `#` starts a comment.
Numbers are decimal or 0x hex; offsets are from the start of eboot.bin.

game id=<TITLE_ID> name="..." version=...      (informational; a mismatch is logged)

hook name="..." type=site|wrap at=<offset> expect="<hex bytes>" moved=<n> [patch_len=<n>]
     [resume=<offset>] [args="<hex bytes>"] unit=<n> | fixed=<n> [max_count=<n>] [tip=<flags>]
  type=site   at `at`, patch_len bytes (0 or missing: `moved`; at least 14) are replaced by a jump
              to a trampoline: args, signal, the `moved` original bytes, continue at `resume`
              (0 or missing: at + patch_len)
  type=wrap   at a function entry (r11 free there, moved >= 13): signalled at entry and again when
              the function returns
  expect      the bytes at `at` (checked before patching); the first `moved` must be position
              independent (no rip-relative operand, no branch, nothing jumping into them)
  args        machine code setting rcx = address and edx = count from the guest registers
              (empty: rcx and edx as they are)
  unit        range = rcx + [0, edx * unit), edx signed 32-bit, clamped to max_count when set
  fixed       range = rcx + [0, fixed)  (when unit is 0)
  tip         submit | flag | both : feed a shishi-odoshi tipped at submits / GPU flag releases
              overwrite_all       : the function overwrites every byte (GPU pages discarded first)
              joined with + (e.g. submit+overwrite_all)

ring slot=<offset> base=<off> capacity=<off> offset=<off> last_size=<off>
  the game's per-frame ring: *(eboot+slot) points to its state (u64 base, u32 capacity, u32
  offset, u32 last size at those offsets); pinned and marked at submits

bump cur=<offset> end=<offset>
  a pointer-based bump ring: eboot offsets of its current and end pointers

tip at=<guest address> size=<n> when=submit|flag|both
  a fixed shishi-odoshi range, pinned and marked written at the given events

Finding hooks: run with ORBIS_FRAME_STATS=1 and read the "Slow fault site" / fault census lines
(the hottest writers by instruction), confirm the function and its sibling writers statically
(Ghidra / IDA), add them here, then run once with ORBIS_CPU_SIGNALS_AUDIT=1: it keeps protection
and counts every writer a pin would hide. Pin (tips, rings) only what the audit shows complete.

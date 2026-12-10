# settings-trace

Traces what reads each field of the title's settings block, from the user's own exe.
Seeds are only the settings manager's apply/update entry points that
`crates/larp-game/src/hooks.rs` already carries; the manager vtable, the holder
global, the block copies in the manager, sub-object vtables, the change-listener
list and the frame-reset callback list are all derived from the exe at run time.

    uv pip install capstone pefile numpy
    python fields.py ../../crates/larp-game/src/settings.rs      # fields.json (offsets from settings.rs)
    python resetcbs.py <your exe>                                           # frame-reset callbacks
    python settings_trace.py --exe <your exe> --focused --out trace.pkl
    python report.py trace.pkl <your exe> > fields.txt                       # private: game data, never commit

`flow.py` is a generic register-level forward dataflow for x64 (seeded symbolic
pointers, memory accesses through them, uses of loaded values: table lookups,
compares/clamps, stores to globals, call arguments; interprocedural with a call
depth bound). Outputs contain game data and stay private.

Most render code reads the block through the manager's getter (often devirtualized:
compare the vtable slot against the getter, then call it, plus +0x450 for the system
part). `getter_trace.py --exe <exe> --trace trace.pkl` finds those getters and
traces their callers. `EXE=<exe> python window.py <func>@<addr> ...` prints an
annotated window around a reader (rdata constants are shown inline).

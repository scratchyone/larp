# HOME-3118 red-team repro: copy sender panic -> permanent drain() hang

`sender.rs` is `Line`/`Sender` copied verbatim from `crates/larp-gpu/src/host/copy_async.rs` @ e8a90438.
`sender_panic_hang.rs` makes the send closure panic on batch 2 and shows `drain()` never returns.

    rustc --edition 2021 -O sender_panic_hang.rs -o repro && ./repro   # prints HANG, exit 1

With `send(job)` wrapped in `catch_unwind` -> `fail(..)` the process exits instead of hanging.
Only reachable with LARP_OPT_ASYNC_COPY=1 (release profile unwinds; only profile.stub is panic=abort).

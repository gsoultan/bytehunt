# bytehunt

Fast search for bytes and substrings in Rust, with no dependencies.

```rust
let request = b"GET / HTTP/1.1\r\nhost: example.com\r\n\r\n";
assert_eq!(bytehunt::find_array(request, b"\r\n\r\n"), Some(33));
assert_eq!(bytehunt::find_byte(request, b':'), Some(20));

let finder = bytehunt::Finder::new(b"timeout");
assert_eq!(finder.find(b"ERROR timeout after 30000ms"), Some(6));
```

| To find | Use | In place of |
|---|---|---|
| one byte | `find_byte(hay, b)` | `memchr::memchr(b, hay)` |
| a delimiter fixed in the code | `find_array(hay, b"\r\n")` | `hay.windows(2).position(..)` |
| a substring, once | `find(hay, needle)` | `memchr::memmem::find(hay, needle)` |
| a substring in many haystacks | `Finder::new(needle).find(hay)` | `memchr::memmem::Finder` |

`Finder` has the `new`, `find`, `needle` and `into_owned` of memchr's, with
the same meaning, so replacing that one is a change of import. There is no
reverse search, no search for any of several bytes, and no iterator over
matches, because nothing that uses this library needs them yet.

## What it promises, and what checks it

| Promise | Check, run by CI |
|---|---|
| Correct | Every answer is compared with a simple reference: all short strings, every length, position and alignment, random text, and fuzzing |
| No allocation, except in `Finder::into_owned` and in cloning its result | A counting allocator (`tests/zero_alloc.rs`), which also checks that nothing leaks |
| No panic | Lints forbid code that can panic, and `no-panic.sh` checks that the optimised machine code contains no call that does |
| No read outside the haystack | Miri on x86-64 (SSE2 and AVX2), AArch64, 32-bit x86 and big-endian s390x; AddressSanitizer while fuzzing; and a test with unreadable memory on both sides of the haystack |
| Linear time, so hostile input cannot make it slow | `hostile_input_stays_linear` in `tests/correct.rs` |

All `unsafe` code is in `src/simd.rs`; the compiler rejects it elsewhere.

## How it works

A search looks for two of the needle's bytes at once, at their distance from
each other, in 32 positions at a time with AVX2, 16 with SSE2 or NEON, and 8
or 4 with plain integers in short haystacks and on other processors. Only
where both occur does it compare the whole needle. `Finder` picks the two
bytes that are rarest in ordinary text; `find_array` takes the first and last.

Comparing a long needle again and again at false alarms could take quadratic
time. When those comparisons exceed a budget that grows with the distance
covered, the search changes to the Two-Way algorithm, which is linear and
needs no memory.

AVX2 is detected while running, so no compiler flags are needed.

## Speed

Nanoseconds, lower is better, on a shared Intel Xeon at 2.1 GHz with AVX2.
"Plain" is the loop kinetio-http uses today (`position` or `windows`).

| Case | bytehunt | memchr 2.8.4 | plain |
|---|---|---|---|
| End of head, 87-byte request | 8.2 | 10.7 | 47.5 |
| End of head, 633-byte S3 upload request | 18.2 | 31.3 | 366 |
| All 10 line ends of that request | 46.5 | 65.0 | 429 |
| All 8 header colons of that request | 21.2 | 28.5 | 61.2 |
| `timeout` in 1000 log lines, one by one | 9,933 | 9,681 | 214,414 |
| `status=404` in 1000 log lines, one by one | 10,416 | 9,844 | 180,119 |
| `timeout` in the same lines as one buffer | 4,100 | 4,364 | 207,799 |
| One byte absent from 16 B | 3.2 | 5.8 | 7.8 |
| One byte absent from 64 KiB | 639 | 610 | 20,304 |

So it is faster than memchr at finding delimiters in requests, and within
about 6% either way in log searches and long scans. A plain loop is still
faster for a haystack of one or two bytes. The machine is shared, so expect
these to vary by 10% or more from run to run. To measure on yours:

```sh
cargo run --release --manifest-path bench/Cargo.toml
```

## Development

```sh
cargo test && cargo test --release && ./no-panic.sh
cargo +nightly miri test --lib --tests
cargo +nightly fuzz run search
```

`bench/` and `fuzz/` are separate crates with dependencies of their own (the
memchr crate, to compare with, and libFuzzer). They are not part of the
library.

To release, set the version in `Cargo.toml`, merge, and push a tag with the
same version, such as `v0.1.0`. GitHub Actions tests that commit and publishes
it to crates.io, using the `CRATES_IO_TOKEN` repository secret.

Requires Rust 1.85. Licensed under either of [Apache 2.0](LICENSE-APACHE) or
[MIT](LICENSE-MIT), at your option.

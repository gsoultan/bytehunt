#!/bin/sh
# Fails if the optimised code of any search can reach a panic: such code
# would have to call into `core::panicking` or a sibling of it.
set -eu
cd "$(dirname "$0")"
out=target/no-panic
rm -rf "$out"
# Without link-time optimisation, the library's functions that are not inlined
# end up in its own assembly file and the rest in the example's.
RUSTFLAGS="--emit=asm" CARGO_PROFILE_RELEASE_LTO=off cargo build --release --example no_panic --target-dir "$out" "$@"
files=$(find "$out" -name '*.s')
# Guard against checking nothing: both files must hold code we know.
grep -q two_way $files
grep -q head_end $files
if grep -nE 'panick|unwrap_failed|expect_failed|slice_.*fail|index.*fail|handle_alloc_error' $files; then
    echo 'the code above can panic' >&2
    exit 1
fi
echo 'no panic in the optimised code'

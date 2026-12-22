//! Every search against the obvious definition of its answer. libFuzzer adds
//! AddressSanitizer, which reports any read outside the haystack.
#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    // The first byte or two give the needle's length; it is taken from the
    // front, and the haystack starts part-way into it so that matches occur.
    let [a, b, rest @ ..] = data else { return };
    let len = (usize::from(*a) | usize::from(*b & 1) << 8).min(rest.len());
    let needle = &rest[..len];
    // Exactly as long as its contents, so that no spare capacity hides a bad read.
    let hay: Box<[u8]> = rest[len / 2..].into();
    let want = if len == 0 { Some(0) } else { hay.windows(len).position(|w| w == needle) };
    assert_eq!(bytehunt::find(&hay, needle), want);
    assert_eq!(bytehunt::find_byte(&hay, *b), hay.iter().position(|x| x == b));
    if let Some(n) = needle.first_chunk::<2>() {
        assert_eq!(bytehunt::find_array(&hay, n), hay.windows(2).position(|w| w == n));
    }
    if let Some(n) = needle.first_chunk::<4>() {
        assert_eq!(bytehunt::find_array(&hay, n), hay.windows(4).position(|w| w == n));
    }
});

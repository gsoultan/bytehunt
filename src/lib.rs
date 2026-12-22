//! Fast search for bytes and substrings, with no dependencies.
//!
//! | To find | Use |
//! |---|---|
//! | one byte | [`find_byte`] |
//! | a delimiter fixed in the code, such as `b"\r\n"` | [`find_array`] |
//! | a substring, once | [`find`] |
//! | the same substring in many haystacks | [`Finder`] |
//!
//! ```
//! let request = b"GET / HTTP/1.1\r\nhost: example.com\r\n\r\n";
//! assert_eq!(bytehunt::find_array(request, b"\r\n"), Some(14));
//! assert_eq!(bytehunt::find_array(request, b"\r\n\r\n"), Some(33));
//! assert_eq!(bytehunt::find_byte(request, b':'), Some(20));
//! assert_eq!(bytehunt::find(request, b"example"), Some(22));
//! ```
//!
//! # What it promises
//!
//! * **No allocation**, except in [`Finder::into_owned`], which copies the
//!   needle, and in cloning a finder made by it.
//! * **No panic**, whatever the input.
//! * **Linear time** at worst, so hostile input cannot make a search slow.
//! * The same answers on every processor. x86-64 uses AVX-512
//!   or AVX2 if the processor has it and SSE2 if not, AArch64 uses NEON, and others use 64-bit
//!   integers.

mod finder;
mod simd;
mod two_way;

pub use finder::Finder;
use simd::{Level, Probe};

/// The position of the first `byte` in `hay`.
///
/// ```
/// assert_eq!(bytehunt::find_byte(b"host: example.com", b':'), Some(4));
/// assert_eq!(bytehunt::find_byte(b"host", b':'), None);
/// ```
#[inline]
pub fn find_byte(hay: &[u8], byte: u8) -> Option<usize> {
    simd::search::<true>(Level::detect_for, hay, 1, Probe { offsets: [0, 0], bytes: [byte, byte] }, |_| true)
}

/// The position of the first `needle` in `hay`, for a short needle whose
/// length is known when compiling. An empty needle is found at 0.
///
/// Meant for delimiters. It looks for the needle's first and last bytes
/// together, with nothing to prepare, so it suits short haystacks. Prefer
/// [`Finder`] if those two bytes are common in the haystack.
///
/// ```
/// assert_eq!(bytehunt::find_array(b"a: b\r\n\r\n", b"\r\n\r\n"), Some(4));
/// ```
#[inline]
pub fn find_array<const N: usize>(hay: &[u8], needle: &[u8; N]) -> Option<usize> {
    match needle.as_slice() {
        [] => Some(0),
        [byte] => find_byte(hay, *byte),
        // The two bytes looked for are the whole needle.
        &[a, b] => {
            simd::search::<false>(Level::detect_for, hay, 2, Probe { offsets: [0, 1], bytes: [a, b] }, |_| {
                true
            })
        }
        // Longer than a delimiter: comparing at each false alarm could add up.
        _ if N > 32 => find(hay, needle),
        &[first, .., last] => {
            let probe = Probe { offsets: [0, (N - 1) as u8], bytes: [first, last] };
            simd::search::<false>(Level::detect_for, hay, N, probe, |at| simd::matches_at(hay, at, needle))
        }
    }
}

/// The position of the first `needle` in `hay`. An empty needle is found
/// at 0. To search several haystacks, make a [`Finder`] once instead.
///
/// ```
/// assert_eq!(bytehunt::find(b"ERROR timeout", b"time"), Some(6));
/// ```
#[inline]
pub fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    Finder::new(needle).find(hay)
}

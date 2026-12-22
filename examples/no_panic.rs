//! Compiled by CI, never run: every way into the library, so that CI can
//! check that the optimised machine code has no call that panics.

#![allow(missing_docs)]

use bytehunt::Finder;

#[inline(never)]
pub fn byte(hay: &[u8], b: u8) -> Option<usize> {
    bytehunt::find_byte(hay, b)
}

#[inline(never)]
pub fn crlf(hay: &[u8]) -> Option<usize> {
    bytehunt::find_array(hay, b"\r\n")
}

#[inline(never)]
pub fn head_end(hay: &[u8]) -> Option<usize> {
    bytehunt::find_array(hay, b"\r\n\r\n")
}

#[inline(never)]
pub fn array(hay: &[u8], needle: &[u8; 40]) -> Option<usize> {
    bytehunt::find_array(hay, needle)
}

#[inline(never)]
pub fn substring(hay: &[u8], needle: &[u8]) -> Option<usize> {
    bytehunt::find(hay, needle)
}

#[inline(never)]
pub fn finder(finder: &Finder<'_>, hay: &[u8]) -> Option<usize> {
    finder.find(hay)
}

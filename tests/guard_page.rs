//! Runs the real CPU code with unreadable memory directly before and after
//! the haystack, so that reading one byte too many ends the test at once.
#![cfg(all(target_os = "linux", target_pointer_width = "64", not(miri)))]
#![allow(unsafe_code)]

mod common;
use bytehunt::{find, find_array, find_byte};
use common::naive;
use std::ffi::{c_int, c_void};

unsafe extern "C" {
    fn mmap(at: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, off: i64) -> *mut c_void;
    fn mprotect(at: *mut c_void, len: usize, prot: c_int) -> c_int;
    fn munmap(at: *mut c_void, len: usize) -> c_int;
}

/// A multiple of every Linux page size in use (4, 16 and 64 KiB).
const PAGE: usize = 1 << 16;

#[test]
fn never_reads_outside_the_haystack() {
    // SAFETY: a fresh private anonymous mapping (PROT_NONE, then its middle
    // page made readable and writable), used only here until it is unmapped.
    let (base, page) = unsafe {
        let base = mmap(std::ptr::null_mut(), 3 * PAGE, 0, 0x22, -1, 0);
        assert_ne!(base as isize, -1);
        let mid = base.cast::<u8>().add(PAGE);
        assert_eq!(mprotect(mid.cast(), PAGE, 3), 0);
        (base, std::slice::from_raw_parts_mut(mid, PAGE))
    };
    page.fill(b'a');
    let long = [&[b'a'; 60][..], b"b"].concat();
    for len in 0..700 {
        for hay in [&page[..len], &page[PAGE - len..]] {
            assert_eq!(find_byte(hay, b'b'), None);
            assert_eq!(find_byte(hay, b'a'), naive(hay, b"a"));
            assert_eq!(find_array(hay, b"\r\n"), None);
            assert_eq!(find_array(hay, b"a\r\na"), None);
            for needle in [&b"aa"[..], b"ab", b"aab", b"baa", b"aaaaaaaaab", &long] {
                assert_eq!(find(hay, needle), naive(hay, needle));
            }
        }
    }
    // SAFETY: the mapping made above; `page` is not used again.
    unsafe { munmap(base, 3 * PAGE) };
}

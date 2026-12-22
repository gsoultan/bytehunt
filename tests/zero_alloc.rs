//! Searching never allocates, and an owned finder frees all it took.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;

struct Counting;

thread_local! {
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static LIVE: Cell<isize> = const { Cell::new(0) };
}

#[allow(unsafe_code)]
// SAFETY: every call is passed unchanged to the system allocator.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.with(|c| c.set(c.get() + 1));
        LIVE.with(|c| c.set(c.get() + l.size() as isize));
        // SAFETY: the caller's contract is the system allocator's.
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.with(|c| c.set(c.get() - l.size() as isize));
        // SAFETY: as above.
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static A: Counting = Counting;

#[test]
fn searching_does_not_allocate() {
    let hay = vec![b'a'; 20_000];
    let mut long = vec![b'a'; 500];
    long[250] = b'b';
    let mut hits = 0;
    let before = ALLOCS.with(Cell::get);
    for len in [0, 1, 3, 7, 15, 31, 64, 200, 20_000] {
        let h = black_box(&hay[..len]);
        hits += usize::from(bytehunt::find_byte(h, b'a').is_some());
        hits += usize::from(bytehunt::find_array(h, b"aa").is_some());
        hits += usize::from(bytehunt::find(h, b"aaab").is_some());
        // Reaches the linear-time fallback on the longest haystack.
        hits += usize::from(bytehunt::Finder::new(&long).find(h).is_some());
    }
    let after = ALLOCS.with(Cell::get);
    assert_eq!(after - before, 0);
    assert_eq!(hits, 8 + 7);
}

#[test]
fn an_owned_finder_leaks_nothing() {
    let live = LIVE.with(Cell::get);
    for _ in 0..10 {
        let f = bytehunt::Finder::new(black_box(b"timeout")).into_owned();
        drop(black_box((f.clone(), f)));
    }
    assert_eq!(LIVE.with(Cell::get), live);
}

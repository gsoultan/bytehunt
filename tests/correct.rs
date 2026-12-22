//! Every search must give exactly the answer of the simple reference.

mod common;
use bytehunt::{Finder, find, find_array, find_byte};
use common::{Rng, naive};

/// Miri runs the same tests about a thousand times slower.
const fn scaled(full: usize, miri: usize) -> usize {
    if cfg!(miri) { miri } else { full }
}

fn check(hay: &[u8], needle: &[u8]) {
    let want = naive(hay, needle);
    let got = Finder::new(needle).find(hay);
    assert!(
        got == want && find(hay, needle) == want,
        "got {got:?}, want {want:?}: needle {needle:?} in {hay:?}"
    );
}

#[test]
fn finds_a_byte_at_every_position_length_and_alignment() {
    let buf = vec![b'x'; 400];
    for align in 0..scaled(33, 2) {
        for len in (0..scaled(300, 140)).step_by(scaled(1, 7)) {
            let mut hay = buf[..align + len].to_vec();
            assert_eq!(find_byte(&hay[align..], b'!'), None, "len {len}");
            for at in (0..len).step_by(scaled(1, 5)).rev() {
                hay[align + at] = b'!';
                assert_eq!(find_byte(&hay[align..], b'!'), Some(at), "len {len} align {align}");
            }
        }
    }
}

#[test]
fn finds_every_byte_value_and_no_neighbour_of_it() {
    // Neighbouring values catch borrow and sign mistakes in the word tricks.
    for b in (0..=255u8).step_by(scaled(1, 51)) {
        for len in [1, 3, 5, 9, 17, 40, 130] {
            for near in [b ^ 1, b ^ 0x80, b.wrapping_add(1), b.wrapping_sub(1), 0, 255] {
                let mut hay = vec![if near == b { b ^ 2 } else { near }; len];
                assert_eq!(find_byte(&hay, b), None);
                hay[len - 1] = b;
                assert_eq!(find_byte(&hay, b), Some(len - 1));
            }
        }
    }
}

#[test]
fn ignores_bytes_outside_the_haystack() {
    let buf = [b'!'; 200];
    let mut mid = buf;
    for len in 0..scaled(150, 40) {
        mid.fill(b'!');
        mid[20..20 + len].fill(b'.');
        assert_eq!(find_byte(&mid[20..20 + len], b'!'), None);
        assert_eq!(find(&mid[20..20 + len], b"!!"), None);
        assert_eq!(find(&mid[20..20 + len], b".!"), None);
    }
}

#[test]
fn agrees_on_every_short_two_letter_string() {
    let word =
        |bits: usize, len: usize| -> Vec<u8> { (0..len).map(|i| b'a' + (bits >> i & 1) as u8).collect() };
    for n in 0..scaled(12, 4) {
        for h in 0..1usize << n {
            let hay = word(h, n);
            for m in 0..=scaled(5, 3) {
                for k in 0..1usize << m {
                    check(&hay, &word(k, m));
                }
            }
        }
    }
}

#[test]
fn finds_a_needle_of_every_length_at_every_position() {
    let mut rng = Rng::new(7);
    for m in (1..scaled(80, 70)).step_by(scaled(1, 9)) {
        let needle = rng.bytes(m, 26);
        for n in (m..m + scaled(140, 40)).step_by(scaled(3, 13)) {
            for at in (0..=n - m).step_by(scaled(1, 7)) {
                let mut hay = vec![b'.'; n];
                hay[at..at + m].copy_from_slice(&needle);
                check(&hay, &needle);
                // The same place with one byte wrong is not a match.
                hay[at + m / 2] ^= 1;
                check(&hay, &needle);
            }
        }
    }
}

#[test]
fn agrees_on_random_text_with_few_letters() {
    let mut rng = Rng::new(42);
    for _ in 0..scaled(60_000, 40) {
        let letters = 1 + rng.below(4);
        let n = rng.below(scaled(600, 120));
        let hay = rng.bytes(n, letters);
        let longest = if rng.below(4) == 0 { 200 } else { 12 };
        let m = rng.below(longest);
        let needle = if rng.below(2) == 0 && m <= n {
            let at = rng.below(n - m + 1);
            hay[at..at + m].to_vec()
        } else {
            rng.bytes(m, letters)
        };
        check(&hay, &needle);
    }
}

#[test]
fn agrees_on_repetitive_text_that_defeats_the_fast_path() {
    let mut rng = Rng::new(3);
    for _ in 0..scaled(4_000, 2) {
        // A short unit repeated, with a few bytes changed.
        let u = 1 + rng.below(9);
        let unit = rng.bytes(u, 3);
        let make = |rng: &mut Rng, len: usize, edits: usize| -> Vec<u8> {
            let mut v: Vec<u8> = unit.iter().copied().cycle().take(len).collect();
            for _ in 0..edits {
                let i = rng.below(len);
                v[i] = b'a' + rng.below(3) as u8;
            }
            v
        };
        let hay = make(&mut rng, scaled(6_000, 700), 3);
        for m in [33, 40, 64, 129, 300] {
            check(&hay, &make(&mut rng, m, 0));
            check(&hay, &make(&mut rng, m, 1));
        }
    }
}

#[test]
fn needles_longer_than_256_bytes() {
    let mut rng = Rng::new(9);
    for m in if cfg!(miri) { vec![257] } else { vec![255, 256, 257, 258, 511, 1000] } {
        // The only rare byte lies far into the needle.
        let mut needle = vec![b'e'; m];
        needle[m - 1] = b'Q';
        let mut hay = vec![b'e'; scaled(3000, 700)];
        check(&hay, &needle);
        let at = rng.below(scaled(1500, 400));
        hay[at + m - 1] = b'Q';
        check(&hay, &needle);
        hay.truncate(m);
        check(&hay, &needle);
        check(&needle, &needle);
    }
}

#[test]
fn arrays_agree_with_the_reference() {
    fn one<const N: usize>(hay: &[u8], needle: &[u8; N]) {
        assert_eq!(find_array(hay, needle), naive(hay, needle), "{needle:?} in {hay:?}");
    }
    let mut rng = Rng::new(11);
    for _ in 0..scaled(60_000, 60) {
        let n = rng.below(120);
        let hay: Vec<u8> = (0..n).map(|_| b"\r\n:a"[rng.below(4)]).collect();
        one(&hay, b"");
        one(&hay, b":");
        one(&hay, b"\r\n");
        one(&hay, b"\n\r\n");
        one(&hay, b"\r\n\r\n");
        one(&hay, b"\r\na:a");
        one(&hay, b"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa");
    }
}

#[test]
fn an_empty_needle_is_found_at_the_start() {
    assert_eq!(find(b"", b""), Some(0));
    assert_eq!(find(b"abc", b""), Some(0));
    assert_eq!(find_array(b"", b""), Some(0));
    assert_eq!(Finder::new(b"").find(b"abc"), Some(0));
}

#[test]
fn a_needle_longer_than_the_haystack_is_not_found() {
    assert_eq!(find(b"", b"a"), None);
    assert_eq!(find(b"abc", b"abcd"), None);
    assert_eq!(find_array(b"\r\n\r", b"\r\n\r\n"), None);
}

#[test]
fn an_owned_finder_outlives_its_needle() {
    let finder: Finder<'static> = {
        let needle = String::from("timeout");
        Finder::new(needle.as_bytes()).into_owned()
    };
    assert_eq!(finder.needle(), b"timeout");
    assert_eq!(finder.find(b"ERROR timeout after 30000ms"), Some(6));
    assert_eq!(finder.clone().find(b"ERROR time out"), None);
}

/// Checking a needle at each place its rare bytes occur would take about
/// n * m steps here (17 billion). A linear search takes milliseconds.
#[test]
#[cfg(not(miri))]
fn hostile_input_stays_linear() {
    let n = 1 << 20;
    let m = 1 << 15;
    let start = std::time::Instant::now();
    let hay = vec![b'a'; n];
    for wrong_at in [0, m / 2, m - 1] {
        let mut needle = vec![b'a'; m];
        needle[wrong_at] = b'b';
        assert_eq!(find(&hay, &needle), None);
        // Rare bytes that do occur everywhere, with the mismatch hidden.
        let mut hay2: Vec<u8> = b"zq".iter().copied().cycle().take(n).collect();
        let mut needle2: Vec<u8> = b"zq".iter().copied().cycle().take(m).collect();
        needle2[wrong_at] = b'e';
        assert_eq!(find(&hay2, &needle2), None);
        hay2[n - m..].copy_from_slice(&needle2);
        assert_eq!(find(&hay2, &needle2), Some(n - m));
    }
    assert!(start.elapsed().as_secs() < 5, "took {:?}", start.elapsed());
}

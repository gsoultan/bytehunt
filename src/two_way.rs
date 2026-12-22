//! The Two-Way string search of Crochemore and Perrin (1991): at most about
//! `2 * hay.len()` byte comparisons whatever the input, and no memory.
//!
//! It looks at one byte at a time, so [`crate::Finder`] turns to it only when
//! the input makes the vector search waste its time.

/// The start of the greatest suffix of `x` and that suffix's period, with
/// bytes ordered as usual or, if `reversed`, the other way round.
fn max_suffix(x: &[u8], reversed: bool) -> (usize, usize) {
    let (mut left, mut right, mut offset, mut period) = (0, 1, 0, 1);
    while let (Some(&a), Some(&b)) = (x.get(right + offset), x.get(left + offset)) {
        if a == b {
            if offset + 1 == period {
                right += period;
                offset = 0;
            } else {
                offset += 1;
            }
        } else if (a < b) != reversed {
            right += offset + 1;
            offset = 0;
            period = right - left;
        } else {
            left = right;
            right += 1;
            offset = 0;
            period = 1;
        }
    }
    (left, period)
}

/// The first position of `needle` in `hay`.
#[cold]
#[inline(never)]
pub(crate) fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    let m = needle.len();
    // Split the needle where a mismatch to the right allows the longest skip.
    let (split, period) = max_suffix(needle, false).max(max_suffix(needle, true));
    // If the whole needle repeats with that period, a match attempt that ends
    // on the left remembers how much of the next one is known to match.
    // Otherwise any longer skip that is still safe serves instead.
    let periodic = needle.get(..split) == needle.get(period..period + split);
    let (skip, keep) = if periodic { (period, m - period) } else { (split.max(m - split) + 1, 0) };

    let mut at = 0;
    let mut known = 0;
    while let Some(there) = hay.get(at..).and_then(|h| h.get(..m)) {
        let differs = |i: &usize| there.get(*i) != needle.get(*i);
        if let Some(i) = (split.max(known)..m).find(differs) {
            at += i - split + 1;
            known = 0;
        } else if (known..split).rev().any(|i| differs(&i)) {
            at += skip;
            known = keep;
        } else {
            return Some(at);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::find;

    #[test]
    fn agrees_on_every_short_string() {
        fn words(letters: usize, max: usize) -> impl Iterator<Item = Vec<u8>> {
            (0..=max).flat_map(move |n| {
                (0..letters.pow(n as u32)).map(move |w| {
                    (0..n).map(|i| b'a' + (w / letters.pow(i as u32) % letters) as u8).collect()
                })
            })
        }
        let miri = cfg!(miri);
        for (letters, h, n) in if miri { [(2, 5, 3), (3, 3, 2)] } else { [(2, 13, 7), (3, 7, 5)] } {
            for needle in words(letters, n) {
                for hay in words(letters, h) {
                    let want = if needle.is_empty() {
                        Some(0)
                    } else {
                        hay.windows(needle.len()).position(|w| w == needle)
                    };
                    assert_eq!(find(&hay, &needle), want, "{needle:?} in {hay:?}");
                }
            }
        }
    }
}

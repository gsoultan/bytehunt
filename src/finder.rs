//! Searching for a needle known only at run time.

use crate::simd::{self, Level, Probe};
use crate::two_way;
use std::borrow::Cow;

/// Bytes from the most to the least common in text, logs and source code.
/// Bytes not listed are taken to be rarer than all of these.
const COMMON: &[u8] = b" etaoinsrlh0dcum1p2fg-.y3w:b54/\"9876,vk_=TASEI()CRNOPxDML\n\r\tFj[]zq\0{}BUG'WHV;+<>XKYJ&%@#*QZ?|!$\\~`^\xff";

/// How common each byte is; 0 is the rarest.
const RANK: [u8; 256] = {
    let mut rank = [0u8; 256];
    let mut i = 0;
    while i < COMMON.len() {
        #[allow(clippy::indexing_slicing)] // Checked by the compiler.
        {
            rank[COMMON[i] as usize] = (COMMON.len() - i) as u8;
        }
        i += 1;
    }
    rank
};

/// Needles up to this long are compared so quickly that false alarms cannot
/// add up; longer ones are given a budget. See [`Finder::find`].
const SHORT: usize = 32;

/// A needle prepared for searching many haystacks.
///
/// ```
/// let finder = bytehunt::Finder::new(b"timeout");
/// assert_eq!(finder.find(b"ERROR timeout after 30000ms"), Some(6));
/// assert_eq!(finder.find(b"GET /api/v1/users 200"), None);
/// ```
///
/// Making one is cheap: it looks at no more than the first 256 bytes of the
/// needle and does not allocate.
#[derive(Clone, Debug)]
pub struct Finder<'n> {
    needle: Cow<'n, [u8]>,
    probe: Probe,
    level: Level,
}

impl<'n> Finder<'n> {
    /// Prepares `needle`, which is borrowed. See [`Finder::into_owned`].
    #[inline]
    pub fn new(needle: &'n [u8]) -> Self {
        Self { needle: Cow::Borrowed(needle), probe: rarest(needle), level: Level::detect() }
    }

    /// The bytes this looks for.
    #[inline]
    pub fn needle(&self) -> &[u8] {
        &self.needle
    }

    /// The same finder with its own copy of the needle. This is the only
    /// function of the crate that allocates (once, unless already owned).
    pub fn into_owned(self) -> Finder<'static> {
        Finder { needle: Cow::Owned(self.needle.into_owned()), probe: self.probe, level: self.level }
    }

    /// The position of the first occurrence of the needle in `hay`. An empty
    /// needle occurs at 0 in every haystack.
    ///
    /// Takes time proportional to `hay.len()` at worst, whatever the needle,
    /// so neither can be chosen to make a search slow.
    #[inline]
    pub fn find(&self, hay: &[u8]) -> Option<usize> {
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if (2..=SHORT).contains(&self.needle.len()) && hay.len() >= self.needle.len() + 15 {
            return simd::find_neon(hay, &self.needle, &self.probe);
        }
        find_probed(self.level, hay, &self.needle, self.probe)
    }
}

#[inline]
fn find_probed(level: Level, hay: &[u8], needle: &[u8], probe: Probe) -> Option<usize> {
    if (2..=SHORT).contains(&needle.len()) {
        let accept = &mut |at| simd::matches_at(hay, at, needle);
        if let Some(found) = simd::search_wide::<false>(|_| level, hay, needle.len(), probe, accept) {
            return found;
        }
    }
    find_other(level, hay, needle, probe)
}

/// What is left: not inlined, so that callers stay small enough to inline.
#[inline(never)]
fn find_other(level: Level, hay: &[u8], needle: &[u8], probe: Probe) -> Option<usize> {
    match needle {
        [] => Some(0),
        [byte] => crate::find_byte(hay, *byte),
        _ if needle.len() <= SHORT => {
            simd::search::<false>(|_| level, hay, needle.len(), probe, |at| simd::matches_at(hay, at, needle))
        }
        _ => find_long(level, hay, needle, probe),
    }
}

/// Each false alarm may cost a comparison of the whole needle. While those
/// stay below about 8 bytes for each byte of haystack passed, carry on; past
/// that, let the Two-Way search do the rest.
#[inline(never)]
fn find_long(level: Level, hay: &[u8], needle: &[u8], probe: Probe) -> Option<usize> {
    let mut compared = 0usize;
    let mut gave_up = false;
    let at = simd::search::<false>(
        |_| level,
        hay,
        needle.len(),
        probe,
        |at| {
            if simd::matches_at(hay, at, needle) {
                return true;
            }
            compared = compared.saturating_add(needle.len());
            gave_up = compared / 8 > at.saturating_add(4 * needle.len());
            gave_up
        },
    )?;
    if !gave_up {
        return Some(at);
    }
    // `at` itself was compared and does not match.
    let rest = at + 1;
    two_way::find(hay.get(rest..)?, needle).map(|p| p + rest)
}

/// The two rarest bytes among the first 256 of the needle, by [`RANK`], at
/// different places. A needle of fewer than two bytes does not use them.
fn rarest(needle: &[u8]) -> Probe {
    let rank = |b: u8| RANK.get(usize::from(b)).copied().unwrap_or(0);
    // (rank, offset, byte), rarest first.
    let mut best = [(u8::MAX, 0, 0), (u8::MAX, 1, 0)];
    for (offset, &byte) in (0..=u8::MAX).zip(needle) {
        let this = (rank(byte), offset, byte);
        if this.0 < best[0].0 {
            best = [this, best[0]];
        } else if this.0 < best[1].0 {
            best[1] = this;
        }
    }
    Probe { offsets: best.map(|b| b.1), bytes: best.map(|b| b.2) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picks_the_rarest_bytes_at_different_places() {
        let p = rarest(b"see Qe~");
        assert_eq!((p.offsets, p.bytes), ([6, 4], *b"~Q"));
        let p = rarest(b"eeee");
        assert_eq!((p.offsets, p.bytes), ([0, 1], *b"ee"));
        let p = rarest(b"ab");
        assert_ne!(p.offsets[0], p.offsets[1]);
    }

    #[test]
    fn no_byte_is_listed_as_common_twice() {
        for (i, b) in COMMON.iter().enumerate() {
            assert!(!COMMON[..i].contains(b), "{:?}", *b as char);
        }
    }
}

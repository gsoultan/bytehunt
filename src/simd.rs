//! The vector code, and all of the crate's `unsafe`.
//!
//! One loop, [`scan`], is written once over the [`Simd`] trait and compiled
//! for each kind of vector: AVX2, SSE2 and NEON, and plain integers used as
//! vectors of 8 and 4 bytes. The integers serve other processors and, on all
//! of them, haystacks too short for a vector.
//!
//! [`search`] is the only way in. It is safe to call: it works out how many
//! starting positions the haystack has room for, and every load is of bytes
//! that belong to one of those positions.
#![allow(unsafe_code)]

/// Two bytes to look for, at two offsets from the start of a match. With
/// `SINGLE` searches only the first is used.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Probe {
    pub(crate) offsets: [u8; 2],
    pub(crate) bytes: [u8; 2],
}

/// `LANES` bytes handled at once.
trait Simd: Copy {
    const LANES: usize;
    /// Every lane set to `b`.
    fn splat(b: u8) -> Self;
    /// # Safety
    /// `LANES` bytes at `p` must be readable. `p` need not be aligned.
    unsafe fn load(p: *const u8) -> Self;
    /// Lanes that are equal become all ones, or keep a mark that
    /// [`Simd::mask`] sees; the others become zero.
    fn eq(self, other: Self) -> Self;
    fn and(self, other: Self) -> Self;
    fn or(self, other: Self) -> Self;
    /// One bit per lane marked by [`Simd::eq`], the first lane lowest. The
    /// bits are `64 / LANES` or fewer apart; see [`Simd::lane`].
    fn mask(self) -> u64;
    /// The lane of the lowest bit of a mask that is not zero.
    fn lane(mask: u64) -> usize;
}

/// Integers as vectors.
macro_rules! word {
    ($t:ty) => {
        impl Simd for $t {
            const LANES: usize = size_of::<$t>();
            #[inline(always)]
            fn splat(b: u8) -> Self {
                <$t>::from_ne_bytes([b; size_of::<$t>()])
            }
            #[inline(always)]
            unsafe fn load(p: *const u8) -> Self {
                // SAFETY: the caller's contract; unaligned reads are allowed.
                <$t>::from_le(unsafe { p.cast::<$t>().read_unaligned() })
            }
            #[inline(always)]
            fn eq(self, other: Self) -> Self {
                // The top bit of a byte of `x` or of `sum` is set unless
                // that byte of `x` is zero. No carry leaves a byte.
                const LOW: $t = <$t>::MAX / 255 * 0x7f;
                let x = self ^ other;
                let sum = (x & LOW).wrapping_add(LOW);
                !(sum | x | LOW)
            }
            #[inline(always)]
            fn and(self, other: Self) -> Self {
                self & other
            }
            #[inline(always)]
            fn or(self, other: Self) -> Self {
                self | other
            }
            #[inline(always)]
            fn mask(self) -> u64 {
                self as u64
            }
            #[inline(always)]
            fn lane(mask: u64) -> usize {
                (mask.trailing_zeros() / 8) as usize
            }
        }
    };
}
word!(u64);
word!(u32);

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{Probe, Simd};
    use std::arch::x86_64::*;

    /// SSE2, which every x86-64 processor has.
    impl Simd for __m128i {
        const LANES: usize = 16;
        #[inline(always)]
        fn splat(b: u8) -> Self {
            // SAFETY: SSE2 is part of x86-64.
            unsafe { _mm_set1_epi8(b as i8) }
        }
        #[inline(always)]
        unsafe fn load(p: *const u8) -> Self {
            // SAFETY: the caller's contract; `loadu` takes any alignment.
            unsafe { _mm_loadu_si128(p.cast()) }
        }
        #[inline(always)]
        fn eq(self, other: Self) -> Self {
            // SAFETY: SSE2 is part of x86-64.
            unsafe { _mm_cmpeq_epi8(self, other) }
        }
        #[inline(always)]
        fn and(self, other: Self) -> Self {
            // SAFETY: SSE2 is part of x86-64.
            unsafe { _mm_and_si128(self, other) }
        }
        #[inline(always)]
        fn or(self, other: Self) -> Self {
            // SAFETY: SSE2 is part of x86-64.
            unsafe { _mm_or_si128(self, other) }
        }
        #[inline(always)]
        fn mask(self) -> u64 {
            // SAFETY: SSE2 is part of x86-64.
            u64::from(unsafe { _mm_movemask_epi8(self) } as u32)
        }
        #[inline(always)]
        fn lane(mask: u64) -> usize {
            mask.trailing_zeros() as usize
        }
    }

    /// An AVX2 vector. Private to this module, and made only inside
    /// [`scan_avx2`], so holding one proves that the processor has AVX2.
    #[derive(Clone, Copy)]
    struct Avx2(__m256i);

    impl Simd for Avx2 {
        const LANES: usize = 32;
        #[inline(always)]
        fn splat(b: u8) -> Self {
            // SAFETY: only called from `scan_avx2`, which requires AVX2.
            Self(unsafe { _mm256_set1_epi8(b as i8) })
        }
        #[inline(always)]
        unsafe fn load(p: *const u8) -> Self {
            // SAFETY: the caller's contract, and AVX2 as for `splat`.
            Self(unsafe { _mm256_loadu_si256(p.cast()) })
        }
        #[inline(always)]
        fn eq(self, other: Self) -> Self {
            // SAFETY: an `Avx2` exists, so the processor has AVX2.
            Self(unsafe { _mm256_cmpeq_epi8(self.0, other.0) })
        }
        #[inline(always)]
        fn and(self, other: Self) -> Self {
            // SAFETY: an `Avx2` exists, so the processor has AVX2.
            Self(unsafe { _mm256_and_si256(self.0, other.0) })
        }
        #[inline(always)]
        fn or(self, other: Self) -> Self {
            // SAFETY: an `Avx2` exists, so the processor has AVX2.
            Self(unsafe { _mm256_or_si256(self.0, other.0) })
        }
        #[inline(always)]
        fn mask(self) -> u64 {
            // SAFETY: an `Avx2` exists, so the processor has AVX2.
            u64::from(unsafe { _mm256_movemask_epi8(self.0) } as u32)
        }
        #[inline(always)]
        fn lane(mask: u64) -> usize {
            mask.trailing_zeros() as usize
        }
    }

    /// [`super::scan`] with AVX2.
    ///
    /// # Safety
    /// As for `scan`, and the processor must have AVX2.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn scan_avx2<const SINGLE: bool>(
        hay: *const u8,
        starts: usize,
        probe: Probe,
        accept: &mut impl FnMut(usize) -> bool,
    ) -> Option<usize> {
        // SAFETY: the caller's contract.
        unsafe { super::scan::<Avx2, SINGLE>(hay, starts, probe, accept) }
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod arm {
    use super::Simd;
    use std::arch::aarch64::*;

    /// NEON, which every AArch64 target of Rust's standard library has.
    impl Simd for uint8x16_t {
        const LANES: usize = 16;
        #[inline(always)]
        fn splat(b: u8) -> Self {
            // SAFETY: NEON is part of AArch64.
            unsafe { vdupq_n_u8(b) }
        }
        #[inline(always)]
        unsafe fn load(p: *const u8) -> Self {
            // SAFETY: the caller's contract; `vld1q` takes any alignment.
            unsafe { vld1q_u8(p) }
        }
        #[inline(always)]
        fn eq(self, other: Self) -> Self {
            // SAFETY: NEON is part of AArch64.
            unsafe { vceqq_u8(self, other) }
        }
        #[inline(always)]
        fn and(self, other: Self) -> Self {
            // SAFETY: NEON is part of AArch64.
            unsafe { vandq_u8(self, other) }
        }
        #[inline(always)]
        fn or(self, other: Self) -> Self {
            // SAFETY: NEON is part of AArch64.
            unsafe { vorrq_u8(self, other) }
        }
        #[inline(always)]
        fn mask(self) -> u64 {
            // Narrow each lane to 4 bits, then keep one bit of the 4.
            // SAFETY: NEON is part of AArch64.
            let nibbles = unsafe {
                let n = vshrn_n_u16::<4>(vreinterpretq_u16_u8(self));
                vget_lane_u64::<0>(vreinterpret_u64_u8(n))
            };
            nibbles & 0x8888_8888_8888_8888
        }
        #[inline(always)]
        fn lane(mask: u64) -> usize {
            (mask.trailing_zeros() / 4) as usize
        }
    }
}

/// The first position marked in `mask`, whose lane 0 is `at`, that `accept`
/// takes. Always inlined: a call for each vector would cost more than the
/// vector's own work.
#[inline(always)]
fn first_accepted<S: Simd>(
    at: usize,
    mut mask: u64,
    accept: &mut impl FnMut(usize) -> bool,
) -> Option<usize> {
    while mask != 0 {
        let pos = at + S::lane(mask);
        if accept(pos) {
            return Some(pos);
        }
        mask &= mask - 1;
    }
    None
}

/// The first of the `starts` positions where the probe matches and `accept`
/// returns true. `accept` sees each matching position once, in order.
///
/// # Safety
/// `starts >= S::LANES`, and for each used offset `o` of the probe, the
/// `starts` bytes at `hay + o` must be readable.
#[inline(always)]
unsafe fn scan<S: Simd, const SINGLE: bool>(
    hay: *const u8,
    starts: usize,
    probe: Probe,
    accept: &mut impl FnMut(usize) -> bool,
) -> Option<usize> {
    debug_assert!(starts >= S::LANES);
    let [b0, b1] = probe.bytes.map(S::splat);
    let [o0, o1] = probe.offsets.map(usize::from);
    // Marks the positions `at..at + LANES` where the probe matches.
    let test = |at: usize| -> S {
        debug_assert!(at + S::LANES <= starts);
        // SAFETY: `at + LANES <= starts`, so both loads lie within the
        // `starts` bytes that the caller promises at each offset.
        unsafe {
            let first = S::load(hay.add(at + o0)).eq(b0);
            if SINGLE { first } else { first.and(S::load(hay.add(at + o1)).eq(b1)) }
        }
    };
    let mut at = 0;
    while starts - at >= 4 * S::LANES {
        let v = [test(at), test(at + S::LANES), test(at + 2 * S::LANES), test(at + 3 * S::LANES)];
        if v[0].or(v[1]).or(v[2].or(v[3])).mask() != 0 {
            for (i, v) in v.into_iter().enumerate() {
                if let Some(pos) = first_accepted::<S>(at + i * S::LANES, v.mask(), accept) {
                    return Some(pos);
                }
            }
        }
        at += 4 * S::LANES;
    }
    while starts - at >= S::LANES {
        if let Some(pos) = first_accepted::<S>(at, test(at).mask(), accept) {
            return Some(pos);
        }
        at += S::LANES;
    }
    if at < starts {
        // The last positions, in a vector that overlaps the one before it.
        // Positions already seen are dropped from its mask.
        let last = starts - S::LANES;
        let mut mask = test(last).mask();
        while mask != 0 && last + S::lane(mask) < at {
            mask &= mask - 1;
        }
        return first_accepted::<S>(last, mask, accept);
    }
    None
}

/// The first position of `hay` where a match of `len` bytes would fit, the
/// probe matches and `accept` returns true. `accept` sees each such position
/// once, in order.
///
/// Probe offsets must be less than `len`; if one is not, nothing is found.
#[inline(always)]
pub(crate) fn search<const SINGLE: bool>(
    hay: &[u8],
    len: usize,
    probe: Probe,
    mut accept: impl FnMut(usize) -> bool,
) -> Option<usize> {
    let [o0, o1] = probe.offsets.map(usize::from);
    if hay.len() < len || o0 >= len || o1 >= len {
        return None;
    }
    let starts = hay.len() - len + 1;
    let p = hay.as_ptr();
    let accept = &mut accept;

    // SAFETY, for every `scan` below: `starts` is at least the vector's
    // `LANES` by the test before it. For an offset `o < len`, the `starts`
    // bytes at `o` end at `o + hay.len() - len + 1 <= hay.len()`.
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::__m128i;
        if starts >= 32 && is_x86_feature_detected!("avx2") {
            // SAFETY: as above, and the processor has AVX2.
            return unsafe { x86::scan_avx2::<SINGLE>(p, starts, probe, accept) };
        }
        if starts >= 16 {
            // SAFETY: as above.
            return unsafe { scan::<__m128i, SINGLE>(p, starts, probe, accept) };
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if starts >= 16 {
        // SAFETY: as above.
        return unsafe { scan::<std::arch::aarch64::uint8x16_t, SINGLE>(p, starts, probe, accept) };
    }
    if starts >= 8 {
        // SAFETY: as above.
        return unsafe { scan::<u64, SINGLE>(p, starts, probe, accept) };
    }
    if starts >= 4 {
        // SAFETY: as above.
        return unsafe { scan::<u32, SINGLE>(p, starts, probe, accept) };
    }
    (0..starts).find(|&at| {
        let has = |o: usize, b: u8| hay.get(at + o) == Some(&b);
        has(o0, probe.bytes[0]) && (SINGLE || has(o1, probe.bytes[1])) && accept(at)
    })
}

/// Whether `hay` has `needle` at `at`. Unlike comparing slices, this does
/// not call the C library, which costs more than comparing a short needle.
#[inline(always)]
pub(crate) fn matches_at(hay: &[u8], at: usize, needle: &[u8]) -> bool {
    let n = needle.len();
    let Some(there) = hay.get(at..).and_then(|h| h.get(..n)) else { return false };
    let (a, b) = (there.as_ptr(), needle.as_ptr());
    // Compares `T` at the same place in both.
    #[inline(always)]
    unsafe fn same<T: PartialEq>(a: *const u8, b: *const u8, at: usize) -> bool {
        // SAFETY: the caller promises `at + size_of::<T>()` readable bytes at
        // both; `T` is an integer type, for which any bytes are valid.
        unsafe { a.add(at).cast::<T>().read_unaligned() == b.add(at).cast::<T>().read_unaligned() }
    }
    // SAFETY: `there` and `needle` are both `n` bytes long. Each comparison
    // of `k` bytes starts at `i` with `i + k <= n`, or at `n - k` with
    // `n >= k`.
    unsafe {
        if n >= 8 {
            let mut i = 0;
            while i + 8 < n {
                if !same::<u64>(a, b, i) {
                    return false;
                }
                i += 8;
            }
            same::<u64>(a, b, n - 8)
        } else if n >= 4 {
            same::<u32>(a, b, 0) && same::<u32>(a, b, n - 4)
        } else if n >= 2 {
            same::<u16>(a, b, 0) && same::<u16>(a, b, n - 2)
        } else {
            n == 0 || same::<u8>(a, b, 0)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The positions `scan` accepts, with a vector of type `S`.
    fn seen<S: Simd, const SINGLE: bool>(hay: &[u8], starts: usize, probe: Probe) -> Vec<usize> {
        let mut out = Vec::new();
        assert!(probe.offsets.iter().all(|&o| usize::from(o) + starts <= hay.len()));
        if starts >= S::LANES {
            // SAFETY: both conditions of `scan` were just checked.
            let end = unsafe {
                scan::<S, SINGLE>(hay.as_ptr(), starts, probe, &mut |p| {
                    out.push(p);
                    false
                })
            };
            assert_eq!(end, None);
        }
        out
    }

    /// Each kind of vector offers every matching position exactly once and in
    /// order, whichever of them this processor would normally choose.
    #[test]
    fn every_vector_offers_each_match_once_in_order() {
        fn one<S: Simd>(hay: &[u8], starts: usize, probe: Probe) {
            if starts < S::LANES {
                return;
            }
            let [o0, o1] = probe.offsets.map(usize::from);
            let first: Vec<usize> = (0..starts).filter(|&i| hay[i + o0] == probe.bytes[0]).collect();
            let both: Vec<usize> = first.iter().copied().filter(|&i| hay[i + o1] == probe.bytes[1]).collect();
            assert_eq!(seen::<S, true>(hay, starts, probe), first, "{} lanes", S::LANES);
            assert_eq!(seen::<S, false>(hay, starts, probe), both, "{} lanes", S::LANES);
        }
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        for len in 4..if cfg!(miri) { 90 } else { 400 } {
            // Values one apart, and a value with the top bit set.
            let hay: Vec<u8> = (0..len)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    [0u8, 1, 0x80, 0x81][(x >> 60) as usize & 3]
                })
                .collect();
            for (offsets, bytes) in [([0, 1], [0, 1]), ([2, 0], [0x80, 0x81]), ([3, 1], [1, 0x80])] {
                let probe = Probe { offsets, bytes };
                let starts = len - 3;
                one::<u32>(&hay, starts, probe);
                one::<u64>(&hay, starts, probe);
                #[cfg(target_arch = "x86_64")]
                one::<std::arch::x86_64::__m128i>(&hay, starts, probe);
                #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
                one::<std::arch::aarch64::uint8x16_t>(&hay, starts, probe);
            }
        }
    }

    #[test]
    fn a_probe_past_the_end_of_the_match_finds_nothing() {
        let probe = Probe { offsets: [0, 9], bytes: *b"aa" };
        assert_eq!(search::<false>(&[b'a'; 100], 5, probe, |_| true), None);
    }

    #[test]
    fn matches_at_compares_every_byte() {
        for n in 0..40usize {
            let needle: Vec<u8> = (0..n as u8).collect();
            let mut hay = vec![0xee; 3];
            hay.extend_from_slice(&needle);
            assert!(matches_at(&hay, 3, &needle));
            assert!(!matches_at(&hay, 4, &needle) || n == 0);
            assert!(!matches_at(&hay, usize::MAX, &needle));
            for i in 0..n {
                hay[3 + i] ^= 0x10;
                assert!(!matches_at(&hay, 3, &needle), "byte {i} of {n}");
                hay[3 + i] ^= 0x10;
            }
        }
    }
}

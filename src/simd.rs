//! The vector code, and all of the crate's `unsafe`.
//!
//! Two loops are written once over the [`Simd`] trait and compiled for each
//! kind of vector: `scan_wide` for AVX-512 and AVX2, and [`scan`] for SSE2
//! and NEON, and for plain integers used as vectors of 8 and 4 bytes. The
//! integers serve other processors and, on all of them, haystacks too short
//! for a vector.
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

/// The vectors to use. Holding one of the values proves that the processor
/// has them, since only [`Level::detect_for`] makes them, after checking.
/// `Avx512` stands for F, BW and AVX2.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Level(Kind);

#[derive(Clone, Copy, Debug)]
enum Kind {
    #[cfg(target_arch = "x86_64")]
    Avx512,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    /// What every processor of the target has.
    Baseline,
}

impl Level {
    /// The best vectors that this processor has.
    #[inline(always)]
    pub(crate) fn detect() -> Self {
        Self::detect_for(usize::MAX)
    }

    /// The same, without looking for vectors that are of no use for so few
    /// starting positions.
    #[inline(always)]
    pub(crate) fn detect_for(starts: usize) -> Self {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            // Processors with AVX-512 but not VBMI are those that lower their
            // clock when it is used.
            if starts >= x86::FAR
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512vbmi")
            {
                return Self(Kind::Avx512);
            }
            return Self(Kind::Avx2);
        }
        let _ = starts;
        Self(Kind::Baseline)
    }
}

/// `LANES` bytes handled at once.
trait Simd: Copy {
    const LANES: usize;
    /// Every lane set to `b`.
    fn splat(b: u8) -> Self;
    /// # Safety
    /// `LANES` bytes at `p` must be readable. `p` need not be aligned.
    unsafe fn load(p: *const u8) -> Self;
    /// Marks the lanes that are equal. How a mark looks is up to the type;
    /// only the functions below read it.
    fn eq(self, other: Self) -> Self;
    /// The lanes marked in both.
    fn and(self, other: Self) -> Self;
    /// The lanes marked in either.
    fn or(self, other: Self) -> Self;
    /// How many bits of a mask belong to a lane.
    const LANE_BITS: usize = 1;
    /// One bit per lane marked by [`Simd::eq`], the first lane lowest.
    fn mask(self) -> u64;
    /// Whether any lane is marked.
    #[inline(always)]
    fn any(self) -> bool {
        self.mask() != 0
    }
    /// The lane of the lowest bit of a mask that is not zero.
    fn lane(mask: u64) -> usize;
    /// How many vectors [`Simd::joined`] takes at once: 1, 2 or 4.
    const JOINED: usize = 1;
    /// The mask of `JOINED` vectors of `v`, from the `i`th on, as if they were
    /// one long vector. A branch to tell them apart would often be
    /// mispredicted.
    #[inline(always)]
    fn joined(v: &[Self; 4], i: usize) -> u64 {
        v.get(i).map_or(0, |v| v.mask())
    }
    /// [`Simd::lane`] for [`Simd::joined`].
    #[inline(always)]
    fn joined_lane(mask: u64) -> usize {
        if Self::JOINED == 1 { Self::lane(mask) } else { mask.trailing_zeros() as usize }
    }
}

/// Integers as vectors.
macro_rules! word {
    ($t:ty) => {
        impl Simd for $t {
            const LANES: usize = size_of::<$t>();
            const LANE_BITS: usize = 8;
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
        const JOINED: usize = 4;
        #[inline(always)]
        fn joined(v: &[Self; 4], i: usize) -> u64 {
            debug_assert!(i == 0);
            v[0].mask() | v[1].mask() << 16 | v[2].mask() << 32 | v[3].mask() << 48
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
        const JOINED: usize = 2;
        #[inline(always)]
        fn joined(v: &[Self; 4], i: usize) -> u64 {
            if i == 0 { v[0].mask() | v[1].mask() << 32 } else { v[2].mask() | v[3].mask() << 32 }
        }
    }

    /// An AVX-512 vector. Private to this module, and made only inside
    /// [`scan_avx512`], so holding one proves that the processor has it.
    ///
    /// Marked lanes are zero and the others are not, the reverse of the other
    /// vectors: comparing into mask registers is limited to one a cycle,
    /// while these operations are not, and only [`Simd::mask`] needs one.
    #[derive(Clone, Copy)]
    struct Avx512(__m512i);

    impl Simd for Avx512 {
        const LANES: usize = 64;
        #[inline(always)]
        fn splat(b: u8) -> Self {
            // SAFETY: only called from `scan_avx512`, which requires AVX-512.
            Self(unsafe { _mm512_set1_epi8(b as i8) })
        }
        #[inline(always)]
        unsafe fn load(p: *const u8) -> Self {
            // SAFETY: the caller's contract, and AVX-512 as for `splat`.
            Self(unsafe { _mm512_loadu_si512(p.cast()) })
        }
        #[inline(always)]
        fn eq(self, other: Self) -> Self {
            // SAFETY: an `Avx512` exists, so the processor has AVX-512.
            Self(unsafe { _mm512_xor_si512(self.0, other.0) })
        }
        #[inline(always)]
        fn and(self, other: Self) -> Self {
            // SAFETY: an `Avx512` exists, so the processor has AVX-512.
            Self(unsafe { _mm512_or_si512(self.0, other.0) })
        }
        #[inline(always)]
        fn or(self, other: Self) -> Self {
            // SAFETY: an `Avx512` exists, so the processor has AVX-512.
            Self(unsafe { _mm512_min_epu8(self.0, other.0) })
        }
        #[inline(always)]
        fn mask(self) -> u64 {
            // SAFETY: an `Avx512` exists, so the processor has AVX-512.
            unsafe { _mm512_testn_epi8_mask(self.0, self.0) }
        }
        #[inline(always)]
        fn lane(mask: u64) -> usize {
            mask.trailing_zeros() as usize
        }
    }

    /// The fewest starting positions for which AVX-512 is worth its start.
    pub(super) const FAR: usize = 512;

    /// How many starting positions [`scan_avx512`] tests with AVX2.
    const NEAR: usize = 256;

    /// [`super::scan_wide`] with AVX-512, after a start with AVX2, which finds a
    /// match that is near sooner: its masks take fewer cycles to make.
    ///
    /// # Safety
    /// As for `scan_wide`, `starts` must be at least [`FAR`], and the processor
    /// must have AVX2 and AVX-512 F and BW.
    #[target_feature(enable = "avx2,avx512f,avx512bw")]
    pub(super) unsafe fn scan_avx512<const SINGLE: bool>(
        hay: *const u8,
        starts: usize,
        probe: Probe,
        accept: &mut impl FnMut(usize) -> bool,
    ) -> Option<usize> {
        // SAFETY: the caller's contract, which leaves room for `NEAR` starts
        // and for `starts - NEAR` from there.
        unsafe {
            if let Some(pos) = super::scan_wide::<Avx2, SINGLE>(hay, NEAR, probe, accept) {
                return Some(pos);
            }
            let far = &mut |pos| accept(pos + NEAR);
            super::scan_wide::<Avx512, SINGLE>(hay.add(NEAR), starts - NEAR, probe, far).map(|pos| pos + NEAR)
        }
    }

    /// [`super::scan_wide`] with AVX2.
    ///
    /// # Safety
    /// As for `scan_wide`, and the processor must have AVX2.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn scan_avx2<const SINGLE: bool>(
        hay: *const u8,
        starts: usize,
        probe: Probe,
        accept: &mut impl FnMut(usize) -> bool,
    ) -> Option<usize> {
        // SAFETY: the caller's contract.
        unsafe { super::scan_wide::<Avx2, SINGLE>(hay, starts, probe, accept) }
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod arm {
    use super::Simd;
    use std::arch::aarch64::*;

    /// NEON, which every AArch64 target of Rust's standard library has.
    impl Simd for uint8x16_t {
        const LANES: usize = 16;
        const LANE_BITS: usize = 4;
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
        fn any(self) -> bool {
            // SAFETY: NEON is part of AArch64.
            unsafe { vgetq_lane_u64::<0>(vreinterpretq_u64_u8(vpmaxq_u8(self, self))) != 0 }
        }
        #[inline(always)]
        fn lane(mask: u64) -> usize {
            (mask.trailing_zeros() / 4) as usize
        }
        const JOINED: usize = 4;
        #[inline(always)]
        fn joined(v: &[Self; 4], i: usize) -> u64 {
            debug_assert!(i == 0);
            // Keep a different bit of each lane of eight, then add neighbours
            // until each eight lanes are one byte.
            const BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
            // SAFETY: NEON is part of AArch64, and `BITS` has 16 bytes.
            unsafe {
                let bits = vld1q_u8(BITS.as_ptr());
                let a = vpaddq_u8(vandq_u8(v[0], bits), vandq_u8(v[1], bits));
                let b = vpaddq_u8(vandq_u8(v[2], bits), vandq_u8(v[3], bits));
                let ab = vpaddq_u8(a, b);
                vgetq_lane_u64::<0>(vreinterpretq_u64_u8(vpaddq_u8(ab, ab)))
            }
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

/// The bits of a mask of `S` that belong to lanes from `lane` on.
#[inline(always)]
fn from_lane<S: Simd>(lane: usize) -> u64 {
    if lane < S::LANES { u64::MAX << (lane * S::LANE_BITS) } else { 0 }
}

/// Marks the lanes where `first` holds the first of `bytes` and, unless
/// `SINGLE`, `second` holds the second.
///
/// # Safety
/// `LANES` bytes must be readable at both.
#[inline(always)]
unsafe fn marks<S: Simd, const SINGLE: bool>(first: *const u8, second: *const u8, bytes: [S; 2]) -> S {
    // SAFETY: the caller's contract.
    unsafe {
        let m = S::load(first).eq(bytes[0]);
        if SINGLE { m } else { m.and(S::load(second).eq(bytes[1])) }
    }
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
    probe: &Probe,
    accept: &mut impl FnMut(usize) -> bool,
) -> Option<usize> {
    debug_assert!(starts >= S::LANES);
    let n = S::LANES;
    let bytes = [S::splat(probe.bytes[0]), S::splat(probe.bytes[1])];
    let [o0, o1] = [usize::from(probe.offsets[0]), usize::from(probe.offsets[1])];
    // The marks of the vector at `$at`.
    macro_rules! at {
        ($at:expr) => {{
            let at: usize = $at;
            debug_assert!(at + n <= starts);
            // SAFETY: `at + LANES <= starts`, so both loads lie within the
            // `starts` bytes that the caller promises at each offset.
            unsafe { marks::<S, SINGLE>(hay.add(o0 + at), hay.add(o1 + at), bytes) }
        }};
    }
    let mut at = 0;
    if SINGLE {
        // One byte is often a delimiter that is near: look there first.
        if let Some(pos) = first_accepted::<S>(0, at!(0).mask(), accept) {
            return Some(pos);
        }
        at = n;
    }
    while starts - at >= 4 * n {
        let v = [at!(at), at!(at + n), at!(at + 2 * n), at!(at + 3 * n)];
        if v[0].or(v[1]).or(v[2].or(v[3])).any() {
            let mut i = 0;
            while i < 4 {
                let mut mask = S::joined(&v, i);
                while mask != 0 {
                    let pos = at + i * n + S::joined_lane(mask);
                    if accept(pos) {
                        return Some(pos);
                    }
                    mask &= mask - 1;
                }
                i += S::JOINED;
            }
        }
        at += 4 * n;
    }
    while starts - at >= n {
        if let Some(pos) = first_accepted::<S>(at, at!(at).mask(), accept) {
            return Some(pos);
        }
        at += n;
    }
    if at < starts {
        // The last positions, in a vector that overlaps the one before it.
        let last = starts - n;
        let mask = at!(last).mask() & from_lane::<S>(at - last);
        return first_accepted::<S>(last, mask, accept);
    }
    None
}

/// The first position of `needle` in `hay`, with NEON, or `None` also if the
/// haystack has room for fewer than 16 positions. A function of its own so
/// that callers stay small. Takes the probe by reference because loading a
/// byte into every lane from memory is faster than from a register.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline(never)]
pub(crate) fn find_neon(hay: &[u8], needle: &[u8], probe: &Probe) -> Option<usize> {
    let len = needle.len();
    let starts = hay.len().checked_sub(len)? + 1;
    if starts < 16 || probe.offsets.iter().any(|&o| usize::from(o) >= len) {
        return None;
    }
    let accept = &mut |at| matches_at(hay, at, needle);
    // SAFETY: `starts >= 16`, and for an offset `o < len`, the `starts` bytes
    // at `o` end at `o + hay.len() - len + 1 <= hay.len()`.
    unsafe { scan::<std::arch::aarch64::uint8x16_t, false>(hay.as_ptr(), starts, probe, accept) }
}

/// [`scan`] for long vectors, of which a few cover a short haystack. Tests
/// the start one vector at a time, and the end without branching on how long
/// it is. With 16-byte vectors that is slower than the plain loop.
///
/// # Safety
/// As for [`scan`].
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn scan_wide<S: Simd, const SINGLE: bool>(
    hay: *const u8,
    starts: usize,
    probe: Probe,
    accept: &mut impl FnMut(usize) -> bool,
) -> Option<usize> {
    debug_assert!(starts >= S::LANES);
    let n = S::LANES;
    let bytes = probe.bytes.map(S::splat);
    let [o0, o1] = probe.offsets.map(usize::from);
    // Tests the four vectors from `$at` on, with a single branch if nothing
    // matches, and skips positions before `$seen`. A macro, since a closure
    // might not be inlined, and then could not use the instructions that `S`
    // stands for.
    macro_rules! block {
        ($at:expr, $seen:expr) => {{
            let at: usize = $at;
            debug_assert!(at + 4 * n <= starts);
            // SAFETY: `at + 4 * LANES <= starts`, so all loads lie within the
            // `starts` bytes that the caller promises at each offset.
            let v = unsafe {
                let (first, second) = (hay.add(o0 + at), hay.add(o1 + at));
                [
                    marks::<S, SINGLE>(first, second, bytes),
                    marks::<S, SINGLE>(first.add(n), second.add(n), bytes),
                    marks::<S, SINGLE>(first.add(2 * n), second.add(2 * n), bytes),
                    marks::<S, SINGLE>(first.add(3 * n), second.add(3 * n), bytes),
                ]
            };
            if v[0].or(v[1]).or(v[2].or(v[3])).any() {
                let mut i = 0;
                while i < 4 {
                    let mut mask = S::joined(&v, i);
                    while mask != 0 {
                        let pos = at + i * n + S::joined_lane(mask);
                        if pos >= $seen && accept(pos) {
                            return Some(pos);
                        }
                        mask &= mask - 1;
                    }
                    i += S::JOINED;
                }
            }
        }};
    }
    // The marks of the vector at `$at`.
    macro_rules! at {
        ($at:expr) => {{
            let at: usize = $at;
            debug_assert!(at + n <= starts);
            // SAFETY: as in `block`.
            unsafe { marks::<S, SINGLE>(hay.add(o0 + at), hay.add(o1 + at), bytes) }
        }};
    }
    // Returns if a match starts in the marks `$v` of the vector at `$at`, not
    // before `$seen`.
    macro_rules! accept {
        ($v:expr, $at:expr, $seen:expr) => {{
            let at: usize = $at;
            let mask = $v.mask() & from_lane::<S>(usize::saturating_sub($seen, at));
            if let Some(pos) = first_accepted::<S>(at, mask, accept) {
                return Some(pos);
            }
        }};
    }
    // The start one vector at a time, since many matches are there.
    accept!(at!(0), 0, 0);
    if starts <= 2 * n {
        if starts > n {
            accept!(at!(starts - n), starts - n, n);
        }
        return None;
    }
    // The last two vectors, which may overlap what is done.
    let last = starts - n;
    let before = last - n;
    // The vector to test together with them, the positions done before that
    // vector, and those done before the last two.
    let (extra, seen);
    if starts < 4 * n {
        extra = (n, n);
        seen = 2 * n;
    } else {
        accept!(at!(n), n, n);
        accept!(at!(2 * n), 2 * n, 2 * n);
        accept!(at!(3 * n), 3 * n, 3 * n);
        let mut done = 4 * n;
        let mut at = done;
        if starts >= 16 * n {
            // Step back to where the first load of each vector is aligned:
            // loads across cache lines cost twice as much.
            at -= hay.addr().wrapping_add(o0) % n;
        }
        while starts - at >= 4 * n {
            block!(at, done);
            at += 4 * n;
            done = at;
        }
        if done == starts {
            return None;
        }
        if starts - done > 2 * n {
            block!(starts - 4 * n, done);
            return None;
        }
        extra = (before, done);
        seen = done.max(before + n);
    }
    // Haystacks are often short lines of varying length, so this does not
    // branch on how much is left.
    let v = [at!(extra.0), at!(before), at!(last)];
    if v[0].or(v[1]).or(v[2]).any() {
        accept!(v[0], extra.0, extra.1);
        accept!(v[1], before, seen);
        accept!(v[2], last, seen);
    }
    None
}

/// [`search`] with the widest vectors, or `None` if the haystack is too short
/// for them or the processor has none beyond those of every processor of its
/// kind. Small enough to inline: it only decides which function to call.
#[inline(always)]
pub(crate) fn search_wide<const SINGLE: bool>(
    level: impl FnOnce(usize) -> Level,
    hay: &[u8],
    len: usize,
    probe: Probe,
    accept: &mut impl FnMut(usize) -> bool,
) -> Option<Option<usize>> {
    #[cfg(target_arch = "x86_64")]
    {
        let [o0, o1] = probe.offsets.map(usize::from);
        // One more than the last position where a match fits.
        let starts = hay.len().checked_sub(len)? + 1;
        if starts < 32 || o0 >= len || o1 >= len {
            return None;
        }
        match level(starts).0 {
            Kind::Avx512 if starts >= x86::FAR => {
                // SAFETY: `starts` is large enough, `level` proves that the
                // processor has the instructions, and for an offset
                // `o < len`, the `starts` bytes at `o` end at
                // `o + hay.len() - len + 1 <= hay.len()`.
                return Some(unsafe { x86::scan_avx512::<SINGLE>(hay.as_ptr(), starts, probe, accept) });
            }
            Kind::Avx512 | Kind::Avx2 => {
                // SAFETY: as above, with 32 starts or more. `Avx512` proves
                // AVX2 too.
                return Some(unsafe { x86::scan_avx2::<SINGLE>(hay.as_ptr(), starts, probe, accept) });
            }
            Kind::Baseline => {}
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (level, hay, len, probe, accept);
    None
}

/// The first position of `hay` where a match of `len` bytes would fit, the
/// probe matches and `accept` returns true. `accept` sees each such position
/// once, in order.
///
/// Probe offsets must be less than `len`; if one is not, nothing is found.
#[inline(always)]
pub(crate) fn search<const SINGLE: bool>(
    level: impl FnOnce(usize) -> Level,
    hay: &[u8],
    len: usize,
    probe: Probe,
    mut accept: impl FnMut(usize) -> bool,
) -> Option<usize> {
    let accept = &mut accept;
    if let Some(found) = search_wide::<SINGLE>(level, hay, len, probe, accept) {
        return found;
    }
    let [o0, o1] = probe.offsets.map(usize::from);
    if hay.len() < len || o0 >= len || o1 >= len {
        return None;
    }
    let starts = hay.len() - len + 1;
    let p = hay.as_ptr();

    // SAFETY, for every `scan` below: `starts` is at least the vector's
    // `LANES` by the test before it. For an offset `o < len`, the `starts`
    // bytes at `o` end at `o + hay.len() - len + 1 <= hay.len()`.
    #[cfg(target_arch = "x86_64")]
    if starts >= 16 {
        // SAFETY: as above.
        return unsafe { scan::<std::arch::x86_64::__m128i, SINGLE>(p, starts, &probe, accept) };
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if starts >= 16 {
        // SAFETY: as above.
        return unsafe { scan::<std::arch::aarch64::uint8x16_t, SINGLE>(p, starts, &probe, accept) };
    }
    if starts >= 8 {
        // SAFETY: as above.
        return unsafe { scan::<u64, SINGLE>(p, starts, &probe, accept) };
    }
    if starts >= 4 {
        // SAFETY: as above.
        return unsafe { scan::<u32, SINGLE>(p, starts, &probe, accept) };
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
                scan::<S, SINGLE>(hay.as_ptr(), starts, &probe, &mut |p| {
                    out.push(p);
                    false
                })
            };
            assert_eq!(end, None);
        }
        out
    }

    /// [`seen`] for the vectors that not every processor has. The caller has
    /// checked for them and that there are enough `starts`.
    #[cfg(target_arch = "x86_64")]
    fn seen_x86<const SINGLE: bool>(avx512: bool, hay: &[u8], starts: usize, probe: Probe) -> Vec<usize> {
        let mut out = Vec::new();
        assert!(probe.offsets.iter().all(|&o| usize::from(o) + starts <= hay.len()));
        let mut all = |p| {
            out.push(p);
            false
        };
        // SAFETY: just checked, here and by the caller.
        let end = unsafe {
            if avx512 {
                x86::scan_avx512::<SINGLE>(hay.as_ptr(), starts, probe, &mut all)
            } else {
                x86::scan_avx2::<SINGLE>(hay.as_ptr(), starts, probe, &mut all)
            }
        };
        assert_eq!(end, None);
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
            #[cfg(target_arch = "x86_64")]
            for (wide, min) in [(false, 32), (true, x86::FAR)] {
                let level = Level::detect().0;
                let has = if wide { matches!(level, Kind::Avx512) } else { !matches!(level, Kind::Baseline) };
                if has && starts >= min {
                    assert_eq!(seen_x86::<true>(wide, hay, starts, probe), first, "AVX-512: {wide}");
                    assert_eq!(seen_x86::<false>(wide, hay, starts, probe), both, "AVX-512: {wide}");
                }
            }
            assert_eq!(seen::<S, false>(hay, starts, probe), both, "{} lanes", S::LANES);
        }
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        // The longer ones reach the aligned loop of the widest vectors.
        let long = (500..1800).step_by(if cfg!(miri) { 409 } else { 3 });
        for len in (4..if cfg!(miri) { 90 } else { 400 }).chain(long) {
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
        assert_eq!(search::<false>(Level::detect_for, &[b'a'; 100], 5, probe, |_| true), None);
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

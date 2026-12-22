//! Helpers shared by the integration tests.
#![allow(dead_code)]

/// The definition of a correct answer: try every position in order.
pub fn naive(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

/// A small deterministic generator (xorshift64*), so failures repeat.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    pub fn below(&mut self, n: usize) -> usize {
        ((self.next() >> 32) as usize) % n.max(1)
    }

    /// `len` bytes from an alphabet of `letters` letters.
    pub fn bytes(&mut self, len: usize, letters: usize) -> Vec<u8> {
        (0..len).map(|_| b'a'.wrapping_add(self.below(letters) as u8)).collect()
    }
}

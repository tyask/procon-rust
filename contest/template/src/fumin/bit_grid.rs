#![allow(dead_code)]

use super::pt::Pt;
use crate::common::us;

// CAP(fumin::pt)

/// 長方形の盤面上のマス集合。Pt の x は行、y は列。
///
/// 1 行を ceil(w / 64) 語に分け、各語の下位ビットから右へ詰める。
/// 行末の余りを常に 0 に保つことで、上下移動と集合演算を語単位で行える。
/// 行ごとの余白は必要だが、幅が 64 を超えても同じ API で扱える。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct BitGrid {
    h: us,
    w: us,
    stride: us,
    words: Vec<u64>,
}

impl BitGrid {
    pub fn new(h: us, w: us) -> Self {
        let stride = w.div_ceil(64);
        Self {
            h,
            w,
            stride,
            words: vec![0; h.checked_mul(stride).expect("BitGrid too large")],
        }
    }

    pub fn full(h: us, w: us) -> Self {
        let mut grid = Self::new(h, w);
        grid.words.fill(u64::MAX);
        grid.mask_padding();
        grid
    }

    pub fn from_points(h: us, w: us, points: impl IntoIterator<Item = Pt<us>>) -> Self {
        let mut grid = Self::new(h, w);
        for p in points {
            grid.set(p, true);
        }
        grid
    }

    pub fn h(&self) -> us {
        self.h
    }

    pub fn w(&self) -> us {
        self.w
    }

    /// 盤外への書き込みはパニックする。
    pub fn set(&mut self, p: Pt<us>, flag: bool) {
        assert!(p.x < self.h && p.y < self.w, "point outside BitGrid");
        let word = &mut self.words[p.x * self.stride + p.y / 64];
        let bit = 1u64 << (p.y % 64);
        if flag {
            *word |= bit;
        } else {
            *word &= !bit;
        }
    }

    /// Pt::next で盤外に出た場合も false を返す。
    pub fn contains(&self, p: Pt<us>) -> bool {
        p.x < self.h
            && p.y < self.w
            && self.words[p.x * self.stride + p.y / 64] >> (p.y % 64) & 1 != 0
    }

    pub fn count_ones(&self) -> us {
        self.words.iter().map(|w| w.count_ones() as us).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.words.iter().all(|&w| w == 0)
    }

    /// 集合に含まれるマスを行、列の昇順に列挙する。
    pub fn iter_ones(&self) -> impl Iterator<Item = Pt<us>> + '_ {
        // 行ごとに区切り、語の添字から行・列を求める除算を省く。
        // 幅 0 では words が空なので、チャンク幅を 1 にしても何も列挙しない。
        self.words
            .chunks(self.stride.max(1))
            .enumerate()
            .flat_map(|(x, row)| {
                row.iter()
                    .copied()
                    .enumerate()
                    .flat_map(move |(k, mut bits)| {
                        std::iter::from_fn(move || {
                            if bits == 0 {
                                return None;
                            }
                            let col = k * 64 + bits.trailing_zeros() as us;
                            bits &= bits - 1;
                            Some(Pt::of(x, col))
                        })
                    })
            })
    }

    fn mask_padding(&mut self) {
        let tail = self.w % 64;
        if tail != 0 {
            let mask = (1u64 << tail) - 1;
            for row in self.words.chunks_mut(self.stride) {
                row[self.stride - 1] &= mask;
            }
        }
    }

    fn combine(&self, other: &Self, op: impl Fn(u64, u64) -> u64) -> Self {
        assert_eq!(
            (self.h, self.w),
            (other.h, other.w),
            "BitGrid shape mismatch"
        );
        let mut out = self.clone();
        for (a, &b) in out.words.iter_mut().zip(&other.words) {
            *a = op(*a, b);
        }
        out
    }

    pub fn intersection(&self, other: &Self) -> Self {
        self.combine(other, |a, b| a & b)
    }

    pub fn union(&self, other: &Self) -> Self {
        self.combine(other, |a, b| a | b)
    }

    pub fn complement(&self) -> Self {
        let mut out = self.clone();
        for bits in &mut out.words {
            *bits = !*bits;
        }
        out.mask_padding();
        out
    }

    /// 各マスの上下左右の和集合。元の集合のマスも、別のマスに隣接すれば含む。
    pub fn adj4(&self) -> Self {
        self.adjacent(false)
    }

    /// 斜めも含む 8 近傍の和集合。
    pub fn adj8(&self) -> Self {
        self.adjacent(true)
    }

    fn adjacent(&self, diagonal: bool) -> Self {
        let mut out = Self::new(self.h, self.w);
        let stride = self.stride;
        for x in 0..self.h {
            let start = x * stride;
            let end = start + stride;
            for i in start..end {
                let bits = self.words[i];
                // 左右の語から桁あふれを受け取る。行の境界では受け取らない。
                let mut sides = (bits << 1) | (bits >> 1);
                if i > start {
                    sides |= self.words[i - 1] >> 63;
                }
                if i + 1 < end {
                    sides |= self.words[i + 1] << 63;
                }
                out.words[i] |= sides;
                let vertical = if diagonal { bits | sides } else { bits };
                if x > 0 {
                    out.words[i - stride] |= vertical;
                }
                if x + 1 < self.h {
                    out.words[i + stride] |= vertical;
                }
            }
        }
        out.mask_padding();
        out
    }

    /// 盤内で集合の外側にあり、集合に上下左右で接するマス。
    pub fn boundary(&self) -> Self {
        let mut out = self.adj4();
        for (bits, &inside) in out.words.iter_mut().zip(&self.words) {
            *bits &= !inside;
        }
        out
    }

    /// self のうち通行可能な全マスを始点とする。passable 内を上下左右に
    /// 移動して到達できるマスを、始点も含めて返す。盤面の形は揃えること。
    pub fn flood_fill(&self, passable: &Self) -> Self {
        let mut reached = self.intersection(passable);
        reached.spread(passable);
        reached
    }

    /// 4 近傍で連結かを判定する。空集合も true。
    pub fn is_connected(&self) -> bool {
        let Some(start) = self.iter_ones().next() else {
            return true;
        };
        let mut reached = Self::from_points(self.h, self.w, [start]);
        reached.spread(self);
        reached == *self
    }

    // 距離は不要なので、語内の左右移動を先にすべて済ませる。
    // 更新された語だけを再処理し、長い一本道でも毎歩の全盤面走査を避ける。
    fn spread(&mut self, passable: &Self) {
        let stride = self.stride;
        let len = self.words.len();
        let power_of_two = stride.is_power_of_two();
        let mut stack = Vec::with_capacity(len);
        stack.extend((0..len).filter(|&i| self.words[i] != 0));
        while let Some(i) = stack.pop() {
            let mut bits = self.words[i];
            loop {
                let next = bits | (((bits << 1) | (bits >> 1)) & passable.words[i]);
                if next == bits {
                    break;
                }
                bits = next;
            }
            self.words[i] = bits;

            let mut visit = |j: us, mask: u64| {
                let added = mask & passable.words[j] & !self.words[j];
                if added != 0 {
                    self.words[j] |= added;
                    stack.push(j);
                }
            };
            if i >= stride {
                visit(i - stride, bits);
            }
            if i + stride < len {
                visit(i + stride, bits);
            }
            // 幅 64 以下なら左右の伝播は語内で完了している。
            if stride == 1 {
                continue;
            }
            // 行をまたぐ左右移動を防ぐ。1 行の語数が 2 の累乗なら下位ビットだけで判定できる。
            let col = if power_of_two {
                i & (stride - 1)
            } else {
                i % stride
            };
            if col > 0 {
                visit(i - 1, bits << 63);
            }
            if col + 1 < stride {
                visit(i + 1, bits >> 63);
            }
        }
    }
}

// CAP(IGNORE_BELOW)
#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};

    #[test]
    fn points_and_set_operations() {
        let a = Pt::of(0, 127);
        let b = Pt::of(1, 0);
        let mut grid = BitGrid::from_points(2, 129, [b, a, b]);
        assert_eq!(grid.iter_ones().collect::<Vec<_>>(), [a, b]);
        assert_eq!(grid.count_ones(), 2);
        assert!(!grid.contains(Pt::of(0, 129)));
        assert!(!grid.contains(Pt::of(us::MAX, 0)));
        grid.set(b, false);
        assert_eq!(grid.iter_ones().collect::<Vec<_>>(), [a]);
        let other = grid.complement();
        assert_eq!(other.count_ones(), 257);
        assert_eq!(grid.union(&other), BitGrid::full(2, 129));
        assert!(grid.intersection(&other).is_empty());
    }

    #[test]
    fn empty_and_single_cell() {
        for (h, w) in [(0, 0), (1, 0), (0, 3)] {
            let empty = BitGrid::full(h, w);
            assert!(empty.is_empty());
            assert_eq!(empty.iter_ones().next(), None);
            assert!(empty.is_connected());
            assert_eq!(empty.adj8(), empty);
            assert_eq!(empty.flood_fill(&empty), empty);
        }
        let one = BitGrid::full(1, 1);
        assert!(one.is_connected());
        assert!(one.adj4().is_empty());
        assert!(one.adj8().is_empty());
    }

    #[test]
    fn fill_across_words_but_not_rows_or_blocked_cells() {
        let mut passable = BitGrid::full(1, 195);
        passable.set(Pt::of(0, 129), false);
        let first = BitGrid::from_points(1, 195, [Pt::of(0, 100), Pt::of(0, 129)]);
        let reached = first.flood_fill(&passable);
        assert_eq!(reached.count_ones(), 129);
        assert!(reached.is_connected());
        assert!(!passable.is_connected());
        assert_eq!(
            reached.boundary().iter_ones().collect::<Vec<_>>(),
            [Pt::of(0, 129)]
        );
        // 行末の bit 63 と次の行の bit 0 は、語が隣り合っても接続しない。
        for w in [64, 128, 192, 256] {
            let ends = BitGrid::from_points(2, w, [Pt::of(0, w - 1), Pt::of(1, 0)]);
            assert!(!ends.is_connected());
        }
    }

    #[test]
    fn compare_to_pointwise_neighbors_and_search() {
        let mut rng = rand_pcg::Pcg64Mcg::seed_from_u64(61);
        for w in [1, 2, 7, 63, 64, 65, 127, 128, 129, 192, 204, 256, 257] {
            let h = 7;
            let points = || Pt::iter(0..h, 0..w);
            for _ in 0..10 {
                let starts = BitGrid::from_points(h, w, points().filter(|_| rng.random_bool(0.08)));
                let open = BitGrid::from_points(h, w, points().filter(|_| rng.random_bool(0.7)));
                assert!(starts
                    .iter_ones()
                    .eq(points().filter(|&p| starts.contains(p))));
                let adj4 = starts.adj4();
                let adj8 = starts.adj8();
                let boundary = starts.boundary();
                for p in points() {
                    let near = p.iter_next_4d().any(|q| starts.contains(q));
                    assert_eq!(adj4.contains(p), near);
                    assert_eq!(
                        adj8.contains(p),
                        p.iter_next_8d().any(|q| starts.contains(q))
                    );
                    assert_eq!(boundary.contains(p), near && !starts.contains(p));
                }
                let mut stack: Vec<_> = points().filter(|&p| starts.contains(p)).collect();
                let mut reached = BitGrid::new(h, w);
                while let Some(p) = stack.pop() {
                    if open.contains(p) && !reached.contains(p) {
                        reached.set(p, true);
                        stack.extend(p.iter_next_4d());
                    }
                }
                assert_eq!(starts.flood_fill(&open), reached);
            }
        }
    }

    #[test]
    #[should_panic(expected = "BitGrid shape mismatch")]
    fn fill_requires_same_shape_even_with_same_stride() {
        BitGrid::new(2, 2).flood_fill(&BitGrid::full(2, 4));
    }
}

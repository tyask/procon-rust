#![allow(dead_code)]

use super::pt::{Dir, Pt};
use crate::common::us;
use std::convert::TryInto;

// CAP(fumin::pt)

/// 壁が固定された長方形の盤面。座標は (行, 列)、方向は Dir::VAL4 に限る。
/// 各マスの移動先と直進の終点を O(HW) で前計算し、各操作を O(1) で引ける。
#[derive(Clone, Debug)]
pub struct WallGrid {
    height: us,
    width: us,
    // 壁にぶつかる方向には自分自身の ID を入れる。
    next: Vec<[us; 4]>,
    stop: Vec<[us; 4]>,
}

impl WallGrid {
    /// AHC の壁入力から構築する。v は H 行 W-1 列の右壁、h は H-1 行 W 列の下壁。
    /// proconio の Chars / Bytes、数値 0 / 1、bool に対応する。1 または true が壁。
    pub fn new<T: Copy + TryInto<u8>>(height: us, width: us, v: &[Vec<T>], h: &[Vec<T>]) -> Self {
        assert!(v.len() == height && v.iter().all(|r| r.len() + 1 == width));
        assert!(h.len() + 1 == height && h.iter().all(|r| r.len() == width));
        Self::from_fn(height, width, |p, d| {
            let bit = if d == Dir::R {
                v[p.x][p.y]
            } else {
                h[p.x][p.y]
            };
            match bit.try_into().ok() {
                Some(0 | b'0') => false,
                Some(1 | b'1') => true,
                _ => panic!("wall must be 0 or 1"),
            }
        })
    }

    /// 外周だけが壁の盤面を作る。
    pub fn open(height: us, width: us) -> Self {
        Self::from_fn(height, width, |_, _| false)
    }

    /// 各内部辺について、左または上のマスから右壁・下壁を一度ずつ判定する。
    /// 例えば障害物マスを除く場合は `|p, d| blocked[p] || blocked[p.next(d)]` を渡す。
    pub fn from_fn(height: us, width: us, mut wall: impl FnMut(Pt<us>, Dir) -> bool) -> Self {
        assert!(height > 0 && width > 0);
        let n = height.checked_mul(width).unwrap();
        let mut next: Vec<_> = (0..n).map(|id| [id; 4]).collect();
        for p in Pt::iter(0..height, 0..width) {
            let id = p.x * width + p.y;
            for d in [Dir::R, Dir::D] {
                let q = p.next(d);
                if q.x < height && q.y < width && !wall(p, d) {
                    let to = q.x * width + q.y;
                    next[id][d.id()] = to;
                    next[to][d.rev().id()] = id;
                }
            }
        }

        // 左と上は ID が小さい側、右と下は大きい側から埋める。
        // 1 マス先の終点が確定済みなので、長い通路でも各辺を見るのは定数回。
        let mut stop = next.clone();
        for i in 0..n {
            for d in Dir::VAL4 {
                let id = if matches!(d, Dir::L | Dir::U) {
                    i
                } else {
                    n - 1 - i
                };
                let k = d.id();
                stop[id][k] = stop[next[id][k]][k];
            }
        }
        Self {
            height,
            width,
            next,
            stop,
        }
    }

    pub fn len(&self) -> us {
        self.next.len()
    }

    pub fn id(&self, p: Pt<us>) -> us {
        assert!(p.x < self.height && p.y < self.width);
        p.x * self.width + p.y
    }

    pub fn point(&self, id: us) -> Pt<us> {
        assert!(id < self.len());
        Pt::of(id / self.width, id % self.width)
    }

    pub fn is_wall(&self, p: Pt<us>, d: Dir) -> bool {
        let id = self.id(p);
        self.next[id][d.id()] == id
    }

    /// 1 マス移動する。外周を含めて壁があれば None。
    pub fn next(&self, p: Pt<us>, d: Dir) -> Option<Pt<us>> {
        let id = self.id(p);
        let to = self.next[id][d.id()];
        (to != id).then(|| self.point(to))
    }

    /// BFS に渡せる (移動先 ID, 操作) を Dir::VAL4 順に列挙する。
    pub fn transitions(&self, id: us) -> impl Iterator<Item = (us, Dir)> + '_ {
        let row = &self.next[id];
        Dir::VAL4.iter().copied().filter_map(move |d| {
            let to = row[d.id()];
            (to != id).then_some((to, d))
        })
    }

    pub fn neighbors(&self, p: Pt<us>) -> impl Iterator<Item = Pt<us>> + '_ {
        self.transitions(self.id(p))
            .map(move |(id, _)| self.point(id))
    }

    /// 壁の直前まで進む。すぐ隣に壁があれば元のマスを返す。
    pub fn slide(&self, p: Pt<us>, d: Dir) -> Pt<us> {
        self.point(self.stop[self.id(p)][d.id()])
    }
}

// CAP(IGNORE_BELOW)
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn char_walls_and_neighbor_order() {
        let v = vec![vec!['0', '1'], vec!['0', '0']];
        let h = vec![vec!['1', '0', '0']];
        let g = WallGrid::new(2, 3, &v, &h);
        let p = Pt::of(0, 1);
        assert_eq!(g.len(), 6);
        assert_eq!(
            g.transitions(g.id(p)).collect::<Vec<_>>(),
            [(0, Dir::L), (4, Dir::D)]
        );
        assert_eq!(
            g.neighbors(p).collect::<Vec<_>>(),
            [Pt::of(0, 0), Pt::of(1, 1)]
        );
        assert_eq!(g.next(Pt::of(0, 2), Dir::L), None);
        assert!(g.is_wall(Pt::of(1, 0), Dir::U));
        assert_eq!(g.slide(Pt::of(1, 0), Dir::R), Pt::of(1, 2));
    }

    #[test]
    fn single_cell_and_narrow_corridors() {
        let g = WallGrid::open(1, 1);
        let p = Pt::of(0, 0);
        assert_eq!(g.neighbors(p).count(), 0);
        for d in Dir::VAL4 {
            assert!(g.is_wall(p, d));
            assert_eq!(g.next(p, d), None);
            assert_eq!(g.slide(p, d), p);
        }
        let g = WallGrid::new(1, 5, &[b"0010".to_vec()], &[]);
        assert_eq!(g.slide(p, Dir::R), Pt::of(0, 2));
        let g = WallGrid::new(3, 1, &[vec![], vec![], vec![]], &[vec![true], vec![false]]);
        assert_eq!(g.slide(Pt::of(2, 0), Dir::U), Pt::of(1, 0));
    }

    #[test]
    fn all_two_by_three_layouts_match_direct_walk() {
        // 右壁 4 本、下壁 3 本の全組合せを調べる。
        for mask in 0..1 << 7 {
            let v = (0..2)
                .map(|x| (0..2).map(|y| (mask >> (x * 2 + y)) & 1).collect())
                .collect::<Vec<Vec<i32>>>();
            let h = vec![(0..3).map(|y| (mask >> (4 + y)) & 1).collect()];
            let g = WallGrid::new(2, 3, &v, &h);
            for id in 0..g.len() {
                let p = g.point(id);
                assert_eq!(g.id(p), id);
                for d in Dir::VAL4 {
                    let can_move = |p: Pt<us>| match d {
                        Dir::R => p.y < 2 && v[p.x][p.y] == 0,
                        Dir::L => p.y > 0 && v[p.x][p.y - 1] == 0,
                        Dir::D => p.x < 1 && h[p.x][p.y] == 0,
                        Dir::U => p.x > 0 && h[p.x - 1][p.y] == 0,
                        _ => unreachable!(),
                    };
                    assert_eq!(g.is_wall(p, d), !can_move(p));
                    assert_eq!(g.next(p, d), can_move(p).then(|| p.next(d)));
                    let mut q = p;
                    while can_move(q) {
                        q = q.next(d);
                    }
                    assert_eq!(g.slide(p, d), q);
                }
            }
        }
    }

    #[test]
    #[should_panic]
    fn rejects_wrong_width() {
        WallGrid::new(1, 3, &[vec![0]], &[]);
    }

    #[test]
    #[should_panic(expected = "wall must be 0 or 1")]
    fn rejects_non_binary_input() {
        WallGrid::new(1, 2, &[vec!['2']], &[]);
    }
}

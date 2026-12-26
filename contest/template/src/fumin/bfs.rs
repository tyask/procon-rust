#![allow(dead_code)]

use crate::common::{us, Inf};

/// 頂点番号 0..n、各操作のコストが 1 の探索。状態を整数に符号化すれば
/// 「位置 × 向き」などにも使える。遷移は (次の頂点, 操作) の列で渡す。
/// 操作の復元が不要なら (to, ()) とする。
///
/// `bfs.run(s, |v| grid.transitions(v))` で WallGrid 上を探索し、
/// `bfs.restore_ops(t)` で t までの方向列を得られる。
pub struct Bfs<Op = ()> {
    dist: Vec<us>,
    prev: Vec<Option<(us, Op)>>,
    // 発見順の配列を FIFO キューと次回初期化のリストにも使う。
    order: Vec<us>,
}

impl<Op> Bfs<Op> {
    pub fn new(n: us) -> Self {
        Self {
            dist: vec![us::INF; n],
            prev: (0..n).map(|_| None).collect(),
            order: Vec::with_capacity(n),
        }
    }

    /// 単始点からの距離。未到達は us::INF。
    pub fn run<I>(&mut self, start: us, next: impl FnMut(us) -> I) -> &[us]
    where
        I: IntoIterator<Item = (us, Op)>,
    {
        self.run_multi([start], next)
    }

    /// 各始点からの距離の最小値。同距離なら始点と遷移の列挙順を優先する。
    pub fn run_multi<I>(
        &mut self,
        starts: impl IntoIterator<Item = us>,
        next: impl FnMut(us) -> I,
    ) -> &[us]
    where
        I: IntoIterator<Item = (us, Op)>,
    {
        self.run_until(starts, next, |_| false);
        &self.dist
    }

    /// 最も近いゴールを一つ返す。単始点なら starts に [s] を渡す。
    /// ゴールと同じ距離の全頂点を発見した時点で止め、それより先は探索しない。
    pub fn run_until<I>(
        &mut self,
        starts: impl IntoIterator<Item = us>,
        mut next: impl FnMut(us) -> I,
        is_goal: impl FnMut(us) -> bool,
    ) -> Option<us>
    where
        I: IntoIterator<Item = (us, Op)>,
    {
        self.search(starts, |v, _| next(v), is_goal)
    }

    /// next に現在の頂点と距離を渡す。各頂点は最初の到達時だけ登録する。
    /// 別の時刻の再訪が必要な場合は、時刻も頂点番号に含めること。
    pub fn search<I>(
        &mut self,
        starts: impl IntoIterator<Item = us>,
        mut next: impl FnMut(us, us) -> I,
        mut is_goal: impl FnMut(us) -> bool,
    ) -> Option<us>
    where
        I: IntoIterator<Item = (us, Op)>,
    {
        for v in self.order.drain(..) {
            self.dist[v] = us::INF;
            self.prev[v] = None;
        }
        for s in starts {
            if self.dist[s] == us::INF {
                self.dist[s] = 0;
                self.order.push(s);
            }
        }
        let mut head = 0;
        let mut depth = 0;
        while head < self.order.len() {
            // この層を展開し始める前に判定すると、次の層が結果に混ざらない。
            let end = self.order.len();
            if let Some(goal) = self.order[head..end].iter().copied().find(|&v| is_goal(v)) {
                return Some(goal);
            }
            for i in head..end {
                let v = self.order[i];
                for (to, op) in next(v, depth) {
                    if self.dist[to] != us::INF {
                        continue;
                    }
                    self.dist[to] = depth + 1;
                    self.prev[to] = Some((v, op));
                    self.order.push(to);
                }
            }
            head = end;
            depth += 1;
        }
        None
    }

    /// 未発見の場合は None。早期終了時は未探索の頂点も含む。
    pub fn dist(&self, v: us) -> Option<us> {
        (self.dist[v] != us::INF).then_some(self.dist[v])
    }

    /// 距離の昇順。距離が 1 増える辺だけをたどれば最短路 DAG 上で DP できる。
    pub fn order(&self) -> &[us] {
        &self.order
    }

    /// 始点と終点を含む頂点列。多始点なら採用された始点から復元する。
    pub fn restore_shortest_path(&self, mut t: us) -> Option<Vec<us>> {
        let mut path = Vec::with_capacity(self.dist(t)? + 1);
        path.push(t);
        while let Some((p, _)) = &self.prev[t] {
            t = *p;
            path.push(t);
        }
        path.reverse();
        Some(path)
    }

    /// 操作列を復元する。始点なら空列、未発見なら None。
    pub fn restore_ops(&self, mut t: us) -> Option<Vec<Op>>
    where
        Op: Clone,
    {
        let mut ops = Vec::with_capacity(self.dist(t)?);
        while let Some((p, op)) = &self.prev[t] {
            ops.push(op.clone());
            t = *p;
        }
        ops.reverse();
        Some(ops)
    }

    /// 全点対距離表を作る。作業領域は全始点で共有し、最後の探索結果を残す。
    pub fn all_pairs<I>(&mut self, mut next: impl FnMut(us) -> I) -> Vec<Vec<us>>
    where
        I: IntoIterator<Item = (us, Op)>,
    {
        (0..self.dist.len())
            .map(|s| self.run(s, &mut next).to_vec())
            .collect()
    }
}

// CAP(IGNORE_BELOW)
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn restore_wall_grid_directions() {
        use crate::fumin::{pt::Dir, wall_grid::WallGrid};

        let grid = WallGrid::new(
            2,
            3,
            &[vec!['0', '1'], vec!['0', '0']],
            &[vec!['1', '0', '0']],
        );
        let mut bfs = Bfs::new(grid.len());
        let goal = bfs
            .run_until([0], |v| grid.transitions(v), |v| v == 2)
            .unwrap();
        assert_eq!(bfs.dist(goal), Some(4));
        assert_eq!(
            bfs.restore_ops(goal),
            Some(vec![Dir::R, Dir::D, Dir::R, Dir::U])
        );
    }

    #[test]
    fn operations_and_vertices_follow_the_same_path() {
        let edges = [
            vec![(0, 'x'), (2, 'a'), (1, 'b')],
            vec![(3, 'c')],
            vec![(3, 'd'), (3, 'e')],
            vec![],
        ];
        let mut bfs = Bfs::new(4);
        assert_eq!(bfs.run(0, |v| edges[v].iter().copied()), &[0, 1, 1, 2]);
        assert_eq!(bfs.order(), &[0, 2, 1, 3]);
        assert_eq!(bfs.restore_ops(3), Some(vec!['a', 'd']));
        assert_eq!(bfs.restore_shortest_path(3), Some(vec![0, 2, 3]));

        // 前回の終点を始点にしても古い親や到達情報が残らない。
        bfs.run(3, |v| edges[v].iter().copied());
        assert_eq!(bfs.restore_shortest_path(3), Some(vec![3]));
        assert_eq!(bfs.restore_ops(3), Some(vec![]));
        assert_eq!(bfs.restore_shortest_path(0), None);
        assert_eq!(bfs.restore_ops(0), None);
    }

    #[test]
    fn nearest_layer_is_complete_and_never_expanded() {
        let mut bfs = Bfs::new(6);
        let goal = bfs.run_until(
            [0, 0, 1],
            |v| {
                assert!(v < 2);
                [(v + 2, ()), (4, ())]
            },
            |v| v == 2 || v == 3,
        );
        assert_eq!(goal, Some(2));
        assert_eq!(bfs.order(), &[0, 1, 2, 4, 3]);
        assert_eq!(bfs.restore_shortest_path(3), Some(vec![1, 3]));
        assert_eq!(bfs.dist(5), None);
        assert_eq!(bfs.run_until([3], |_| [], |v| v == 3), Some(3));
        assert_eq!(bfs.order(), &[3]);
        assert_eq!(bfs.run_multi([], |_| []), &[us::INF; 6]);
        assert!(bfs.order().is_empty());
    }

    #[test]
    fn transitions_can_depend_on_depth() {
        let mut bfs = Bfs::new(5);
        assert_eq!(
            bfs.search([1], |v, d| (d < 2).then_some((v + 1, d)), |v| v == 4),
            None
        );
        assert_eq!(bfs.restore_ops(3), Some(vec![0, 1]));
        assert_eq!(bfs.dist(4), None);
    }

    #[test]
    fn all_pairs_in_a_directed_graph() {
        let g = [vec![1], vec![2], vec![1], vec![]];
        let d = Bfs::new(4).all_pairs(|v| g[v].iter().map(|&u| (u, ())));
        assert_eq!(d[0], [0, 1, 2, us::INF]);
        assert_eq!(d[1], [us::INF, 0, 1, us::INF]);
        assert_eq!(d[2], [us::INF, 1, 0, us::INF]);
        assert_eq!(d[3], [us::INF, us::INF, us::INF, 0]);
    }
}

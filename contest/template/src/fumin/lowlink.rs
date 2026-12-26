#![allow(dead_code)]

use super::graph::Graph;
use crate::common::us;

// CAP(fumin::graph)

/// 無向グラフの橋と関節点。グラフを変更したら再計算する。
#[derive(Clone, Debug)]
pub struct LowLink {
    bridges: Vec<(us, us)>,
    points: Vec<us>,
    is_cut: Vec<bool>,
}

impl LowLink {
    /// 橋を DFS の帰りがけ順で返す。各辺の両端は小さい頂点番号が先。
    pub fn bridges(&self) -> &[(us, us)] {
        &self.bridges
    }

    /// 関節点の頂点番号を昇順で返す。
    pub fn articulation_points(&self) -> &[us] {
        &self.points
    }

    /// 頂点 v を取り除くと連結成分数が増えるかを O(1) で返す。
    pub fn is_articulation(&self, v: us) -> bool {
        self.is_cut[v]
    }
}

impl Graph {
    /// `add2` や `undigraph` で作った無向グラフを対象とする。
    /// 非連結グラフ、多重辺、自己ループに対応。時間 O(V + E)、追加領域 O(V)。
    pub fn lowlink(&self) -> LowLink {
        // 細長い盤面などで DFS が深くなる場合に備え、再帰の代わりに
        // 探索中の頂点と隣接リストの再開位置を明示的なスタックに積む。
        struct Frame {
            v: us,
            next: us,
            skip_parent: us,
        }

        let n = self.len();
        let mut ord = vec![n; n]; // 訪問順。n は未訪問。
        let mut low = vec![0; n]; // 部分木から後退辺を高々 1 本使って戻れる最小の訪問順。
        let mut is_cut = vec![false; n];
        let mut bridges = Vec::new();
        let mut stack = Vec::new();
        let mut time = 0;
        for root in 0..n {
            if ord[root] != n {
                continue;
            }
            let mut root_children = 0;
            stack.push(Frame {
                v: root,
                next: 0,
                skip_parent: n,
            });
            while let Some(frame) = stack.last_mut() {
                let v = frame.v;
                if frame.next == 0 {
                    ord[v] = time;
                    low[v] = time;
                    time += 1;
                }
                if let Some(&to) = self[v].get(frame.next) {
                    frame.next += 1;
                    if to == frame.skip_parent {
                        // 親への辺のうち木辺 1 本だけを除く。残りは後退辺になる。
                        frame.skip_parent = n;
                    } else if ord[to] == n {
                        stack.push(Frame {
                            v: to,
                            next: 0,
                            skip_parent: v,
                        });
                    } else {
                        low[v] = low[v].min(ord[to]);
                    }
                    continue;
                }

                // v の部分木を探索し終えたので、確定した low[v] を親 p に反映する。
                stack.pop();
                if let Some(parent) = stack.last() {
                    let p = parent.v;
                    low[p] = low[p].min(low[v]);
                    if low[v] > ord[p] {
                        bridges.push((p.min(v), p.max(v)));
                    }
                    // p 自身に戻れる場合でも、p を取り除けば上の祖先には戻れない。
                    if p == root {
                        root_children += 1;
                    } else if low[v] >= ord[p] {
                        is_cut[p] = true;
                    }
                }
            }
            is_cut[root] = root_children >= 2;
        }
        let points = (0..n).filter(|&v| is_cut[v]).collect();
        LowLink {
            bridges,
            points,
            is_cut,
        }
    }
}

// CAP(IGNORE_BELOW)

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handles_parallel_edges_loops_and_disconnected_components() {
        let g = Graph::undigraph(7, &vec![(0, 2), (2, 2), (2, 1), (0, 2), (3, 4), (3, 5)]);
        let result = g.lowlink();
        assert_eq!(result.bridges(), &[(1, 2), (3, 4), (3, 5)]);
        assert_eq!(result.articulation_points(), &[2, 3]);
        assert!(!result.is_articulation(0));
        assert!(!result.is_articulation(6));
    }

    #[test]
    fn handles_deep_path_without_recursion() {
        let n = 100_000;
        let mut g = Graph::new(n);
        for v in 1..n {
            g.add2(v - 1, v);
        }
        let result = g.lowlink();
        assert_eq!(result.bridges().len(), n - 1);
        assert_eq!(result.articulation_points().len(), n - 2);
    }

    // 小さなグラフ用。頂点や辺を取り除いた後の連結成分数をラベルの併合で数える。
    fn components(n: us, edges: &[(us, us)], skip_v: Option<us>, skip_e: Option<us>) -> us {
        let mut label: Vec<_> = (0..n).collect();
        let mut count = n - us::from(skip_v.is_some());
        for (i, &(u, v)) in edges.iter().enumerate() {
            if Some(u) == skip_v || Some(v) == skip_v || Some(i) == skip_e {
                continue;
            }
            let (a, b) = (label[u], label[v]);
            if a == b {
                continue;
            }
            for x in &mut label {
                if *x == b {
                    *x = a;
                }
            }
            count -= 1;
        }
        count
    }

    #[test]
    fn matches_deletion_for_all_simple_graphs_up_to_five_vertices() {
        for n in 0..=5 {
            let pairs: Vec<_> = (0..n)
                .flat_map(|u| (u + 1..n).map(move |v| (u, v)))
                .collect();
            for mask in 0..1 << pairs.len() {
                let edges: Vec<_> = (0..pairs.len())
                    .filter(|i| mask & (1 << i) != 0)
                    .map(|i| pairs[i])
                    .collect();
                let result = Graph::undigraph(n, &edges).lowlink();
                let count = components(n, &edges, None, None);
                let expected_bridges: Vec<_> = (0..edges.len())
                    .filter(|&i| components(n, &edges, None, Some(i)) > count)
                    .map(|i| edges[i])
                    .collect();
                let mut actual = result.bridges().to_vec();
                actual.sort_unstable();
                assert_eq!(actual, expected_bridges, "edges = {:?}", edges);
                let mut expected_points = Vec::new();
                for v in 0..n {
                    let cut = components(n, &edges, Some(v), None) > count;
                    assert_eq!(
                        result.is_articulation(v),
                        cut,
                        "v = {}, edges = {:?}",
                        v,
                        edges
                    );
                    if cut {
                        expected_points.push(v);
                    }
                }
                assert_eq!(result.articulation_points(), expected_points);
            }
        }
    }
}

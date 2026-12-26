新しいPCに環境を作成するとき、以下のコマンドで、captureを利用できるようになります。
$ cd template
$ cargo install --path .

## AHC 用の部品

提出用の `a.rs` に必要な `// CAP(fumin::...)` を書き、対象の `contest/<name>/` で次を実行する。
通常のテンプレートにある `// CAP(common)` も残しておく。各部品のテストは展開されない。

```bash
cargo capture --module ../template --target src/bin/a.rs
```

| モジュール | 使いどころ |
| --- | --- |
| [wall_grid](src/fumin/wall_grid.rs) | 固定壁のある長方形の盤面。上下左右の移動先と直進の終点を前計算する |
| [bfs](src/fumin/bfs.rs) | 1 操作 1 手の探索。多始点、最寄りの層での停止、操作列復元、全点対距離に対応する |
| [time_budget](src/fumin/time_budget.rs) | 段階別・ターン別の時間配分と、反復回数を固定した再現実験に使う |
| [bit_grid](src/fumin/bit_grid.rs) | 盤面上のマス集合。4・8 近傍、外側の境界、塗りつぶし、4 連結を扱う |
| [lowlink](src/fumin/lowlink.rs) | 無向グラフの `graph.lowlink()` から `bridges()` と `articulation_points()` を取得する |

### 壁付き盤面の最短操作列

`v` は各マスの右壁を表す H 行 W−1 列、`h` は下壁を表す H−1 行 W 列。どちらも 1 が壁。
頂点 ID は `行 * W + 列` で、`grid.id(p)` と `grid.point(id)` で座標と相互変換できる。

```rust
// CAP(fumin::wall_grid)
// CAP(fumin::bfs)
use fumin::{bfs::Bfs, wall_grid::WallGrid};

let v = vec![vec!['0', '1'], vec!['0', '0']];
let h = vec![vec!['1', '0', '0']];
let grid = WallGrid::new(2, 3, &v, &h);
let mut bfs = Bfs::new(grid.len());
bfs.run_until([0], |id| grid.transitions(id), |id| id == 2);
if let Some(ops) = bfs.restore_ops(2) {
    assert_eq!(ops.iter().map(|d| d.c()).collect::<String>(), "RDRU");
}
```

同じ盤面で始点を変えるときは `bfs` を使い回せる。
`run_until` は最寄りのゴールと同じ距離の頂点まで記録する。
`bfs.order()` の順に距離が 1 増える辺だけをたどると、最短経路の中で別の評価値を最適化できる。

### 探索時間の配分

```rust
// CAP(fumin::time_budget)
use fumin::time_budget::TimeBudget;

let timer = TimeBudget::new(1950);
let phase = timer.child_ms(300);
for progress in phase.iterations(128) {
    // 焼きなましの limit を 1.0 にすると progress をそのまま elapsed に渡せる。
    debug_assert!((0.0..1.0).contains(&progress));
}
```

子タイマーは作成時から計時し、親の残り時間を上限とする。
1 回の処理が重いときは計時の間隔を短くする。
乱数シードと反復回数を固定する場合は `phase.iterations(128)` を
`TimeBudget::fixed_iterations(100_000)` に差し替える。

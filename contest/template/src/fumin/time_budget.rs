#![allow(dead_code)]

use std::convert::TryFrom;
use std::time::{Duration, Instant};

/// 探索全体や各段階の持ち時間。子の作成時に親の残り時間を上限にする。
/// 各段階を始める直前に child_ms や for_turn を呼ぶこと。
#[derive(Clone, Copy, Debug)]
pub struct TimeBudget {
    start: Instant,
    limit: Duration,
}

impl TimeBudget {
    pub fn new(limit_ms: u128) -> Self {
        Self::from_start(Instant::now(), limit_ms)
    }

    /// 入力や前処理から計時している場合は、その開始時刻を渡す。
    pub fn from_start(start: Instant, limit_ms: u128) -> Self {
        Self {
            start,
            limit: Duration::from_millis(u64::try_from(limit_ms).expect("time limit too large")),
        }
    }

    /// 経過時間と残り時間のミリ秒未満は切り捨てる。終了判定には is_time_up を使う。
    pub fn elapsed_ms(&self) -> u128 {
        self.start.elapsed().as_millis()
    }

    pub fn remaining_ms(&self) -> u128 {
        self.remaining_at(Instant::now()).as_millis()
    }

    fn remaining_at(&self, now: Instant) -> Duration {
        self.limit.saturating_sub(now.duration_since(self.start))
    }

    pub fn is_time_up(&self) -> bool {
        self.start.elapsed() >= self.limit
    }

    /// 開始時に 0、期限以降は 1。持ち時間が 0 なら最初から 1 を返す。
    pub fn progress(&self) -> f64 {
        let elapsed = self.start.elapsed();
        if elapsed >= self.limit {
            1.0
        } else {
            elapsed.div_duration_f64(self.limit)
        }
    }

    pub fn child_ms(&self, limit_ms: u128) -> Self {
        let mut child = Self::new(limit_ms);
        child.limit = child.limit.min(self.remaining_at(child.start));
        child
    }

    /// 今回を含む残りターン数で均等配分する。使わなかった時間は次回に回せる。
    /// 分配前にミリ秒へ丸めないので、1 ターンが 1 ms 未満でも探索できる。
    pub fn for_turn(&self, turns_left: usize) -> Self {
        let start = Instant::now();
        let limit = if turns_left == 0 {
            Duration::ZERO
        } else {
            self.remaining_at(start) / u32::try_from(turns_left).expect("too many turns")
        };
        Self { start, limit }
    }

    /// check_every 回ごとに計時し、各反復に進捗率を渡す。
    /// `for progress in timer.iterations(128) { ... }` なら 128 回ごとに更新する。
    /// 1 回が重い場合は間隔を短くする。途中で期限を過ぎても次の計時までは続く。
    pub fn iterations(&self, check_every: usize) -> Iterations {
        assert!(check_every > 0);
        Iterations {
            timer: Some(*self),
            block_size: check_every,
            remaining: 0,
            progress: 0.0,
        }
    }

    /// 再現実験用。時計を読まずに n 回だけ、進捗率 0/n, 1/n, ... を返す。
    /// iterations と同じ型なので、探索本体を変えずに切り替えられる。
    pub fn fixed_iterations(n: usize) -> Iterations {
        Iterations {
            timer: None,
            block_size: n,
            remaining: n,
            progress: 0.0,
        }
    }
}

/// 時間制では計時ごとに 1 ブロックずつ、回数制では全反復を 1 ブロックとして扱う。
pub struct Iterations {
    timer: Option<TimeBudget>,
    block_size: usize,
    remaining: usize,
    progress: f64,
}

impl Iterator for Iterations {
    type Item = f64;

    #[inline]
    fn next(&mut self) -> Option<f64> {
        if self.remaining == 0 {
            self.progress = self.timer?.progress();
            if self.progress >= 1.0 {
                return None;
            }
            self.remaining = self.block_size;
        }
        if self.timer.is_none() {
            self.progress = (self.block_size - self.remaining) as f64 / self.block_size as f64;
        }
        self.remaining -= 1;
        Some(self.progress)
    }
}

// CAP(IGNORE_BELOW)
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_and_expired_budgets_have_no_iterations() {
        let expired = TimeBudget::from_start(Instant::now() - Duration::from_millis(10), 5);
        assert!(expired.elapsed_ms() >= 10);
        for timer in [
            TimeBudget::new(0),
            expired,
            expired.child_ms(30),
            expired.for_turn(2),
        ] {
            assert!(timer.is_time_up());
            assert_eq!(timer.remaining_ms(), 0);
            assert_eq!(timer.progress(), 1.0);
            assert_eq!(timer.iterations(128).next(), None);
        }
    }

    #[test]
    fn children_use_a_single_snapshot_of_the_parent() {
        let parent = TimeBudget::new(60_000);
        let child = parent.child_ms(7);
        assert_eq!(child.limit, Duration::from_millis(7));
        let nested = child.child_ms(500);
        assert_eq!(nested.limit, child.remaining_at(nested.start));
        let turn = parent.for_turn(3);
        assert_eq!(turn.limit, parent.remaining_at(turn.start) / 3);
        assert!(parent.for_turn(0).is_time_up());
    }

    #[test]
    fn time_is_checked_at_block_boundaries() {
        let mut iterations = TimeBudget::new(60_000).iterations(3);
        let p = iterations.next().unwrap();
        assert!((0.0..1.0).contains(&p));
        // 実時間の待機なしでブロック途中の期限切れを再現する。
        iterations.timer = Some(TimeBudget::new(0));
        assert_eq!(iterations.next(), Some(p));
        assert_eq!(iterations.next(), Some(p));
        assert_eq!(iterations.next(), None);
    }

    #[test]
    fn fixed_iterations_have_reproducible_progress() {
        assert_eq!(TimeBudget::fixed_iterations(0).count(), 0);
        assert_eq!(
            TimeBudget::fixed_iterations(4).collect::<Vec<_>>(),
            [0.0, 0.25, 0.5, 0.75]
        );
    }

    #[test]
    #[should_panic]
    fn rejects_zero_interval() {
        TimeBudget::new(1).iterations(0);
    }
}

#![allow(dead_code)]

use super::pt;
use crate::common::us;

// CAP(fumin::pt)
type P = pt::Pt<us>;

/// 世代番号で全要素をまとめて無効化できる固定長の配列。
pub struct FastArray<T> {
    entries: Vec<(T, u32)>,
    generation: u32,
}

impl<T> FastArray<T> {
    pub fn new(n: usize) -> Self
    where
        T: Default,
    {
        let mut entries = Vec::with_capacity(n);
        entries.resize_with(n, || (T::default(), 0));
        Self {
            entries,
            generation: 1,
        }
    }

    pub fn set(&mut self, i: usize, value: T) {
        self.entries[i] = (value, self.generation);
    }

    /// 未設定、無効化済み、または範囲外の添字には `None` を返す。
    pub fn get(&self, i: usize) -> Option<&T> {
        let (value, generation) = self.entries.get(i)?;
        (*generation == self.generation).then_some(value)
    }

    /// 全要素を無効化する。通常は O(1) で、世代番号の上限に達した場合は O(n)。
    /// 値は上書きされるか、この配列が破棄されるまで保持する。
    pub fn clear(&mut self) {
        if let Some(next) = self.generation.checked_add(1) {
            self.generation = next;
        } else {
            for (_, generation) in &mut self.entries {
                *generation = 0;
            }
            self.generation = 1;
        }
    }
}

impl FastArray<()> {
    fn set_flag(&mut self, i: usize, flag: bool) {
        self.entries[i].1 = if flag { self.generation } else { 0 };
    }

    fn flag(&self, i: usize) -> &bool {
        if self.entries[i].1 == self.generation {
            &true
        } else {
            &false
        }
    }
}

/// 添字アクセスでは、未設定や無効化済みのフラグを `false` として読む。
pub struct FastBitSet {
    flags: FastArray<()>,
}

impl FastBitSet {
    pub fn new(n: usize) -> Self {
        Self {
            flags: FastArray::new(n),
        }
    }

    pub fn clear(&mut self) {
        self.flags.clear();
    }

    pub fn set(&mut self, i: usize, flag: bool) {
        self.flags.set_flag(i, flag);
    }
}

impl std::ops::Index<usize> for FastBitSet {
    type Output = bool;

    fn index(&self, i: usize) -> &bool {
        self.flags.flag(i)
    }
}

/// `Pt<usize>` の行・列でアクセスする固定サイズの二次元配列。
pub struct FastArray2d<T> {
    values: FastArray<T>,
    pub h: us,
    pub w: us,
}

impl<T> FastArray2d<T> {
    pub fn new(h: us, w: us) -> Self
    where
        T: Default,
    {
        let len = h.checked_mul(w).expect("array dimensions overflow");
        Self {
            values: FastArray::new(len),
            h,
            w,
        }
    }

    /// 全要素を無効化する。通常は O(1)。
    pub fn clear(&mut self) {
        self.values.clear();
    }

    /// 指定した座標に値を格納する。範囲外の座標では panic する。
    pub fn set(&mut self, v: P, value: T) {
        let i = self.idx(v).expect("point is out of bounds");
        self.values.set(i, value);
    }

    /// 未設定、無効化済み、または範囲外の座標には `None` を返す。
    pub fn get(&self, v: P) -> Option<&T> {
        self.values.get(self.idx(v)?)
    }

    fn idx(&self, v: P) -> Option<us> {
        if !v.on(0..self.h, 0..self.w) {
            return None;
        }
        v.x.checked_mul(self.w)?.checked_add(v.y)
    }
}

/// 添字アクセスでは、未設定や無効化済みのフラグを `false` として読む。
pub struct FastBitSet2d {
    flags: FastArray2d<()>,
    pub h: us,
    pub w: us,
}

impl FastBitSet2d {
    pub fn new(h: us, w: us) -> Self {
        Self {
            flags: FastArray2d::new(h, w),
            h,
            w,
        }
    }

    pub fn clear(&mut self) {
        self.flags.clear();
    }

    pub fn set(&mut self, v: P, flag: bool) {
        let i = self.idx(v);
        self.flags.values.set_flag(i, flag);
    }

    fn idx(&self, v: P) -> us {
        v.x * self.w + v.y
    }
}

impl std::ops::Index<P> for FastBitSet2d {
    type Output = bool;

    fn index(&self, v: P) -> &bool {
        self.flags.values.flag(self.idx(v))
    }
}

// CAP(IGNORE_BELOW)
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stores_and_clears_values() {
        let mut values = FastArray::<String>::new(2);
        assert_eq!(values.get(0), None);
        assert_eq!(values.get(2), None);

        values.set(0, "first".into());
        values.set(1, "second".into());
        assert_eq!(values.get(0).map(String::as_str), Some("first"));

        values.clear();
        assert_eq!(values.get(0), None);
        assert_eq!(values.get(1), None);
        values.set(0, "new".into());
        assert_eq!(values.get(0).map(String::as_str), Some("new"));
        assert_eq!(values.get(1), None);
    }

    #[test]
    fn clears_old_generations_before_reusing_generation_one() {
        let mut values = FastArray::new(2);
        values.set(0, 10);
        values.generation = u32::MAX;
        values.set(1, 20);

        values.clear();
        assert_eq!(values.generation, 1);
        assert_eq!(values.get(0), None);
        assert_eq!(values.get(1), None);
        values.set(0, 30);
        assert_eq!(values.get(0), Some(&30));
    }

    #[test]
    fn stores_and_clears_values_by_point() {
        let mut values = FastArray2d::<String>::new(2, 3);
        let p = P::of(0, 2);
        let q = P::of(1, 0);
        assert_eq!(values.get(p), None);

        values.set(p, "first".into());
        values.set(q, "second".into());
        assert_eq!(values.get(p).map(String::as_str), Some("first"));
        assert_eq!(values.get(q).map(String::as_str), Some("second"));
        assert_eq!(values.get(P::of(0, 3)), None);
        assert_eq!(values.get(P::of(2, 0)), None);

        values.clear();
        assert_eq!(values.get(p), None);
        assert_eq!(values.get(q), None);
    }

    #[test]
    fn sets_and_clears_flags() {
        let mut flags = FastBitSet::new(2);
        assert!(!flags[0]);
        flags.set(0, true);
        flags.set(1, true);
        assert!(flags[0]);
        assert!(flags[1]);
        flags.set(1, false);
        assert!(!flags[1]);
        flags.clear();
        assert!(!flags[0]);
    }

    #[test]
    fn sets_and_clears_flags_by_point() {
        let mut flags = FastBitSet2d::new(2, 3);
        let p = P::of(1, 2);
        let q = P::of(0, 2);
        assert_eq!((flags.h, flags.w), (2, 3));
        assert!(!flags[p]);
        flags.set(p, true);
        assert!(flags[p]);
        assert!(!flags[q]);
        flags.set(q, true);
        flags.set(p, false);
        assert!(!flags[p]);
        assert!(flags[q]);
        flags.clear();
        assert!(!flags[p]);
        assert!(!flags[q]);
    }

    #[test]
    fn flags_by_point_use_public_width() {
        let mut flags = FastBitSet2d::new(2, 3);
        flags.set(P::of(1, 2), true);
        flags.w = 4;
        assert!(flags[P::of(1, 1)]);
        flags.set(P::of(1, 1), false);
        assert!(!flags[P::of(1, 1)]);
    }
}

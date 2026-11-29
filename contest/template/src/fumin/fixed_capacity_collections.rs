// 固定長配列を使う固定容量のコレクション。
//
// FixedCapacityVec
//   最大 N 個の要素を位置で管理するリスト。重複を許す。
//   Vec::swap_remove と同じ方式で、位置を指定した削除が O(1)。
//   [T; N] を構造体内に持つので、要素用のヒープ確保や再確保が不要。
//   空でも N 個分の領域を持つ。上限の小さい候補リストを何度も作る用途に向く。
//
// IndexedSet
//   元の値 T を保持し、IntoT<usize> で得た 0..N の添字をキーにする集合。
//   配列を直接引くので、変換が O(1) なら所属判定は最悪 O(1)。
//   同じ添字に変換される値は同じ要素として扱う。
//   このリポジトリの set<T> は標準の HashSet<T> の別名。
//   HashSet はハッシュと等価比較で所属を判定する（期待 O(1)）。
//   添字表に N 個分の領域を使うので、ASCII 文字などキーの範囲が小さい場合に向く。
//   キーが広い範囲に散らばる場合は set<T> が使いやすい。
//
// 操作の時間計算量
// +-------------------+-------------------------------+----------------------------+
// | Operation         | FixedCapacityVec              | IndexedSet                 |
// +-------------------+-------------------------------+----------------------------+
// | Create empty      | O(N)    default() / new(fill) | O(N)    default()          |
// | Add               | O(1)    push(value)           | O(1)    insert(value)      |
// | Find by value     | O(len)  iter().any(...)       | O(1)    contains(&value)   |
// | Remove            | O(1)    swap_remove(index)    | O(1)    remove(&value)     |
// | Read by position  | O(1)    vec[index]            | O(1)    indexed[index]     |
// | Write by position | O(1)    vec[index] = value    | -                          |
// | Create iterator   | O(1)    iter()                | O(1)    iter()             |
// | Traverse all      | O(len)                        | O(len)                     |
// | Length / empty    | O(1)    len() / is_empty()    | O(1)    len() / is_empty() |
// | Clear             | O(1)    clear()               | O(N)    clear()            |
// +-------------------+-------------------------------+----------------------------+
//
// len は現在の要素数。値の比較やキーへの変換は 1 回あたり O(1) とする。
// どちらも削除位置を末尾の要素で埋めるため、残りの要素の順番が変わることがある。

#![allow(dead_code)]

use std::ops::{Index, IndexMut};

use crate::common::{us, Inf, IntoT};

/// 容量がコンパイル時に決まる可変長のリスト。
///
/// 構造体内の `[T; N]` に値を保持し、先頭 `len` 個を有効な要素として扱う。
/// 要素数は `0..=N` の範囲で変わり、同じ値を複数回追加できる。
/// 容量の上限が分かっている候補リストや、一時バッファを繰り返し使う場合に向く。
/// 作成後の追加・削除・全消去は O(1) で、リストのためのヒープ確保は行わない。
pub struct FixedCapacityVec<T, const N: us> {
    data: [T; N],
    len: us,
}

impl<T: Default + Copy, const N: us> Default for FixedCapacityVec<T, N> {
    /// 内部配列を `T::default()` で初期化して空のリストを作る。O(N)。
    fn default() -> Self {
        Self::new(T::default())
    }
}

impl<T: Copy, const N: us> FixedCapacityVec<T, N> {
    /// 内部配列を `fill` で初期化して空のリストを作る。O(N)。
    /// `fill` は空き領域の初期値なので、作成直後の要素数は 0。
    pub fn new(fill: T) -> Self {
        Self {
            data: [fill; N],
            len: 0,
        }
    }

    /// 現在の格納順で有効な要素を借用して走査する。全要素の走査は O(len)。
    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.data[..self.len].iter()
    }

    /// 要素数を 0 に戻す。配列を初期化し直さず、そのまま再利用する。O(1)。
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// 現在の要素数を返す。O(1)。
    pub fn len(&self) -> us {
        self.len
    }

    /// 要素数が 0 なら `true` を返す。O(1)。
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// `value` をリストの末尾に追加する。O(1)。
    ///
    /// # Panics
    ///
    /// 要素数が容量 `N` に達していれば panic する。
    pub fn push(&mut self, value: T) {
        assert!(self.len < N);
        self.data[self.len] = value;
        self.len += 1;
    }

    /// `index` 番目の要素を削除し、末尾の要素でその位置を埋める。O(1)。
    /// 残りの要素の順番が変わることがある。たとえば `[2, 3, 5]` から
    /// `swap_remove(0)` すると `[5, 3]` になる。
    ///
    /// # Panics
    ///
    /// `index` が現在の要素数以上なら panic する。
    pub fn swap_remove(&mut self, index: us) {
        assert!(index < self.len);
        self.len -= 1;
        self.data[index] = self.data[self.len];
    }
}

impl<T, const N: us> Index<us> for FixedCapacityVec<T, N> {
    type Output = T;

    /// `index` 番目の要素を返す。O(1)。
    ///
    /// # Panics
    ///
    /// `index` が現在の要素数以上なら panic する。
    fn index(&self, index: us) -> &Self::Output {
        assert!(index < self.len);
        &self.data[index]
    }
}

impl<T, const N: us> IndexMut<us> for FixedCapacityVec<T, N> {
    /// `vec[index] = value` のように、既存の要素を位置で更新できるようにする。O(1)。
    ///
    /// # Panics
    ///
    /// `index` が現在の要素数以上なら panic する。
    fn index_mut(&mut self, index: us) -> &mut Self::Output {
        assert!(index < self.len);
        &mut self.data[index]
    }
}

/// `usize` に変換できる値を、変換後の添字で管理する固定容量の集合。
///
/// `N` は変換後の添字の上限（排他的）。`IntoT<usize>` が返す値は `0..N` に
/// 収まり、同じ値からは常に同じ添字が得られる必要がある。
/// 同じ添字に変換される値は集合内で同じ要素として扱う。
/// たとえば `IndexedSet<char, 128>` には ASCII 文字を格納できる。
///
/// 元の `T` は配列の先頭 `len` 個に詰めて保持する。別の配列に各キーに対応する
/// 位置を記録するため、キーへの変換を除けば追加・所属判定・削除は O(1)。
/// 有効な要素だけを走査できるので、添字の範囲が小さく、要素の走査も頻繁な場合に向く。
/// 配列は構造体に内包し、使用するメモリは O(N)。削除で要素の並び順が変わることがある。
pub struct IndexedSet<T, const N: us> {
    data: [T; N],
    indices: [us; N],
    len: us,
}

impl<T: Default + Copy, const N: us> Default for IndexedSet<T, N> {
    /// 空の集合を作る。内部の配列は `T::default()` で初期化する。O(N)。
    fn default() -> Self {
        Self {
            data: [T::default(); N],
            indices: [us::INF; N],
            len: 0,
        }
    }
}

impl<T: Copy + IntoT<us>, const N: us> IndexedSet<T, N> {
    /// 現在の格納順で要素を借用して走査する。全要素の走査は O(len)。
    /// 削除後は残った要素の順番が変わることがある。
    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.data[..self.len].iter()
    }

    /// 現在の要素数を返す。O(1)。
    pub fn len(&self) -> us {
        self.len
    }

    /// 要素数が 0 なら `true` を返す。O(1)。
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// `value` と同じキーの要素が集合にあれば `true` を返す。O(1)。
    ///
    /// # Panics
    ///
    /// `value` を変換した添字が `N` 以上なら panic する。
    pub fn contains(&mut self, value: &T) -> bool {
        self.indices[(*value).into_t()] != us::INF
    }

    /// 全要素を取り除き、同じ容量の空の集合として再利用できるようにする。O(N)。
    pub fn clear(&mut self) {
        self.indices.fill(us::INF);
        self.len = 0;
    }

    /// `value` を末尾に追加し、`true` を返す。同じキーの要素が登録済みなら
    /// 既存の値を保持して `false` を返す。O(1)。
    ///
    /// # Panics
    ///
    /// `value` を変換した添字が `N` 以上なら panic する。
    pub fn insert(&mut self, value: T) -> bool {
        let key = value.into_t();
        assert!(key < N);
        if self.indices[key] != us::INF {
            return false;
        }

        self.data[self.len] = value;
        self.indices[key] = self.len;
        self.len += 1;
        true
    }

    /// `value` と同じキーの要素を削除し、`true` を返す。未登録なら `false` を返す。
    /// 末尾の要素で削除位置を埋めるため、残りの要素の順番が変わることがある。O(1)。
    ///
    /// # Panics
    ///
    /// `value` を変換した添字が `N` 以上なら panic する。
    pub fn remove(&mut self, value: &T) -> bool {
        let key = (*value).into_t();
        let position = self.indices[key];
        if position == us::INF {
            return false;
        }

        // 末尾から移した要素を、移動先の位置で引けるようにする。
        let last = self.data[self.len - 1];
        self.indices[last.into_t()] = position;
        self.data[position] = last;
        self.indices[key] = us::INF;
        self.len -= 1;
        true
    }
}

impl<T, const N: us> Index<us> for IndexedSet<T, N> {
    type Output = T;

    /// 格納順で `position` 番目の要素を返す。位置は `iter()` の順序に対応する。O(1)。
    ///
    /// # Panics
    ///
    /// `position` が要素数以上なら panic する。
    fn index(&self, position: us) -> &Self::Output {
        assert!(position < self.len);
        &self.data[position]
    }
}

// CAP(IGNORE_BELOW)
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vec_appends_and_moves_last_element_on_removal() {
        let mut values = FixedCapacityVec::<us, 10>::default();
        values.push(2);
        values.push(3);
        values.push(5);
        assert_eq!(values.len(), 3);
        assert_eq!(values.iter().copied().collect::<Vec<_>>(), vec![2, 3, 5]);

        values.swap_remove(0);
        assert_eq!(values.len(), 2);
        assert_eq!(values.iter().copied().collect::<Vec<_>>(), vec![5, 3]);
    }

    #[test]
    #[should_panic]
    fn vec_panics_when_removing_outside_the_current_length() {
        let mut values = FixedCapacityVec::<us, 2>::default();
        values.push(5);
        values.swap_remove(1);
    }

    #[test]
    fn set_inserts_and_removes_by_key() {
        let mut set = IndexedSet::<u32, 10>::default();
        assert!(set.insert(2));
        assert!(set.insert(5));
        assert_eq!(set.len(), 2);
        assert_eq!(set.iter().copied().collect::<Vec<_>>(), vec![2, 5]);
        assert!(set.contains(&2));
        assert!(set.contains(&5));
        assert!(!set.contains(&3));

        assert!(set.remove(&2));
        assert_eq!(set.len(), 1);
        assert_eq!(set.iter().copied().collect::<Vec<_>>(), vec![5]);
        assert!(!set.contains(&2));
        assert!(set.contains(&5));
        assert!(!set.contains(&3));
    }

    #[test]
    fn set_clears_all_elements_and_can_be_reused() {
        let mut set = IndexedSet::<char, 128>::default();
        assert!(set.insert('a'));
        assert!(set.insert('b'));

        set.clear();

        assert!(set.is_empty());
        assert_eq!(set.iter().next(), None);
        assert!(!set.contains(&'a'));
        assert!(set.insert('b'));
        assert_eq!(set.iter().copied().collect::<Vec<_>>(), vec!['b']);
    }
}

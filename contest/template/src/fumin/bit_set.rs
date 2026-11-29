#![allow(dead_code)]
use crate::common::*;

/// `BitSetWord` と `BitSetVec` を同じアルゴリズムから使うための共通インターフェース。
///
/// 型引数を `S: BitSet` と書けば、呼び出し側で `BitSet64` や `BitSetVec<2>` を選べる。
/// 切り替える先の型でも収まるビット長を指定する。二項の集合演算は同じ型・同じ長さで行う。
///
/// 値を受け渡す場合は `&`、`|`、`!` を使える。借用した集合の演算には
/// `intersection`、`union`、`complement` を使い、左辺を更新するなら `&=`、`|=` を使う。
pub trait BitSet:
    Sized
    + std::ops::BitAnd<Output = Self>
    + std::ops::BitOr<Output = Self>
    + std::ops::Not<Output = Self>
    + std::ops::BitAndAssign
    + std::ops::BitOrAssign
    + for<'a> std::ops::BitAndAssign<&'a Self>
    + for<'a> std::ops::BitOrAssign<&'a Self>
{
    /// 添字 `0..n` を扱う空集合を作る。型の容量を超える長さを指定するとパニックする。
    fn new(n: us) -> Self;

    /// `new(n)` と同じ空集合を作る。既存の呼び出し向けの別名。
    fn with_capacity(n: us) -> Self {
        Self::new(n)
    }

    /// 添字 `0..n` をすべて含む集合を作る。長さの上限は `new` と同じ。
    fn full(n: us) -> Self {
        !Self::new(n)
    }

    /// 添字の列を集合にする。順序は任意で、重複は1要素になる。
    /// 長さが容量を超えるか、添字が `0..n` の外にあるとパニックする。
    fn from_indices(n: us, indices: impl IntoIterator<Item = us>) -> Self {
        let mut result = Self::new(n);
        for i in indices {
            result.insert(i);
        }
        result
    }

    /// 有効な添字範囲を決めるビット長を返す。
    fn bit_len(&self) -> us;

    /// 現在、集合に入っている要素の個数を返す。
    fn count_ones(&self) -> us;

    /// 集合に要素が1つもなければ `true` を返す。
    fn is_empty(&self) -> bool;

    /// 現在、集合に入っている添字を小さい順に返す。イテレータは集合を借用できる。
    fn iter_ones(&self) -> impl Iterator<Item = us> + '_;

    /// 添字 `i` が集合に含まれるか調べる。範囲外の添字には `false` を返す。
    fn contains(&self, i: us) -> bool;

    /// 添字 `i` を追加する。追加前に含まれていなければ `true` を返す。
    /// 範囲外の添字を指定するとパニックする。
    fn insert(&mut self, i: us) -> bool;

    /// 添字 `i` を削除する。削除前に含まれていれば `true` を返す。
    /// 範囲外の添字を指定するとパニックする。
    fn remove(&mut self, i: us) -> bool;

    /// 真偽値 `f` を添字 `i` に代入する。範囲外の添字を指定するとパニックする。
    fn set(&mut self, i: us, f: bool);

    /// 全要素を削除する。ビット長は保持する。
    fn clear(&mut self);

    /// 共通の要素があるかを、積集合を作らずに調べる。ビット長が異なるとパニックする。
    fn intersects(&self, other: &Self) -> bool;

    /// 借用した2つの集合から積集合を作る。ビット長が異なるとパニックする。
    fn intersection(&self, other: &Self) -> Self;

    /// 借用した2つの集合から和集合を作る。ビット長が異なるとパニックする。
    fn union(&self, other: &Self) -> Self;

    /// 有効範囲内で、含まれている添字と含まれていない添字を入れ替えた集合を作る。
    fn complement(&self) -> Self;
}

pub(crate) trait BitWord:
    Clone
    + Copy
    + std::fmt::Binary
    + PartialEq
    + Eq
    + PartialOrd
    + Ord
    + std::hash::Hash
    + std::ops::BitAnd<Output = Self>
    + std::ops::BitOr<Output = Self>
    + std::ops::Not<Output = Self>
    + std::ops::Sub<Output = Self>
    + std::ops::Shl<us, Output = Self>
    + std::ops::BitAndAssign
    + std::ops::BitOrAssign
{
    const BITS: us;
    fn zero() -> Self;
    fn one() -> Self;
    fn max_value() -> Self;
    fn count_ones(self) -> u32;
    fn trailing_zeros(self) -> u32;
}

impl BitWord for u32 {
    const BITS: us = std::mem::size_of::<u32>() * 8;
    fn zero() -> Self { 0 }
    fn one() -> Self { 1 }
    fn max_value() -> Self { u32::MAX }
    fn count_ones(self) -> u32 { u32::count_ones(self) }
    fn trailing_zeros(self) -> u32 { u32::trailing_zeros(self) }
}

impl BitWord for u8 {
    const BITS: us = std::mem::size_of::<u8>() * 8;
    fn zero() -> Self { 0 }
    fn one() -> Self { 1 }
    fn max_value() -> Self { u8::MAX }
    fn count_ones(self) -> u32 { u8::count_ones(self) }
    fn trailing_zeros(self) -> u32 { u8::trailing_zeros(self) }
}

impl BitWord for u16 {
    const BITS: us = std::mem::size_of::<u16>() * 8;
    fn zero() -> Self { 0 }
    fn one() -> Self { 1 }
    fn max_value() -> Self { u16::MAX }
    fn count_ones(self) -> u32 { u16::count_ones(self) }
    fn trailing_zeros(self) -> u32 { u16::trailing_zeros(self) }
}

impl BitWord for u64 {
    const BITS: us = std::mem::size_of::<u64>() * 8;
    fn zero() -> Self { 0 }
    fn one() -> Self { 1 }
    fn max_value() -> Self { u64::MAX }
    fn count_ones(self) -> u32 { u64::count_ones(self) }
    fn trailing_zeros(self) -> u32 { u64::trailing_zeros(self) }
}

impl BitWord for u128 {
    const BITS: us = std::mem::size_of::<u128>() * 8;
    fn zero() -> Self { 0 }
    fn one() -> Self { 1 }
    fn max_value() -> Self { u128::MAX }
    fn count_ones(self) -> u32 { u128::count_ones(self) }
    fn trailing_zeros(self) -> u32 { u128::trailing_zeros(self) }
}

/// 符号なし整数1個にビットを詰めた集合。下位ビットから順に添字を割り当てる。
///
/// 構築時に添字の範囲 `0..n` が決まる。二項の集合演算で長さが異なるとパニックする。
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, std::hash::Hash)]
pub struct BitSetWord<W> {
    b: W,
    mask: W,
}

pub type BitSet8 = BitSetWord<u8>;
pub type BitSet16 = BitSetWord<u16>;
pub type BitSet32 = BitSetWord<u32>;
pub type BitSet64 = BitSetWord<u64>;
pub type BitSet128 = BitSetWord<u128>;

impl<W: BitWord> BitSetWord<W> {
    /// 添字 `0..n` を扱う空集合を作る。補集合を取ると、この範囲の全ビットが立つ。
    ///
    /// `n` が格納先の整数のビット幅を超えるとパニックする。
    pub fn new(n: us) -> Self {
        assert!(
            n <= W::BITS,
            "bit length {n} exceeds the word width {}",
            W::BITS
        );
        // 整数の幅と同じだけシフトできないため、全幅のマスクは最大値から作る。
        let mask = if n == W::BITS {
            W::max_value()
        } else {
            (W::one() << n) - W::one()
        };
        Self { b: W::zero(), mask }
    }

    /// `new(n)` と同じ空集合を作る。既存の呼び出し向けの別名。
    pub fn with_capacity(n: us) -> Self {
        <Self as BitSet>::with_capacity(n)
    }

    /// `0..n` の全添字を含む集合を作る。未使用の候補を全件から絞るときに使う。
    /// `n` の上限は `new` と同じ。
    pub fn full(n: us) -> Self {
        <Self as BitSet>::full(n)
    }

    /// 添字の列から集合を作る。順序は任意で、同じ添字が複数回現れても1要素になる。
    /// `n` が整数幅を超えるか、添字が `0..n` の外にあるとパニックする。
    pub fn from_indices(n: us, indices: impl IntoIterator<Item = us>) -> Self {
        <Self as BitSet>::from_indices(n, indices)
    }

    /// 整数マスクの下位 `n` ビットから集合を作る。添字 `n` 以降のビットは捨てる。
    /// `n` が整数幅を超えるとパニックする。
    pub fn from_bits(bits: W, n: us) -> Self {
        let mut result = Self::new(n);
        result.b = bits & result.mask;
        result
    }

    /// 現在の集合を整数マスクとして返す。添字 `i` は下位から `i` 番目のビットに対応し、
    /// `bit_len()` 以上のビットは常に0。既存の整数マスクと演算するときに使う。
    pub fn bits(&self) -> W {
        self.b
    }

    /// 扱える添字の範囲を決めるビット長を返す。要素の個数は `count_ones` で取得できる。
    pub fn bit_len(&self) -> us {
        self.mask.count_ones() as us
    }

    /// 集合に含まれる添字の個数を返す。
    pub fn count_ones(&self) -> us {
        self.b.count_ones() as us
    }

    /// 集合に要素が1つもなければ `true` を返す。
    pub fn is_empty(&self) -> bool {
        self.b == W::zero()
    }

    /// 集合に含まれる添字を小さい順に返す。最下位の1を順に取り除き、0のビットを飛ばす。
    pub fn iter_ones(&self) -> impl Iterator<Item = us> {
        let mut b = self.b;
        std::iter::from_fn(move || {
            if b == W::zero() {
                None
            } else {
                let i = b.trailing_zeros() as us;
                b &= b - W::one();
                Some(i)
            }
        })
    }

    /// 添字 `i` が集合に含まれるかを調べる。範囲外の添字は `false` を返す。
    pub fn contains(&self, i: us) -> bool {
        // 有効範囲外のビットは常に0なので、シフト可能な添字かを確認すればよい。
        i < W::BITS && self.b & (W::one() << i) != W::zero()
    }

    /// 添字 `i` を追加する。追加前に集合に含まれていなければ `true` を返す。
    /// `i` が `0..bit_len()` の外にあるとパニックする。
    pub fn insert(&mut self, i: us) -> bool {
        !self.replace(i, true)
    }

    /// 添字 `i` を削除する。削除前に集合に含まれていた場合に `true` を返す。
    /// `i` が `0..bit_len()` の外にあるとパニックする。
    pub fn remove(&mut self, i: us) -> bool {
        self.replace(i, false)
    }

    /// 真偽値 `f` を添字 `i` に代入する。条件式の結果をそのまま反映するときに使う。
    /// `i` が `0..bit_len()` の外にあるとパニックする。
    pub fn set(&mut self, i: us, f: bool) {
        self.replace(i, f);
    }

    /// 全要素を削除する。ビット長を保つので、同じ添字範囲の集合として再利用できる。
    pub fn clear(&mut self) {
        self.b = W::zero();
    }

    /// 1つでも共通の要素があるかを、積集合を作らずに判定する。
    /// ビット長が異なるとパニックする。
    pub fn intersects(&self, other: &Self) -> bool {
        self.assert_same_len(other);
        self.b & other.b != W::zero()
    }

    fn assert_same_len(&self, other: &Self) {
        // 下位から n ビットが立つマスクなので、長さを数えずに比較できる。
        assert!(
            self.mask == other.mask,
            "bit length mismatch: {} != {}",
            self.bit_len(),
            other.bit_len()
        );
    }

    fn replace(&mut self, i: us, f: bool) -> bool {
        let bit = if i < W::BITS { W::one() << i } else { W::zero() };
        assert!(
            bit & self.mask != W::zero(),
            "bit index {i} out of range for bit length {}",
            self.bit_len()
        );
        self.replace_bit(bit, f)
    }

    // 呼び出し元で範囲を確認した1ビットを更新し、更新前の値を返す。
    fn replace_bit(&mut self, bit: W, f: bool) -> bool {
        let was_set = self.b & bit != W::zero();
        if f {
            self.b |= bit;
        } else {
            self.b &= !bit;
        }
        was_set
    }
}

impl<W: BitWord> BitSet for BitSetWord<W> {
    fn new(n: us) -> Self {
        BitSetWord::new(n)
    }

    fn bit_len(&self) -> us {
        BitSetWord::bit_len(self)
    }

    fn count_ones(&self) -> us {
        BitSetWord::count_ones(self)
    }

    fn is_empty(&self) -> bool {
        BitSetWord::is_empty(self)
    }

    fn iter_ones(&self) -> impl Iterator<Item = us> + '_ {
        BitSetWord::iter_ones(self)
    }

    fn contains(&self, i: us) -> bool {
        BitSetWord::contains(self, i)
    }

    fn insert(&mut self, i: us) -> bool {
        BitSetWord::insert(self, i)
    }

    fn remove(&mut self, i: us) -> bool {
        BitSetWord::remove(self, i)
    }

    fn set(&mut self, i: us, f: bool) {
        BitSetWord::set(self, i, f);
    }

    fn clear(&mut self) {
        BitSetWord::clear(self);
    }

    fn intersects(&self, other: &Self) -> bool {
        BitSetWord::intersects(self, other)
    }

    fn intersection(&self, other: &Self) -> Self {
        self & other
    }

    fn union(&self, other: &Self) -> Self {
        self | other
    }

    fn complement(&self) -> Self {
        !self
    }
}

impl<W: BitWord> std::fmt::Debug for BitSetWord<W> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:b}", self.b)
    }
}

impl<W: BitWord> std::ops::BitAnd for BitSetWord<W> {
    type Output = Self;
    fn bitand(mut self, rhs: Self) -> Self::Output {
        self &= rhs;
        self
    }
}
impl<W: BitWord> std::ops::BitOr for BitSetWord<W> {
    type Output = Self;
    fn bitor(mut self, rhs: Self) -> Self::Output {
        self |= rhs;
        self
    }
}
impl<W: BitWord> std::ops::Not for BitSetWord<W> {
    type Output = Self;
    fn not(self) -> Self::Output {
        Self { b: (!self.b) & self.mask, mask: self.mask }
    }
}
impl<W: BitWord> std::ops::BitAndAssign for BitSetWord<W> {
    fn bitand_assign(&mut self, rhs: Self) {
        self.assert_same_len(&rhs);
        self.b &= rhs.b;
    }
}
impl<W: BitWord> std::ops::BitOrAssign for BitSetWord<W> {
    fn bitor_assign(&mut self, rhs: Self) {
        self.assert_same_len(&rhs);
        self.b |= rhs.b;
    }
}

// 複数ブロック版に型を替えても同じ演算式を書けるよう、参照同士の演算にも対応する。
impl<W: BitWord> std::ops::BitAnd for &BitSetWord<W> {
    type Output = BitSetWord<W>;
    fn bitand(self, rhs: Self) -> Self::Output {
        *self & *rhs
    }
}

impl<W: BitWord> std::ops::BitOr for &BitSetWord<W> {
    type Output = BitSetWord<W>;
    fn bitor(self, rhs: Self) -> Self::Output {
        *self | *rhs
    }
}

impl<W: BitWord> std::ops::Not for &BitSetWord<W> {
    type Output = BitSetWord<W>;
    fn not(self) -> Self::Output {
        !*self
    }
}

impl<W: BitWord> std::ops::BitAndAssign<&Self> for BitSetWord<W> {
    fn bitand_assign(&mut self, rhs: &Self) {
        *self &= *rhs;
    }
}

impl<W: BitWord> std::ops::BitOrAssign<&Self> for BitSetWord<W> {
    fn bitor_assign(&mut self, rhs: &Self) {
        *self |= *rhs;
    }
}

/// 128ビットごとの固定長配列を使う集合。最大で `BLOCK * 128` 個の添字を扱える。
///
/// 構築時の `n` が有効範囲を決める。二項の集合演算で長さが異なるとパニックする。
/// 積・和・補集合は値にも参照にも演算子を使える。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, std::hash::Hash)]
pub struct BitSetVec<const BLOCK: us> {
    b: [BitSet128; BLOCK],
    bit_len: us,
}

impl<const BLOCK: us> BitSetVec<BLOCK> {
    const M: us = std::mem::size_of::<u128>() * 8;

    /// 添字 `0..n` を扱う空集合を作る。補集合を取ると、この範囲の全ビットが立つ。
    ///
    /// `n` が `BLOCK * 128` を超えるとパニックする。
    pub fn new(n: us) -> Self {
        let block = n.div_ceil(Self::M);
        assert!(
            block <= BLOCK,
            "bit length {} exceeds the capacity of {} blocks",
            n,
            BLOCK
        );

        let mut b = [BitSet128::new(0); BLOCK];
        // 最後の有効ブロックは残りのビット数に合わせ、使わないブロックのマスクは0のままにする。
        if let Some((last, rest)) = b[..block].split_last_mut() {
            rest.fill(BitSet128::new(Self::M));
            *last = BitSet128::new(n - rest.len() * Self::M);
        }
        Self { b, bit_len: n }
    }

    /// `new(n)` と同じ空集合を作る。既存の呼び出し向けの別名。
    pub fn with_capacity(n: us) -> Self {
        <Self as BitSet>::with_capacity(n)
    }

    /// `0..n` の全添字を含む集合を作る。最後のブロックのうち、範囲外のビットは0になる。
    /// `n` の上限は `new` と同じ。
    pub fn full(n: us) -> Self {
        <Self as BitSet>::full(n)
    }

    /// 添字の列から集合を作る。順序は任意で、同じ添字が複数回現れても1要素になる。
    /// `n` が容量を超えるか、添字が `0..n` の外にあるとパニックする。
    pub fn from_indices(n: us, indices: impl IntoIterator<Item = us>) -> Self {
        <Self as BitSet>::from_indices(n, indices)
    }

    /// 扱える添字の範囲を決めるビット長を返す。要素の個数は `count_ones` で取得できる。
    pub fn bit_len(&self) -> us {
        self.bit_len
    }

    /// 両方に含まれる要素から積集合を作る。`a.bitand(&b)` は `&a & &b` と同じ。
    /// ビット長が異なるとパニックする。
    pub fn bitand(&self, other: &Self) -> Self {
        let mut result = *self;
        result.bitand_assign(other);
        result
    }

    /// どちらかに含まれる要素から和集合を作る。`a.bitor(&b)` は `&a | &b` と同じ。
    /// ビット長が異なるとパニックする。
    pub fn bitor(&self, other: &Self) -> Self {
        let mut result = *self;
        result.bitor_assign(other);
        result
    }

    /// `0..bit_len()` のうち集合に含まれていない要素から補集合を作る。`!self` と同じ。
    pub fn not(&self) -> Self {
        let mut result = *self;
        let block = self.active_block_count();
        for word in &mut result.b[..block] {
            *word = !*word;
        }
        result
    }

    /// 有効な各ブロックに含まれる要素数を足し合わせ、集合全体の要素数を返す。
    pub fn count_ones(&self) -> us {
        self.b[..self.active_block_count()]
            .iter()
            .map(BitSet128::count_ones)
            .sum()
    }

    /// 集合に要素が1つもなければ `true` を返す。要素が見つかればその場で走査を終える。
    pub fn is_empty(&self) -> bool {
        self.b[..self.active_block_count()]
            .iter()
            .all(BitSet128::is_empty)
    }

    /// 集合に含まれる添字を小さい順に返す。ブロック内の添字にブロックの開始位置を足す。
    pub fn iter_ones(&self) -> impl Iterator<Item = us> + '_ {
        (0..self.active_block_count())
            .flat_map(move |i| self.b[i].iter_ones().map(move |bi| i * Self::M + bi))
    }

    /// 1つでも共通の要素があるかを調べる。積集合を作らず、重なりを見つけた時点で返す。
    /// ビット長が異なるとパニックする。
    pub fn intersects(&self, other: &Self) -> bool {
        self.assert_same_len(other);
        (0..self.active_block_count()).any(|i| self.b[i].b & other.b[i].b != 0)
    }

    /// 自分を積集合で更新する。ビット長が異なる場合は更新前にパニックする。
    pub fn bitand_assign(&mut self, other: &Self) {
        self.assert_same_len(other);
        // 長さの照合で各ブロックのマスクも等しいと分かるので、ビット本体を直接更新する。
        for i in 0..self.active_block_count() {
            self.b[i].b &= other.b[i].b;
        }
    }

    /// 自分を和集合で更新する。ビット長が異なる場合は更新前にパニックする。
    pub fn bitor_assign(&mut self, other: &Self) {
        self.assert_same_len(other);
        for i in 0..self.active_block_count() {
            self.b[i].b |= other.b[i].b;
        }
    }

    /// 添字 `i` が集合に含まれるかを調べる。範囲外の添字は `false` を返す。
    pub fn contains(&self, i: us) -> bool {
        i < self.bit_len && self.b[i / Self::M].contains(i % Self::M)
    }

    /// 添字 `i` を追加する。追加前に集合に含まれていなければ `true` を返す。
    /// `i` が `0..bit_len()` の外にあるとパニックする。
    pub fn insert(&mut self, i: us) -> bool {
        !self.replace(i, true)
    }

    /// 添字 `i` を削除する。削除前に集合に含まれていた場合に `true` を返す。
    /// `i` が `0..bit_len()` の外にあるとパニックする。
    pub fn remove(&mut self, i: us) -> bool {
        self.replace(i, false)
    }

    /// 真偽値 `f` を添字 `i` に代入する。条件式の結果をそのまま反映するときに使う。
    /// `i` が `0..bit_len()` の外にあるとパニックする。
    pub fn set(&mut self, i: us, f: bool) {
        self.replace(i, f);
    }

    /// 全要素を削除する。ビット長を保つので、同じ添字範囲の集合として再利用できる。
    pub fn clear(&mut self) {
        let block = self.active_block_count();
        for word in &mut self.b[..block] {
            word.clear();
        }
    }

    // 添字範囲にかかるブロックだけを走査対象にする。長さ0なら対象は0個。
    fn active_block_count(&self) -> us {
        self.bit_len.div_ceil(Self::M)
    }

    fn assert_same_len(&self, other: &Self) {
        assert_eq!(self.bit_len, other.bit_len, "bit length mismatch");
    }

    fn replace(&mut self, i: us, f: bool) -> bool {
        assert!(
            i < self.bit_len,
            "bit index {i} out of range for bit length {}",
            self.bit_len
        );
        self.b[i / Self::M].replace_bit(1u128 << (i % Self::M), f)
    }
}

impl<const BLOCK: us> BitSet for BitSetVec<BLOCK> {
    fn new(n: us) -> Self {
        BitSetVec::new(n)
    }

    fn bit_len(&self) -> us {
        BitSetVec::bit_len(self)
    }

    fn count_ones(&self) -> us {
        BitSetVec::count_ones(self)
    }

    fn is_empty(&self) -> bool {
        BitSetVec::is_empty(self)
    }

    fn iter_ones(&self) -> impl Iterator<Item = us> + '_ {
        BitSetVec::iter_ones(self)
    }

    fn contains(&self, i: us) -> bool {
        BitSetVec::contains(self, i)
    }

    fn insert(&mut self, i: us) -> bool {
        BitSetVec::insert(self, i)
    }

    fn remove(&mut self, i: us) -> bool {
        BitSetVec::remove(self, i)
    }

    fn set(&mut self, i: us, f: bool) {
        BitSetVec::set(self, i, f);
    }

    fn clear(&mut self) {
        BitSetVec::clear(self);
    }

    fn intersects(&self, other: &Self) -> bool {
        BitSetVec::intersects(self, other)
    }

    fn intersection(&self, other: &Self) -> Self {
        self & other
    }

    fn union(&self, other: &Self) -> Self {
        self | other
    }

    fn complement(&self) -> Self {
        !self
    }
}

// 参照による演算では右辺を借りたまま扱い、左辺のコピーを結果の格納先にする。
impl<const BLOCK: us> std::ops::BitAnd for &BitSetVec<BLOCK> {
    type Output = BitSetVec<BLOCK>;
    fn bitand(self, rhs: Self) -> Self::Output {
        BitSetVec::bitand(self, rhs)
    }
}

impl<const BLOCK: us> std::ops::BitOr for &BitSetVec<BLOCK> {
    type Output = BitSetVec<BLOCK>;
    fn bitor(self, rhs: Self) -> Self::Output {
        BitSetVec::bitor(self, rhs)
    }
}

impl<const BLOCK: us> std::ops::Not for &BitSetVec<BLOCK> {
    type Output = BitSetVec<BLOCK>;
    fn not(self) -> Self::Output {
        BitSetVec::not(self)
    }
}

impl<const BLOCK: us> std::ops::BitAndAssign<&Self> for BitSetVec<BLOCK> {
    fn bitand_assign(&mut self, rhs: &Self) {
        BitSetVec::bitand_assign(self, rhs);
    }
}

impl<const BLOCK: us> std::ops::BitOrAssign<&Self> for BitSetVec<BLOCK> {
    fn bitor_assign(&mut self, rhs: &Self) {
        BitSetVec::bitor_assign(self, rhs);
    }
}

// 値を渡す従来の単一ワード版と同じ形でも使えるようにする。
impl<const BLOCK: us> std::ops::BitAnd for BitSetVec<BLOCK> {
    type Output = Self;
    fn bitand(self, rhs: Self) -> Self::Output {
        self & &rhs
    }
}

impl<const BLOCK: us> std::ops::BitOr for BitSetVec<BLOCK> {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self::Output {
        self | &rhs
    }
}

// 左辺が値でも右辺を借りられる。演算トレイトを use したスコープで
// 既存の `a.bitand(&b)` や `a.bitor(&b)` を呼んだときも同じ結果を返す。
impl<const BLOCK: us> std::ops::BitAnd<&Self> for BitSetVec<BLOCK> {
    type Output = Self;
    fn bitand(mut self, rhs: &Self) -> Self::Output {
        self &= rhs;
        self
    }
}

impl<const BLOCK: us> std::ops::BitOr<&Self> for BitSetVec<BLOCK> {
    type Output = Self;
    fn bitor(mut self, rhs: &Self) -> Self::Output {
        self |= rhs;
        self
    }
}

impl<const BLOCK: us> std::ops::Not for BitSetVec<BLOCK> {
    type Output = Self;
    fn not(self) -> Self::Output {
        BitSetVec::not(&self)
    }
}

impl<const BLOCK: us> std::ops::BitAndAssign for BitSetVec<BLOCK> {
    fn bitand_assign(&mut self, rhs: Self) {
        *self &= &rhs;
    }
}

impl<const BLOCK: us> std::ops::BitOrAssign for BitSetVec<BLOCK> {
    fn bitor_assign(&mut self, rhs: Self) {
        *self |= &rhs;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_algorithm_works_with_both_storage_types() {
        fn solve<S: BitSet>(n: us) -> Vec<us> {
            let all = S::full(n);
            let mut selected = S::with_capacity(n);
            selected.set(0, true);

            let candidates = S::from_indices(n, [1, n - 1]);
            selected |= &candidates;
            assert_eq!(selected.bit_len(), n);
            assert!(selected.contains(n - 1));
            assert!(selected.intersects(&candidates));
            assert_eq!(selected.intersection(&candidates).count_ones(), 2);
            assert_eq!(selected.union(&all).count_ones(), n);
            assert_eq!(selected.complement().count_ones(), n - 3);
            assert!(selected.remove(1));
            assert!(selected.insert(2));

            let mut backup = S::new(n);
            backup |= &selected;
            selected.clear();
            assert!(selected.is_empty());

            (backup & all).iter_ones().collect()
        }

        assert_eq!(solve::<BitSet64>(64), [0, 2, 63]);
        assert_eq!(solve::<BitSetVec<2>>(64), [0, 2, 63]);
        assert_eq!(solve::<BitSetVec<2>>(129), [0, 2, 128]);
    }

    #[test]
    fn bitset32_ops() {
        let mut a = BitSet32::new(8);
        a.set(1, true);
        a.set(3, true);
        let mut b = BitSet32::new(8);
        b.set(1, true);
        b.set(2, true);

        assert_eq!((a & b).iter_ones().collect::<Vec<_>>(), vec![1]);
        assert_eq!((a | b).iter_ones().collect::<Vec<_>>(), vec![1, 2, 3]);
        assert_eq!((!a).iter_ones().collect::<Vec<_>>(), vec![0, 2, 4, 5, 6, 7]);

        let mut c = a;
        c &= b;
        assert_eq!(c.iter_ones().collect::<Vec<_>>(), vec![1]);
        let mut d = a;
        d |= b;
        assert_eq!(d.iter_ones().collect::<Vec<_>>(), vec![1, 2, 3]);
    }

    #[test]
    fn bitset64_and_128_set_ones() {
        let mut s64 = BitSet64::new(64);
        s64.set(0, true);
        s64.set(63, true);
        assert_eq!(s64.count_ones(), 2);
        assert_eq!(s64.iter_ones().collect::<Vec<_>>(), vec![0, 63]);

        let mut s128 = BitSet128::new(128);
        s128.set(5, true);
        s128.set(127, true);
        assert_eq!(s128.count_ones(), 2);
        assert_eq!(s128.iter_ones().collect::<Vec<_>>(), vec![5, 127]);
    }

    #[test]
    fn bitset_vec_crosses_128_boundary() {
        let mut a = BitSetVec::<2>::new(256);
        a.set(127, true);
        a.set(128, true);
        a.set(200, true);

        let mut b = BitSetVec::<2>::new(256);
        b.set(128, true);
        b.set(199, true);
        b.set(200, true);

        assert_eq!((a.bitand(&b)).iter_ones().collect::<Vec<_>>(), vec![128, 200]);
        assert_eq!((a.bitor(&b)).iter_ones().collect::<Vec<_>>(), vec![127, 128, 199, 200]);
    }

    #[test]
    fn boundaries_and_zero_capacity() {
        let b0 = BitSet32::new(0);
        assert_eq!(b0.count_ones(), 0);
        assert_eq!((!b0).count_ones(), 0);

        let mut b1 = BitSet32::new(1);
        assert_eq!((!b1).iter_ones().collect::<Vec<_>>(), vec![0]);
        b1.set(0, true);
        assert_eq!((!b1).count_ones(), 0);

        assert_eq!((!BitSet32::new(32)).count_ones(), 32);
        assert_eq!((!BitSet64::new(64)).count_ones(), 64);
        assert_eq!((!BitSet128::new(128)).count_ones(), 128);

        let bv0 = BitSetVec::<1>::new(0);
        assert_eq!(bv0.count_ones(), 0);
        assert_eq!(bv0.not().count_ones(), 0);
    }

    #[test]
    fn word_construction_and_membership() {
        let mut set = BitSet64::from_indices(8, [7, 1, 7]);
        assert_eq!(set.bit_len(), 8);
        assert_eq!(set, BitSet64::from_bits(0b1_1000_0010, 8));
        assert_eq!(set.bits(), 0b1000_0010);
        assert_eq!(set.count_ones(), 2);
        assert!(set.contains(7));
        assert!(!set.contains(8));
        assert!(!set.contains(usize::MAX));
        assert!(!set.insert(7));
        assert!(set.remove(7));
        assert!(!set.remove(7));
        assert!(set.insert(7));

        set.clear();
        assert!(set.is_empty());
        assert_eq!(set.bit_len(), 8);
        assert_eq!(BitSet64::full(0).bits(), 0);
        assert_eq!(BitSet64::full(64).bits(), u64::MAX);
    }

    #[test]
    fn block_construction_and_membership() {
        type Set = BitSetVec<3>;
        let mut set = Set::from_indices(129, [128, 0, 128, 127]);
        assert_eq!(set.bit_len(), 129);
        assert_eq!(set.iter_ones().collect::<Vec<_>>(), vec![0, 127, 128]);
        assert!(set.contains(128));
        assert!(!set.contains(129));
        assert!(!set.contains(usize::MAX));
        assert!(!set.insert(128));
        assert!(set.remove(128));
        assert!(!set.remove(128));
        assert!(set.insert(128));

        set.clear();
        assert!(set.is_empty());
        assert_eq!(set.bit_len(), 129);
        assert_eq!(Set::full(128).count_ones(), 128);
        assert_eq!(
            Set::full(129).iter_ones().collect::<Vec<_>>(),
            (0..129).collect::<Vec<_>>()
        );
        assert!(BitSetVec::<0>::full(0).is_empty());
    }

    #[test]
    fn word_reference_operators_and_intersects() {
        let a = BitSet64::from_indices(8, [1, 2]);
        let b = BitSet64::from_indices(8, [2, 3]);
        assert_eq!(&a & &b, a & b);
        assert_eq!(&a | &b, a | b);
        assert_eq!(!&a, !a);
        assert!(a.intersects(&b));
        assert!(!a.intersects(&!a));

        let mut result = a;
        result |= &b;
        assert_eq!(result, a | b);
        result &= &b;
        assert_eq!(result, b);
    }

    #[test]
    fn block_operators_and_intersects() {
        type Set = BitSetVec<2>;
        let a = Set::from_indices(129, [0, 128]);
        let b = Set::from_indices(129, [127, 128]);
        assert_eq!(&a & &b, Set::from_indices(129, [128]));
        assert_eq!(&a | &b, Set::from_indices(129, [0, 127, 128]));
        assert_eq!(a & b, a.bitand(&b));
        assert_eq!(a | b, a.bitor(&b));
        assert_eq!(!&a, !a);
        assert_eq!(!a, a.not());
        assert_eq!((!a).count_ones(), 127);
        assert!(a.intersects(&b));
        assert!(!a.intersects(&!a));

        let mut result = a;
        result |= &b;
        assert_eq!(result, a | b);
        result &= &b;
        assert_eq!(result, b);
        result |= a;
        result &= a;
        assert_eq!(result, a);
    }

    #[test]
    fn block_methods_accept_references_with_operator_traits_in_scope() {
        use std::ops::{BitAnd, BitOr};

        type Set = BitSetVec<2>;
        let a = Set::from_indices(129, [0, 128]);
        let b = Set::from_indices(129, [127, 128]);
        assert_eq!(a.bitand(&b), Set::from_indices(129, [128]));
        assert_eq!(a.bitor(&b), Set::from_indices(129, [0, 127, 128]));
    }

    #[test]
    #[should_panic(expected = "bit index 8 out of range for bit length 8")]
    fn word_write_outside_logical_width_panics() {
        BitSet64::new(8).set(8, true);
    }

    #[test]
    #[should_panic(expected = "bit index 129 out of range for bit length 129")]
    fn block_write_outside_logical_width_panics() {
        BitSetVec::<2>::from_indices(129, [129]);
    }

    #[test]
    fn mismatched_bit_lengths_panic_before_changing_operands() {
        use std::panic::{catch_unwind, AssertUnwindSafe};

        let word = BitSet64::from_indices(8, [3]);
        let wider_word = BitSet64::from_indices(9, [4]);
        assert!(catch_unwind(|| word | wider_word).is_err());
        assert!(catch_unwind(|| word.intersects(&wider_word)).is_err());

        type Set = BitSetVec<2>;
        let blocks = Set::from_indices(129, [3, 128]);
        let wider_blocks = Set::from_indices(130, [4, 129]);
        let mut result = blocks;
        assert!(catch_unwind(AssertUnwindSafe(|| result &= &wider_blocks)).is_err());
        assert_eq!(result, blocks);
        assert!(catch_unwind(AssertUnwindSafe(|| result |= &wider_blocks)).is_err());
        assert_eq!(result, blocks);
        assert!(catch_unwind(|| blocks.intersects(&wider_blocks)).is_err());
    }

    #[test]
    #[should_panic]
    fn bitsetword_overflow_panics() {
        let _ = BitSetWord::<u32>::new(33);
    }

    #[test]
    #[should_panic]
    fn bitsetvec_overflow_panics() {
        let _ = BitSetVec::<1>::new(129);
    }
}

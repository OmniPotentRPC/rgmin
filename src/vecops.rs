//! The vector seam: every O(n) operation a solver performs, in one
//! place.
#![allow(clippy::assign_op_pattern)]
//!
//! TAO writes each algorithm against PETSc `Vec` -- `VecDot`,
//! `VecAXPY`, `VecNorm` -- and that seam is its entire scaling story:
//! one `blmvm.c` runs serial, distributed, or on device because the
//! solver never touches storage. Here the objective side already has
//! its seam (`eindir` supplies `f` and `g`); this module is the
//! matching one for the solver's own algebra. Algorithms call these
//! functions; storage-specific execution lives behind them.
//!
//! Every reduction here is compensated with the error-free transforms
//! of `rgsafemath-core`. Contiguous `dot` keeps eight `Sum2` partials:
//! each product is split exactly by a fused multiply-add and added by
//! `two_sum`, and the rounding errors collect in a second word per
//! partial. The partials merge as `(p0+p4)`, `(p1+p5)`, `(p2+p6)`,
//! `(p3+p7)` and the tail joins one element at a time. `sum` is the
//! same tree of `two_sum` steps. The result is the plain reduction
//! evaluated as if in twice the working precision, so regrouping a
//! call site moves it by at most a rounding of the final word. A
//! non-finite input or an overflow makes the error word NaN; the
//! reduction then returns the plain IEEE result instead.
//! The `simd` feature compiles that loop with `multiversion` 0.9 for
//! `x86_64+avx512f+fma` (rustc >= 1.89), `x86_64+avx2+fma`,
//! `aarch64+sve`, and `aarch64+neon`, plus the default clone.
//! `RGMIN_SIMD` is `scalar`, `avx2`, `avx512`, `neon`, or `sve`.
//! An unknown name is ignored. A name this CPU cannot run selects
//! the portable `mul_add` path. That path is the bit reference: every
//! step is one correctly rounded add or fused multiply-add in a fixed
//! lane order, so every clone matches it. The `par` feature folds each
//! contiguous chunk of 4096 with that same tree, then merges the chunk
//! accumulators from the first index upward. Element updates use the
//! same chunk size. Thread count does not change a bit.
//!
//! [`Dot2`](crate::vecops::Dot2) gives arrays a `dot2` method with the shapes of ndarray's
//! `dot`: vector-vector, matrix-vector, vector-matrix and
//! matrix-matrix products, each entry one compensated inner product.

use std::cell::Cell;
use std::sync::OnceLock;

use ndarray::{Array1, Array2, ArrayBase, ArrayView1, ArrayView2, Data, Ix1, Ix2};
use rgsafemath_core::{Sum2, two_sum};

/// Eight compensated partials, the ndarray 0.17 fold width.
const W: usize = 8;
/// Fixed `par` chunk length. A multiple of [`W`], independent of the pool size.
#[cfg(feature = "par")]
const PAR_CHUNK: usize = 4096;

/// Below this length the par feature stays on the serial path: on the
/// reference host the rayon reductions measured 2.6x slower than
/// serial at n = 20000 (thread coordination outweighs O(n) arithmetic),
/// so parallel length-n algebra engages only where it has a chance.
#[cfg(feature = "par")]
pub(crate) const PAR_MIN_LEN: usize = 65_536;

/// Kernel clone selected for this thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Path {
    Scalar,
    Avx2,
    Avx512,
    Neon,
    Sve,
}

impl Path {
    fn name(self) -> &'static str {
        match self {
            Path::Scalar => "scalar",
            Path::Avx2 => "avx2",
            Path::Avx512 => "avx512",
            Path::Neon => "neon",
            Path::Sve => "sve",
        }
    }

    fn usable(self) -> bool {
        match self {
            Path::Scalar => true,
            Path::Avx2 => avx2_ready(),
            Path::Avx512 => avx512_ready(),
            Path::Neon => neon_ready(),
            Path::Sve => sve_ready(),
        }
    }
}

#[derive(Clone, Copy)]
enum Choice {
    Auto,
    Forced(Path),
}

thread_local! {
    static FORCE: Cell<Option<Path>> = const { Cell::new(None) };
}

fn parse(name: &str) -> Option<Path> {
    match name {
        "scalar" | "0" => Some(Path::Scalar),
        "avx2" | "avx2fma" => Some(Path::Avx2),
        "avx512" | "avx512f" => Some(Path::Avx512),
        "neon" => Some(Path::Neon),
        "sve" => Some(Path::Sve),
        _ => None,
    }
}

/// `RGMIN_SIMD`, read once. `None` means no override.
fn env_path() -> Option<Path> {
    static CACHED: OnceLock<Option<Path>> = OnceLock::new();
    *CACHED.get_or_init(|| {
        let raw = std::env::var("RGMIN_SIMD").ok()?;
        let path = parse(raw.trim())?;
        Some(if path.usable() { path } else { Path::Scalar })
    })
}

/// Override on this thread, else the cached environment, else multiversion.
fn choice() -> Choice {
    if let Some(path) = FORCE.with(|slot| slot.get()) {
        return Choice::Forced(if path.usable() { path } else { Path::Scalar });
    }
    if let Some(path) = env_path() {
        return Choice::Forced(path);
    }
    Choice::Auto
}

fn avx2_ready() -> bool {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
    {
        false
    }
}

fn avx512_ready() -> bool {
    #[cfg(all(feature = "simd", target_arch = "x86_64", rgmin_avx512))]
    {
        std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(all(feature = "simd", target_arch = "x86_64", rgmin_avx512)))]
    {
        false
    }
}

fn neon_ready() -> bool {
    cfg!(all(
        feature = "simd",
        target_arch = "aarch64",
        target_feature = "neon"
    ))
}

fn sve_ready() -> bool {
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        std::arch::is_aarch64_feature_detected!("sve")
    }
    #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
    {
        false
    }
}

/// The AVX2 clone enables FMA. A CPU with AVX2 and no FMA stays on
/// the portable `mul_add` path, which has the same bits.
#[cfg(feature = "simd")]
fn scalar_gate() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if avx512_ready() {
            return false;
        }
        let avx2 = std::is_x86_feature_detected!("avx2");
        let fma = std::is_x86_feature_detected!("fma");
        avx2 && !fma
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Force one clone on this thread. Unknown names do nothing.
///
/// Returns whether that clone can run here. A known name this CPU
/// cannot run forces scalar and returns false: the path was not exercised.
#[doc(hidden)]
pub fn force_simd_path(name: &str) -> bool {
    let Some(path) = parse(name) else {
        return false;
    };
    let ok = path.usable();
    FORCE.with(|slot| slot.set(Some(if ok { path } else { Path::Scalar })));
    ok
}

/// Drop the per-thread override. The cached `RGMIN_SIMD` value stays.
#[doc(hidden)]
pub fn clear_simd_path() {
    FORCE.with(|slot| slot.set(None));
}

/// Whether this build and this CPU can execute `name`.
#[doc(hidden)]
pub fn simd_clone_usable(name: &str) -> bool {
    parse(name).is_some_and(|path| path.usable())
}

/// `auto` or the override currently in force on this thread.
#[doc(hidden)]
pub fn active_simd_path() -> &'static str {
    match choice() {
        Choice::Auto => "auto",
        Choice::Forced(path) => path.name(),
    }
}

/// `a * b` as its rounded value and the exact rounding error. Inside a
/// clone the fused multiply-add is one instruction; on the portable
/// path it is the `mul_add` of the platform.
#[inline(always)]
fn two_prod_fused(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    (p, a.mul_add(b, -p))
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "fma")]
#[inline(never)]
unsafe fn two_prod_fma3(a: f64, b: f64) -> (f64, f64) {
    two_prod_fused(a, b)
}

/// [`two_prod_fused`] for code outside the clones. A CPU with FMA runs
/// the instruction, so a scalar loop never pays for a library call.
#[inline]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if !matches!(choice(), Choice::Forced(Path::Scalar)) && std::is_x86_feature_detected!("fma") {
        // SAFETY: the CPU reports FMA.
        return unsafe { two_prod_fma3(a, b) };
    }
    two_prod_fused(a, b)
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "fma")]
#[inline(never)]
unsafe fn dot_ordered_fma(x: ArrayView1<f64>, y: ArrayView1<f64>) -> f64 {
    let mut comp = Sum2::new();
    let mut plain = 0.0;
    for i in 0..x.len() {
        let (p, r) = two_prod_fused(x[i], y[i]);
        comp.merge(Sum2::from_parts(p, r));
        plain += p;
    }
    settle(comp, || plain)
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "fma")]
#[inline(never)]
unsafe fn dot3_fma(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    let mut comp = Sum2::new();
    let (p0, r0) = two_prod_fused(a[0], b[0]);
    comp.merge(Sum2::from_parts(p0, r0));
    let (p1, r1) = two_prod_fused(a[1], b[1]);
    comp.merge(Sum2::from_parts(p1, r1));
    let (p2, r2) = two_prod_fused(a[2], b[2]);
    comp.merge(Sum2::from_parts(p2, r2));
    settle(comp, || (p0 + p1) + p2)
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "fma")]
#[inline(never)]
unsafe fn dot_iter_fma(pairs: impl IntoIterator<Item = (f64, f64)>) -> f64 {
    let mut comp = Sum2::new();
    let mut plain = 0.0;
    for (a, b) in pairs {
        let (p, r) = two_prod_fused(a, b);
        comp.merge(Sum2::from_parts(p, r));
        plain += p;
    }
    settle(comp, || plain)
}

macro_rules! dot_w8 {
    ($xs:expr, $ys:expr) => {{
        let xs: &[f64] = $xs;
        let ys: &[f64] = $ys;
        let n = xs.len().min(ys.len());
        let mut i = 0;
        let mut hi = [0.0f64; W];
        let mut lo = [0.0f64; W];
        while i + W <= n {
            for l in 0..W {
                // SAFETY: `i + l < n` because `l < W` and `i + W <= n`.
                let (a, b) = unsafe { (*xs.get_unchecked(i + l), *ys.get_unchecked(i + l)) };
                let (p, r) = two_prod_fused(a, b);
                let (s, q) = two_sum(hi[l], p);
                hi[l] = s;
                lo[l] = lo[l] + (q + r);
            }
            i += W;
        }
        let mut acc = Sum2::new();
        for l in 0..W / 2 {
            let mut pair = Sum2::from_parts(hi[l], lo[l]);
            pair.merge(Sum2::from_parts(hi[l + W / 2], lo[l + W / 2]));
            acc.merge(pair);
        }
        while i < n {
            // SAFETY: `i < n`.
            let (p, r) = unsafe { two_prod_fused(*xs.get_unchecked(i), *ys.get_unchecked(i)) };
            acc.merge(Sum2::from_parts(p, r));
            i += 1;
        }
        acc
    }};
}

macro_rules! diff_sq_w8 {
    ($xs:expr, $ys:expr) => {{
        let xs: &[f64] = $xs;
        let ys: &[f64] = $ys;
        let n = xs.len().min(ys.len());
        let mut i = 0;
        let mut hi = [0.0f64; W];
        let mut lo = [0.0f64; W];
        while i + W <= n {
            for l in 0..W {
                // SAFETY: `i + l < n` because `l < W` and `i + W <= n`.
                let d = unsafe { *xs.get_unchecked(i + l) - *ys.get_unchecked(i + l) };
                let (p, r) = two_prod_fused(d, d);
                let (s, q) = two_sum(hi[l], p);
                hi[l] = s;
                lo[l] = lo[l] + (q + r);
            }
            i += W;
        }
        let mut acc = Sum2::new();
        for l in 0..W / 2 {
            let mut pair = Sum2::from_parts(hi[l], lo[l]);
            pair.merge(Sum2::from_parts(hi[l + W / 2], lo[l + W / 2]));
            acc.merge(pair);
        }
        while i < n {
            // SAFETY: `i < n`.
            let d = unsafe { *xs.get_unchecked(i) - *ys.get_unchecked(i) };
            let (p, r) = two_prod_fused(d, d);
            acc.merge(Sum2::from_parts(p, r));
            i += 1;
        }
        acc
    }};
}

macro_rules! sum_w8 {
    ($xs:expr) => {{
        let xs: &[f64] = $xs;
        let n = xs.len();
        let mut i = 0;
        let mut hi = [0.0f64; W];
        let mut lo = [0.0f64; W];
        while i + W <= n {
            for l in 0..W {
                // SAFETY: `i + l < n` because `l < W` and `i + W <= n`.
                let v = unsafe { *xs.get_unchecked(i + l) };
                let (s, q) = two_sum(hi[l], v);
                hi[l] = s;
                lo[l] = lo[l] + q;
            }
            i += W;
        }
        let mut acc = Sum2::new();
        for l in 0..W / 2 {
            let mut pair = Sum2::from_parts(hi[l], lo[l]);
            pair.merge(Sum2::from_parts(hi[l + W / 2], lo[l + W / 2]));
            acc.merge(pair);
        }
        while i < n {
            // SAFETY: `i < n`.
            unsafe {
                acc.add(*xs.get_unchecked(i));
            }
            i += 1;
        }
        acc
    }};
}

macro_rules! axpy_body {
    ($a:expr, $xs:expr, $ys:expr) => {{
        let a: f64 = $a;
        let xs: &[f64] = $xs;
        let ys: &mut [f64] = $ys;
        for i in 0..xs.len() {
            ys[i] = a.mul_add(xs[i], ys[i]);
        }
    }};
}

macro_rules! scale_body {
    ($a:expr, $ys:expr) => {{
        let a: f64 = $a;
        let ys: &mut [f64] = $ys;
        for p in ys.iter_mut() {
            *p = *p * a;
        }
    }};
}

macro_rules! mul_body {
    ($xs:expr, $ys:expr) => {{
        let xs: &[f64] = $xs;
        let ys: &mut [f64] = $ys;
        let n = xs.len().min(ys.len());
        for i in 0..n {
            ys[i] = ys[i] * xs[i];
        }
    }};
}

macro_rules! div_body {
    ($xs:expr, $ys:expr, $floor:expr) => {{
        let floor: f64 = $floor;
        let xs: &[f64] = $xs;
        let ys: &mut [f64] = $ys;
        let n = xs.len().min(ys.len());
        for i in 0..n {
            ys[i] = ys[i] / xs[i].max(floor);
        }
    }};
}

macro_rules! define_kernels {
    (
        fn $mv:ident($($arg:ident: $ty:ty),*) -> $ret:ty,
        avx2 $avx2:ident,
        avx512 $avx512:ident,
        neon $neon:ident,
        sve $sve:ident,
        $body:ident
    ) => {
        #[cfg(all(feature = "simd", rgmin_avx512))]
        #[inline(never)]
        #[multiversion::multiversion(targets(
            "x86_64+avx512f+fma",
            "x86_64+avx2+fma",
            "aarch64+sve",
            "aarch64+neon"
        ))]
        fn $mv($($arg: $ty),*) -> $ret {
            $body!($($arg),*)
        }

        #[cfg(all(feature = "simd", not(rgmin_avx512)))]
        #[inline(never)]
        #[multiversion::multiversion(targets(
            "x86_64+avx2+fma",
            "aarch64+sve",
            "aarch64+neon"
        ))]
        fn $mv($($arg: $ty),*) -> $ret {
            $body!($($arg),*)
        }

        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        #[target_feature(enable = "avx2,fma")]
        #[inline(never)]
        unsafe fn $avx2($($arg: $ty),*) -> $ret {
            $body!($($arg),*)
        }

        #[cfg(all(feature = "simd", target_arch = "x86_64", rgmin_avx512))]
        #[target_feature(enable = "avx512f,fma")]
        #[inline(never)]
        unsafe fn $avx512($($arg: $ty),*) -> $ret {
            $body!($($arg),*)
        }

        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        #[target_feature(enable = "neon")]
        #[inline(never)]
        unsafe fn $neon($($arg: $ty),*) -> $ret {
            $body!($($arg),*)
        }

        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        #[target_feature(enable = "sve")]
        #[inline(never)]
        unsafe fn $sve($($arg: $ty),*) -> $ret {
            $body!($($arg),*)
        }
    };
}

define_kernels!(
    fn dot_mv(xs: &[f64], ys: &[f64]) -> Sum2,
    avx2 dot_avx2_version,
    avx512 dot_avx512_version,
    neon dot_neon_version,
    sve dot_sve_version,
    dot_w8
);
define_kernels!(
    fn diff_sq_mv(xs: &[f64], ys: &[f64]) -> Sum2,
    avx2 diff_sq_avx2_version,
    avx512 diff_sq_avx512_version,
    neon diff_sq_neon_version,
    sve diff_sq_sve_version,
    diff_sq_w8
);
define_kernels!(
    fn sum_mv(xs: &[f64]) -> Sum2,
    avx2 sum_avx2_version,
    avx512 sum_avx512_version,
    neon sum_neon_version,
    sve sum_sve_version,
    sum_w8
);
define_kernels!(
    fn axpy_mv(a: f64, xs: &[f64], ys: &mut [f64]) -> (),
    avx2 axpy_avx2_version,
    avx512 axpy_avx512_version,
    neon axpy_neon_version,
    sve axpy_sve_version,
    axpy_body
);
define_kernels!(
    fn scale_mv(a: f64, ys: &mut [f64]) -> (),
    avx2 scale_avx2_version,
    avx512 scale_avx512_version,
    neon scale_neon_version,
    sve scale_sve_version,
    scale_body
);
define_kernels!(
    fn mul_mv(xs: &[f64], ys: &mut [f64]) -> (),
    avx2 mul_avx2_version,
    avx512 mul_avx512_version,
    neon mul_neon_version,
    sve mul_sve_version,
    mul_body
);
define_kernels!(
    fn div_mv(xs: &[f64], ys: &mut [f64], floor: f64) -> (),
    avx2 div_avx2_version,
    avx512 div_avx512_version,
    neon div_neon_version,
    sve div_sve_version,
    div_body
);

// The portable bodies, each compiled once. Every scalar arm of the dispatch
// calls these. Expanding the body in each arm repeated it up to four times in
// one caller, and rustc 1.100.1 then crashed in LLVM's SLP vectorizer.
#[inline(never)]
fn dot_scalar(xs: &[f64], ys: &[f64]) -> Sum2 {
    dot_w8!(xs, ys)
}

#[inline(never)]
fn diff_sq_scalar(xs: &[f64], ys: &[f64]) -> Sum2 {
    diff_sq_w8!(xs, ys)
}

#[inline(never)]
fn sum_scalar(xs: &[f64]) -> Sum2 {
    sum_w8!(xs)
}

macro_rules! dispatch_dot {
    ($choice:expr, $xs:expr, $ys:expr) => {{
        match $choice {
            Choice::Forced(Path::Scalar) => dot_scalar($xs, $ys),
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            Choice::Forced(Path::Avx2) => unsafe { dot_avx2_version($xs, $ys) },
            #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
            Choice::Forced(Path::Avx2) => dot_scalar($xs, $ys),
            #[cfg(all(feature = "simd", target_arch = "x86_64", rgmin_avx512))]
            Choice::Forced(Path::Avx512) => unsafe { dot_avx512_version($xs, $ys) },
            #[cfg(not(all(feature = "simd", target_arch = "x86_64", rgmin_avx512)))]
            Choice::Forced(Path::Avx512) => dot_scalar($xs, $ys),
            #[cfg(all(feature = "simd", target_arch = "aarch64"))]
            Choice::Forced(Path::Neon) => unsafe { dot_neon_version($xs, $ys) },
            #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
            Choice::Forced(Path::Neon) => dot_scalar($xs, $ys),
            #[cfg(all(feature = "simd", target_arch = "aarch64"))]
            Choice::Forced(Path::Sve) => unsafe { dot_sve_version($xs, $ys) },
            #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
            Choice::Forced(Path::Sve) => dot_scalar($xs, $ys),
            #[cfg(feature = "simd")]
            Choice::Auto => {
                if scalar_gate() {
                    dot_scalar($xs, $ys)
                } else {
                    dot_mv($xs, $ys)
                }
            }
            #[cfg(not(feature = "simd"))]
            Choice::Auto => dot_scalar($xs, $ys),
        }
    }};
}

macro_rules! dispatch_diff_sq {
    ($choice:expr, $xs:expr, $ys:expr) => {{
        match $choice {
            Choice::Forced(Path::Scalar) => diff_sq_scalar($xs, $ys),
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            Choice::Forced(Path::Avx2) => unsafe { diff_sq_avx2_version($xs, $ys) },
            #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
            Choice::Forced(Path::Avx2) => diff_sq_scalar($xs, $ys),
            #[cfg(all(feature = "simd", target_arch = "x86_64", rgmin_avx512))]
            Choice::Forced(Path::Avx512) => unsafe { diff_sq_avx512_version($xs, $ys) },
            #[cfg(not(all(feature = "simd", target_arch = "x86_64", rgmin_avx512)))]
            Choice::Forced(Path::Avx512) => diff_sq_scalar($xs, $ys),
            #[cfg(all(feature = "simd", target_arch = "aarch64"))]
            Choice::Forced(Path::Neon) => unsafe { diff_sq_neon_version($xs, $ys) },
            #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
            Choice::Forced(Path::Neon) => diff_sq_scalar($xs, $ys),
            #[cfg(all(feature = "simd", target_arch = "aarch64"))]
            Choice::Forced(Path::Sve) => unsafe { diff_sq_sve_version($xs, $ys) },
            #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
            Choice::Forced(Path::Sve) => diff_sq_scalar($xs, $ys),
            #[cfg(feature = "simd")]
            Choice::Auto => {
                if scalar_gate() {
                    diff_sq_scalar($xs, $ys)
                } else {
                    diff_sq_mv($xs, $ys)
                }
            }
            #[cfg(not(feature = "simd"))]
            Choice::Auto => diff_sq_scalar($xs, $ys),
        }
    }};
}

/// The compensated value, or the plain IEEE reduction when a
/// non-finite term or an overflow left the error word NaN.
fn settle(acc: Sum2, plain: impl FnOnce() -> f64) -> f64 {
    let value = acc.value();
    if value.is_nan() { plain() } else { value }
}

fn dot_plain(xs: &[f64], ys: &[f64]) -> f64 {
    let mut acc = 0.0;
    for (x, y) in xs.iter().zip(ys) {
        acc += x * y;
    }
    acc
}

fn diff_sq_plain(xs: &[f64], ys: &[f64]) -> f64 {
    let mut acc = 0.0;
    for (&x, &y) in xs.iter().zip(ys) {
        let d = x - y;
        acc += d * d;
    }
    acc
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "fma")]
#[inline(never)]
unsafe fn dot_short_fma(xs: &[f64], ys: &[f64]) -> Sum2 {
    let mut acc = Sum2::new();
    for (&x, &y) in xs.iter().zip(ys) {
        let (p, r) = two_prod_fused(x, y);
        acc.merge(Sum2::from_parts(p, r));
    }
    acc
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "fma")]
#[inline(never)]
unsafe fn diff_sq_short_fma(xs: &[f64], ys: &[f64]) -> Sum2 {
    let mut acc = Sum2::new();
    for (&x, &y) in xs.iter().zip(ys) {
        let d = x - y;
        let (p, r) = two_prod_fused(d, d);
        acc.merge(Sum2::from_parts(p, r));
    }
    acc
}

fn sum_plain(xs: &[f64]) -> f64 {
    let mut acc = 0.0;
    for x in xs {
        acc += x;
    }
    acc
}

fn dot_contiguous(xs: &[f64], ys: &[f64]) -> f64 {
    let picked = choice();
    if xs.len() < W {
        // Shorter than one block: the kernel is its tail loop alone.
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        if !matches!(picked, Choice::Forced(Path::Scalar)) && std::is_x86_feature_detected!("fma") {
            // SAFETY: runtime check confirmed hardware FMA.
            let acc = unsafe { dot_short_fma(xs, ys) };
            return settle(acc, || dot_plain(xs, ys));
        }
        let mut acc = Sum2::new();
        for (&x, &y) in xs.iter().zip(ys) {
            let (p, r) = two_prod_fused(x, y);
            acc.merge(Sum2::from_parts(p, r));
        }
        return settle(acc, || dot_plain(xs, ys));
    }
    #[cfg(feature = "par")]
    if matches!(picked, Choice::Auto) && xs.len() >= PAR_MIN_LEN {
        return settle(dot_parallel(picked, xs, ys), || dot_plain(xs, ys));
    }
    settle(dispatch_dot!(picked, xs, ys), || dot_plain(xs, ys))
}

fn diff_sq_contiguous(xs: &[f64], ys: &[f64]) -> f64 {
    let picked = choice();
    if xs.len() < W {
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        if !matches!(picked, Choice::Forced(Path::Scalar)) && std::is_x86_feature_detected!("fma") {
            // SAFETY: runtime check confirmed hardware FMA.
            let acc = unsafe { diff_sq_short_fma(xs, ys) };
            return settle(acc, || diff_sq_plain(xs, ys));
        }
        let mut acc = Sum2::new();
        for (&x, &y) in xs.iter().zip(ys) {
            let d = x - y;
            let (p, r) = two_prod_fused(d, d);
            acc.merge(Sum2::from_parts(p, r));
        }
        return settle(acc, || diff_sq_plain(xs, ys));
    }
    #[cfg(feature = "par")]
    if matches!(picked, Choice::Auto) && xs.len() >= PAR_MIN_LEN {
        return settle(diff_sq_parallel(picked, xs, ys), || diff_sq_plain(xs, ys));
    }
    settle(dispatch_diff_sq!(picked, xs, ys), || diff_sq_plain(xs, ys))
}

macro_rules! dispatch_sum {
    ($choice:expr, $xs:expr) => {{
        match $choice {
            Choice::Forced(Path::Scalar) => sum_scalar($xs),
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            Choice::Forced(Path::Avx2) => unsafe { sum_avx2_version($xs) },
            #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
            Choice::Forced(Path::Avx2) => sum_scalar($xs),
            #[cfg(all(feature = "simd", target_arch = "x86_64", rgmin_avx512))]
            Choice::Forced(Path::Avx512) => unsafe { sum_avx512_version($xs) },
            #[cfg(not(all(feature = "simd", target_arch = "x86_64", rgmin_avx512)))]
            Choice::Forced(Path::Avx512) => sum_scalar($xs),
            #[cfg(all(feature = "simd", target_arch = "aarch64"))]
            Choice::Forced(Path::Neon) => unsafe { sum_neon_version($xs) },
            #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
            Choice::Forced(Path::Neon) => sum_scalar($xs),
            #[cfg(all(feature = "simd", target_arch = "aarch64"))]
            Choice::Forced(Path::Sve) => unsafe { sum_sve_version($xs) },
            #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
            Choice::Forced(Path::Sve) => sum_scalar($xs),
            #[cfg(feature = "simd")]
            Choice::Auto => {
                if scalar_gate() {
                    sum_scalar($xs)
                } else {
                    sum_mv($xs)
                }
            }
            #[cfg(not(feature = "simd"))]
            Choice::Auto => sum_scalar($xs),
        }
    }};
}

fn sum_contiguous(xs: &[f64]) -> f64 {
    if xs.len() < W {
        // Shorter than one block: the kernel is its tail loop alone.
        let mut acc = Sum2::new();
        for x in xs {
            acc.add(*x);
        }
        return settle(acc, || sum_plain(xs));
    }
    let picked = choice();
    #[cfg(feature = "par")]
    if matches!(picked, Choice::Auto) && xs.len() >= PAR_MIN_LEN {
        return settle(sum_parallel(picked, xs), || sum_plain(xs));
    }
    settle(dispatch_sum!(picked, xs), || sum_plain(xs))
}

#[cfg(feature = "par")]
fn merge_in_index_order(parts: Vec<Sum2>) -> Sum2 {
    let mut acc = Sum2::new();
    for part in parts {
        acc.merge(part);
    }
    acc
}

#[cfg(feature = "par")]
fn dot_parallel(picked: Choice, xs: &[f64], ys: &[f64]) -> Sum2 {
    use rayon::prelude::*;
    let parts: Vec<Sum2> = xs
        .par_chunks(PAR_CHUNK)
        .zip(ys.par_chunks(PAR_CHUNK))
        .map(move |(cx, cy)| dispatch_dot!(picked, cx, cy))
        .collect();
    merge_in_index_order(parts)
}

#[cfg(feature = "par")]
fn diff_sq_parallel(picked: Choice, xs: &[f64], ys: &[f64]) -> Sum2 {
    use rayon::prelude::*;
    let parts: Vec<Sum2> = xs
        .par_chunks(PAR_CHUNK)
        .zip(ys.par_chunks(PAR_CHUNK))
        .map(move |(cx, cy)| dispatch_diff_sq!(picked, cx, cy))
        .collect();
    merge_in_index_order(parts)
}

#[cfg(feature = "par")]
fn sum_parallel(picked: Choice, xs: &[f64]) -> Sum2 {
    use rayon::prelude::*;
    let parts: Vec<Sum2> = xs
        .par_chunks(PAR_CHUNK)
        .map(move |cx| dispatch_sum!(picked, cx))
        .collect();
    merge_in_index_order(parts)
}

#[cfg(feature = "par")]
fn par_chunks_zip(xs: &[f64], ys: &mut [f64], f: impl Fn(&[f64], &mut [f64]) + Sync + Send) {
    use rayon::prelude::*;
    if ys.len() < PAR_MIN_LEN {
        f(xs, ys);
        return;
    }
    ys.par_chunks_mut(PAR_CHUNK)
        .zip(xs.par_chunks(PAR_CHUNK))
        .for_each(|(cy, cx)| f(cx, cy));
}

#[cfg(feature = "par")]
fn par_chunks_mut(ys: &mut [f64], f: impl Fn(&mut [f64]) + Sync + Send) {
    use rayon::prelude::*;
    if ys.len() < PAR_MIN_LEN {
        f(ys);
        return;
    }
    ys.par_chunks_mut(PAR_CHUNK).for_each(f);
}

fn axpy_one(picked: Choice, a: f64, xs: &[f64], ys: &mut [f64]) {
    match picked {
        Choice::Forced(Path::Scalar) => axpy_body!(a, xs, ys),
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        Choice::Forced(Path::Avx2) => unsafe { axpy_avx2_version(a, xs, ys) },
        #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
        Choice::Forced(Path::Avx2) => axpy_body!(a, xs, ys),
        #[cfg(all(feature = "simd", target_arch = "x86_64", rgmin_avx512))]
        Choice::Forced(Path::Avx512) => unsafe { axpy_avx512_version(a, xs, ys) },
        #[cfg(not(all(feature = "simd", target_arch = "x86_64", rgmin_avx512)))]
        Choice::Forced(Path::Avx512) => axpy_body!(a, xs, ys),
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        Choice::Forced(Path::Neon) => unsafe { axpy_neon_version(a, xs, ys) },
        #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
        Choice::Forced(Path::Neon) => axpy_body!(a, xs, ys),
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        Choice::Forced(Path::Sve) => unsafe { axpy_sve_version(a, xs, ys) },
        #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
        Choice::Forced(Path::Sve) => axpy_body!(a, xs, ys),
        #[cfg(feature = "simd")]
        Choice::Auto => {
            if scalar_gate() {
                axpy_body!(a, xs, ys);
            } else {
                axpy_mv(a, xs, ys);
            }
        }
        #[cfg(not(feature = "simd"))]
        Choice::Auto => axpy_body!(a, xs, ys),
    }
}

fn scale_one(picked: Choice, a: f64, ys: &mut [f64]) {
    match picked {
        Choice::Forced(Path::Scalar) => scale_body!(a, ys),
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        Choice::Forced(Path::Avx2) => unsafe { scale_avx2_version(a, ys) },
        #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
        Choice::Forced(Path::Avx2) => scale_body!(a, ys),
        #[cfg(all(feature = "simd", target_arch = "x86_64", rgmin_avx512))]
        Choice::Forced(Path::Avx512) => unsafe { scale_avx512_version(a, ys) },
        #[cfg(not(all(feature = "simd", target_arch = "x86_64", rgmin_avx512)))]
        Choice::Forced(Path::Avx512) => scale_body!(a, ys),
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        Choice::Forced(Path::Neon) => unsafe { scale_neon_version(a, ys) },
        #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
        Choice::Forced(Path::Neon) => scale_body!(a, ys),
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        Choice::Forced(Path::Sve) => unsafe { scale_sve_version(a, ys) },
        #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
        Choice::Forced(Path::Sve) => scale_body!(a, ys),
        #[cfg(feature = "simd")]
        Choice::Auto => {
            if scalar_gate() {
                scale_body!(a, ys);
            } else {
                scale_mv(a, ys);
            }
        }
        #[cfg(not(feature = "simd"))]
        Choice::Auto => scale_body!(a, ys),
    }
}

fn mul_one(picked: Choice, xs: &[f64], ys: &mut [f64]) {
    match picked {
        Choice::Forced(Path::Scalar) => mul_body!(xs, ys),
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        Choice::Forced(Path::Avx2) => unsafe { mul_avx2_version(xs, ys) },
        #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
        Choice::Forced(Path::Avx2) => mul_body!(xs, ys),
        #[cfg(all(feature = "simd", target_arch = "x86_64", rgmin_avx512))]
        Choice::Forced(Path::Avx512) => unsafe { mul_avx512_version(xs, ys) },
        #[cfg(not(all(feature = "simd", target_arch = "x86_64", rgmin_avx512)))]
        Choice::Forced(Path::Avx512) => mul_body!(xs, ys),
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        Choice::Forced(Path::Neon) => unsafe { mul_neon_version(xs, ys) },
        #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
        Choice::Forced(Path::Neon) => mul_body!(xs, ys),
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        Choice::Forced(Path::Sve) => unsafe { mul_sve_version(xs, ys) },
        #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
        Choice::Forced(Path::Sve) => mul_body!(xs, ys),
        #[cfg(feature = "simd")]
        Choice::Auto => {
            if scalar_gate() {
                mul_body!(xs, ys);
            } else {
                mul_mv(xs, ys);
            }
        }
        #[cfg(not(feature = "simd"))]
        Choice::Auto => mul_body!(xs, ys),
    }
}

fn div_one(picked: Choice, xs: &[f64], ys: &mut [f64], floor: f64) {
    match picked {
        Choice::Forced(Path::Scalar) => div_body!(xs, ys, floor),
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        Choice::Forced(Path::Avx2) => unsafe { div_avx2_version(xs, ys, floor) },
        #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
        Choice::Forced(Path::Avx2) => div_body!(xs, ys, floor),
        #[cfg(all(feature = "simd", target_arch = "x86_64", rgmin_avx512))]
        Choice::Forced(Path::Avx512) => unsafe { div_avx512_version(xs, ys, floor) },
        #[cfg(not(all(feature = "simd", target_arch = "x86_64", rgmin_avx512)))]
        Choice::Forced(Path::Avx512) => div_body!(xs, ys, floor),
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        Choice::Forced(Path::Neon) => unsafe { div_neon_version(xs, ys, floor) },
        #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
        Choice::Forced(Path::Neon) => div_body!(xs, ys, floor),
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        Choice::Forced(Path::Sve) => unsafe { div_sve_version(xs, ys, floor) },
        #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
        Choice::Forced(Path::Sve) => div_body!(xs, ys, floor),
        #[cfg(feature = "simd")]
        Choice::Auto => {
            if scalar_gate() {
                div_body!(xs, ys, floor);
            } else {
                div_mv(xs, ys, floor);
            }
        }
        #[cfg(not(feature = "simd"))]
        Choice::Auto => div_body!(xs, ys, floor),
    }
}

/// A compensated running sum for scalar loops.
///
/// Terms and products enter through the error-free transforms of
/// `Sum2`. The plain IEEE sum is carried alongside and returned when a
/// non-finite term or an overflow left the error word NaN.
#[derive(Clone, Copy, Debug, Default)]
pub struct Acc {
    comp: Sum2,
    plain: f64,
}

impl Acc {
    /// An empty sum.
    pub const fn new() -> Self {
        Self {
            comp: Sum2::new(),
            plain: 0.0,
        }
    }

    /// A sum that starts at `initial`.
    pub const fn from_value(initial: f64) -> Self {
        Self {
            comp: Sum2::from_value(initial),
            plain: initial,
        }
    }

    /// Add `v`.
    #[inline]
    pub fn add(&mut self, v: f64) {
        self.comp.add(v);
        self.plain += v;
    }

    /// Add `a * b` without rounding the product.
    #[inline]
    pub fn add_prod(&mut self, a: f64, b: f64) {
        let (p, r) = two_prod(a, b);
        self.comp.merge(Sum2::from_parts(p, r));
        self.plain += p;
    }

    /// Subtract `a * b` without rounding the product.
    #[inline]
    pub fn sub_prod(&mut self, a: f64, b: f64) {
        self.add_prod(-a, b);
    }

    /// The compensated total.
    #[inline]
    pub fn value(&self) -> f64 {
        settle(self.comp, || self.plain)
    }
}

/// `x . y` accumulated from the first index upward.
///
/// [`dot`] splits the products over eight partials. This loop keeps
/// one compensated accumulator in element order, for noise
/// projections.
pub fn dot_ordered(x: ArrayView1<f64>, y: ArrayView1<f64>) -> f64 {
    debug_assert_eq!(x.len(), y.len());
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if !matches!(choice(), Choice::Forced(Path::Scalar)) && std::is_x86_feature_detected!("fma") {
        // SAFETY: runtime check confirmed hardware FMA.
        return unsafe { dot_ordered_fma(x, y) };
    }
    let mut acc = Acc::new();
    for i in 0..x.len() {
        acc.add_prod(x[i], y[i]);
    }
    acc.value()
}

/// `x . y`.
pub fn dot(x: ArrayView1<f64>, y: ArrayView1<f64>) -> f64 {
    assert_eq!(x.len(), y.len());
    match (x.as_slice(), y.as_slice()) {
        (Some(xs), Some(ys)) => dot_contiguous(xs, ys),
        // A strided view has the same element order. Copying into the
        // contiguous kernel keeps the same tree, including chunks.
        _ => {
            let xs: Vec<f64> = x.iter().copied().collect();
            let ys: Vec<f64> = y.iter().copied().collect();
            dot_contiguous(&xs, &ys)
        }
    }
}

/// `x . y` over the common prefix, for callers that paired the two
/// vectors with `zip`.
pub fn dot_prefix(x: ArrayView1<f64>, y: ArrayView1<f64>) -> f64 {
    let n = x.len().min(y.len());
    dot(x.slice(ndarray::s![..n]), y.slice(ndarray::s![..n]))
}

/// `x . y` for slices, the same kernel as [`dot`].
pub fn dot_slice(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len());
    dot_contiguous(x, y)
}

/// `sum_i x_i` for a slice, the same kernel as [`sum`].
pub fn sum_slice(x: &[f64]) -> f64 {
    sum_contiguous(x)
}

/// `||x||_2` for a slice, the same kernel as [`nrm2`].
pub fn nrm2_slice(x: &[f64]) -> f64 {
    dot_contiguous(x, x).sqrt()
}

/// `y += a x` for slices, the kernel of [`axpy`] on one thread.
pub(crate) fn axpy_slice(a: f64, x: &[f64], y: &mut [f64]) {
    assert_eq!(x.len(), y.len());
    axpy_one(choice(), a, x, y);
}

/// `y *= a` for a slice, the kernel of [`scale`] on one thread.
pub(crate) fn scale_slice(a: f64, y: &mut [f64]) {
    scale_one(choice(), a, y);
}

/// `||x||_2` without overflow or underflow of the squares.
///
/// Delegates to `rgsafemath_core::blue_norm2`, which runs a single-pass
/// SIMD compensated reduction in the safe exponent band and falls back to
/// exact power-of-two Blue scaling for subnormal or huge entries.
/// NaN gives NaN and an infinite entry gives infinity.
pub fn nrm2_scaled(x: &[f64]) -> f64 {
    rgsafemath_core::blue_norm2(x)
}

/// `a . b` for two 3-vectors, one accumulator in component order.
pub fn dot3(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if !matches!(choice(), Choice::Forced(Path::Scalar)) && std::is_x86_feature_detected!("fma") {
        // SAFETY: runtime check confirmed hardware FMA.
        return unsafe { dot3_fma(a, b) };
    }
    let mut acc = Acc::new();
    acc.add_prod(a[0], b[0]);
    acc.add_prod(a[1], b[1]);
    acc.add_prod(a[2], b[2]);
    acc.value()
}

/// `sum_i x_i` over any iterator, one accumulator in iteration order.
pub fn sum_iter(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut acc = Acc::new();
    for v in values {
        acc.add(v);
    }
    acc.value()
}

/// `sum_i a_i b_i` over any iterator of pairs, one accumulator in
/// iteration order.
pub fn dot_iter(pairs: impl IntoIterator<Item = (f64, f64)>) -> f64 {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if !matches!(choice(), Choice::Forced(Path::Scalar)) && std::is_x86_feature_detected!("fma") {
        // SAFETY: runtime check confirmed hardware FMA.
        return unsafe { dot_iter_fma(pairs) };
    }
    let mut acc = Acc::new();
    for (a, b) in pairs {
        acc.add_prod(a, b);
    }
    acc.value()
}

fn row_major(a: ArrayView2<'_, f64>) -> std::borrow::Cow<'_, [f64]> {
    match a.to_slice() {
        Some(s) => std::borrow::Cow::Borrowed(s),
        None => std::borrow::Cow::Owned(a.iter().copied().collect()),
    }
}

/// The numbers of `v` in their order, borrowed where they are contiguous.
pub(crate) fn contiguous_slice(v: ArrayView1<'_, f64>) -> std::borrow::Cow<'_, [f64]> {
    match v.to_slice() {
        Some(s) => std::borrow::Cow::Borrowed(s),
        None => std::borrow::Cow::Owned(v.iter().copied().collect()),
    }
}

/// `A x`, each entry one [`dot`] of a row with `x`.
pub fn gemv(a: ArrayView2<f64>, x: ArrayView1<f64>) -> Array1<f64> {
    let (m, k) = a.dim();
    assert_eq!(k, x.len());
    let rows = row_major(a);
    let xs = contiguous_slice(x);
    Array1::from_shape_fn(m, |i| dot_contiguous(&rows[i * k..(i + 1) * k], &xs))
}

/// `A B`, each entry one [`dot`] of a row of `A` with a column of `B`.
pub fn gemm(a: ArrayView2<f64>, b: ArrayView2<f64>) -> Array2<f64> {
    let (m, k) = a.dim();
    let (bk, n) = b.dim();
    assert_eq!(k, bk);
    let rows = row_major(a);
    // Columns of `B` laid out as contiguous rows.
    let cols: Vec<f64> = b.t().iter().copied().collect();
    Array2::from_shape_fn((m, n), |(i, j)| {
        dot_contiguous(&rows[i * k..(i + 1) * k], &cols[j * k..(j + 1) * k])
    })
}

/// Compensated products with the shapes of ndarray's `dot`.
pub trait Dot2<Rhs: ?Sized> {
    /// A scalar for two vectors, otherwise the product array.
    type Output;
    /// The product of `self` and `rhs`, each entry one [`dot`].
    fn dot2(&self, rhs: &Rhs) -> Self::Output;
}

impl<S, S2> Dot2<ArrayBase<S2, Ix1>> for ArrayBase<S, Ix1>
where
    S: Data<Elem = f64>,
    S2: Data<Elem = f64>,
{
    type Output = f64;
    fn dot2(&self, rhs: &ArrayBase<S2, Ix1>) -> f64 {
        dot(self.view(), rhs.view())
    }
}

impl<S, S2> Dot2<ArrayBase<S2, Ix1>> for ArrayBase<S, Ix2>
where
    S: Data<Elem = f64>,
    S2: Data<Elem = f64>,
{
    type Output = Array1<f64>;
    fn dot2(&self, rhs: &ArrayBase<S2, Ix1>) -> Array1<f64> {
        gemv(self.view(), rhs.view())
    }
}

impl<S, S2> Dot2<ArrayBase<S2, Ix2>> for ArrayBase<S, Ix1>
where
    S: Data<Elem = f64>,
    S2: Data<Elem = f64>,
{
    type Output = Array1<f64>;
    fn dot2(&self, rhs: &ArrayBase<S2, Ix2>) -> Array1<f64> {
        gemv(rhs.t(), self.view())
    }
}

impl<S, S2> Dot2<ArrayBase<S2, Ix2>> for ArrayBase<S, Ix2>
where
    S: Data<Elem = f64>,
    S2: Data<Elem = f64>,
{
    type Output = Array2<f64>;
    fn dot2(&self, rhs: &ArrayBase<S2, Ix2>) -> Array2<f64> {
        gemm(self.view(), rhs.view())
    }
}

/// `y += a x`.
pub fn axpy(a: f64, x: ArrayView1<f64>, y: &mut Array1<f64>) {
    assert_eq!(x.len(), y.len());
    let picked = choice();
    match (x.as_slice(), y.as_slice_mut()) {
        (Some(xs), Some(ys)) => {
            #[cfg(feature = "par")]
            {
                par_chunks_zip(xs, ys, move |cx, cy| axpy_one(picked, a, cx, cy));
            }
            #[cfg(not(feature = "par"))]
            {
                axpy_one(picked, a, xs, ys);
            }
        }
        _ => {
            for i in 0..x.len() {
                y[i] = a.mul_add(x[i], y[i]);
            }
        }
    }
}

/// `sum_i x_i`.
pub fn sum(x: ArrayView1<f64>) -> f64 {
    if let Some(xs) = x.as_slice() {
        sum_contiguous(xs)
    } else {
        let xs: Vec<f64> = x.iter().copied().collect();
        sum_contiguous(&xs)
    }
}

/// `||x||_2`.
pub fn nrm2(x: ArrayView1<f64>) -> f64 {
    dot(x, x).sqrt()
}

/// `||x - y||_2`, the same bits as [`nrm2`] of the stored difference.
///
/// Each element is subtracted once and the squares then fold through
/// [`nrm2`], including its eight compensated partials and any SIMD
/// clone that tree selects. Above the parallel cutoff that is also how a long
/// `d · d` folds, so the two lengths agree.
pub fn nrm2_diff(x: ArrayView1<f64>, y: ArrayView1<f64>) -> f64 {
    assert_eq!(x.len(), y.len());
    match (x.as_slice(), y.as_slice()) {
        (Some(xs), Some(ys)) => diff_sq_contiguous(xs, ys).sqrt(),
        _ => nrm2((&x.to_owned() - &y).view()),
    }
}

/// `y *= a`.
pub fn scale(a: f64, y: &mut Array1<f64>) {
    let picked = choice();
    match y.as_slice_mut() {
        Some(ys) => {
            #[cfg(feature = "par")]
            {
                par_chunks_mut(ys, move |cy| scale_one(picked, a, cy));
            }
            #[cfg(not(feature = "par"))]
            {
                scale_one(picked, a, ys);
            }
        }
        None => y.mapv_inplace(|v| v * a),
    }
}

/// `y[i] *= x[i]`.
pub fn mul_assign(x: ArrayView1<f64>, y: &mut Array1<f64>) {
    let n = x.len().min(y.len());
    let picked = choice();
    match (x.as_slice(), y.as_slice_mut()) {
        (Some(xs), Some(ys)) => {
            #[cfg(feature = "par")]
            {
                par_chunks_zip(&xs[..n], &mut ys[..n], move |cx, cy| {
                    mul_one(picked, cx, cy)
                });
            }
            #[cfg(not(feature = "par"))]
            {
                mul_one(picked, &xs[..n], &mut ys[..n]);
            }
        }
        _ => {
            for i in 0..n {
                y[i] *= x[i];
            }
        }
    }
}

/// `y[i] /= x[i].max(floor)`.
pub fn div_assign_floor(x: ArrayView1<f64>, y: &mut Array1<f64>, floor: f64) {
    let n = x.len().min(y.len());
    let picked = choice();
    match (x.as_slice(), y.as_slice_mut()) {
        (Some(xs), Some(ys)) => {
            #[cfg(feature = "par")]
            {
                par_chunks_zip(&xs[..n], &mut ys[..n], move |cx, cy| {
                    div_one(picked, cx, cy, floor);
                });
            }
            #[cfg(not(feature = "par"))]
            {
                div_one(picked, &xs[..n], &mut ys[..n], floor);
            }
        }
        _ => {
            for i in 0..n {
                y[i] /= x[i].max(floor);
            }
        }
    }
}

/// `||x||_inf`, infinity on any non-finite component: a broken vector
/// is never a small one.
pub fn nrminf(x: ArrayView1<f64>) -> f64 {
    fn fold(xs: &[f64]) -> f64 {
        let mut m = 0.0_f64;
        for v in xs {
            if !v.is_finite() {
                return f64::INFINITY;
            }
            m = m.max(v.abs());
        }
        m
    }
    let Some(xs) = x.as_slice() else {
        let mut m = 0.0_f64;
        for v in x.iter() {
            if !v.is_finite() {
                return f64::INFINITY;
            }
            m = m.max(v.abs());
        }
        return m;
    };
    #[cfg(feature = "par")]
    if xs.len() >= PAR_MIN_LEN {
        use rayon::prelude::*;
        let parts: Vec<f64> = xs.par_chunks(PAR_CHUNK).map(fold).collect();
        let mut m = 0.0_f64;
        for part in parts {
            if !part.is_finite() {
                return f64::INFINITY;
            }
            m = m.max(part);
        }
        return m;
    }
    fold(xs)
}

/// A solver-owned vector: storage plus the DLPack device it lives on.
///
/// This is the seam's storage handle (nbgu step of the TAO `Vec`
/// story): solvers hold `Vector`s and call the `v*` operations, which
/// dispatch on the device tag. The CPU arm wraps the crate's ndarray
/// storage at zero cost, so it is bit-identical to calling the slice
/// operations directly. A non-CPU tag needs a kernel backend behind
/// this seam; without one, construction fails loudly rather than
/// staging device data through the host, which the single-copy waist
/// contract forbids.
#[derive(Debug)]
pub struct Vector {
    data: Array1<f64>,
    device: dlpk::sys::DLDevice,
}

const CPU: dlpk::sys::DLDevice = dlpk::sys::DLDevice {
    device_type: dlpk::sys::DLDeviceType::kDLCPU,
    device_id: 0,
};

impl Vector {
    /// A zero CPU vector of length `n`.
    pub fn zeros_cpu(n: usize) -> Self {
        Self {
            data: Array1::zeros(n),
            device: CPU,
        }
    }

    /// Wrap host storage as a CPU vector. No copy.
    pub fn from_host(data: Array1<f64>) -> Self {
        Self { data, device: CPU }
    }

    /// Claim `data` for `device`. Only the CPU has a backend today;
    /// any other tag is refused so device data is never silently
    /// staged through the host.
    pub fn try_on(device: dlpk::sys::DLDevice, data: Array1<f64>) -> crate::Result<Self> {
        if device.device_type == dlpk::sys::DLDeviceType::kDLCPU {
            Ok(Self { data, device })
        } else {
            Err(crate::Error::UnsupportedDevice {
                device_type: device.device_type as i32,
            })
        }
    }

    /// The device this vector lives on.
    pub fn device(&self) -> dlpk::sys::DLDevice {
        self.device
    }

    /// Host view of the CPU arm.
    pub fn host_view(&self) -> ArrayView1<'_, f64> {
        self.data.view()
    }

    /// Mutable host storage of the CPU arm.
    pub fn host_mut(&mut self) -> &mut Array1<f64> {
        &mut self.data
    }

    /// Unwrap into host storage.
    pub fn into_host(self) -> Array1<f64> {
        self.data
    }
}

/// `x . y` on the vectors' device.
pub fn vdot(x: &Vector, y: &Vector) -> f64 {
    dot(x.data.view(), y.data.view())
}

/// `y += a x` on the vectors' device.
pub fn vaxpy(a: f64, x: &Vector, y: &mut Vector) {
    axpy(a, x.data.view(), &mut y.data);
}

/// `||x||_2` on the vector's device.
pub fn vnrm2(x: &Vector) -> f64 {
    nrm2(x.data.view())
}

/// `||x||_inf` on the vector's device, infinity on non-finite.
pub fn vnrminf(x: &Vector) -> f64 {
    nrminf(x.data.view())
}

/// `sum_i x_i` on the vector's device.
pub fn vsum(x: &Vector) -> f64 {
    sum(x.data.view())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array1;

    #[test]
    fn a_difference_norm_matches_the_stored_vector() {
        for n in [0usize, 1, 7, 8, 9, 64, 3000] {
            let x = Array1::from((0..n).map(|i| (i as f64 * 0.17).sin()).collect::<Vec<_>>());
            let y = Array1::from((0..n).map(|i| (i as f64 * 0.09).cos()).collect::<Vec<_>>());
            let stored = &x - &y;
            assert_eq!(
                nrm2_diff(x.view(), y.view()).to_bits(),
                nrm2(stored.view()).to_bits(),
                "n={n}"
            );
        }
        let x = Array1::from(vec![-0.0, 1.0, f64::MIN_POSITIVE]);
        let y = Array1::from(vec![0.0, -1.0, 0.0]);
        let stored = &x - &y;
        assert_eq!(
            nrm2_diff(x.view(), y.view()).to_bits(),
            nrm2(stored.view()).to_bits()
        );
    }

    #[test]
    fn the_seam_matches_ndarray_on_the_serial_path() {
        let x = Array1::from((0..1000).map(|i| (i as f64).sin()).collect::<Vec<_>>());
        let y = Array1::from((0..1000).map(|i| (i as f64).cos()).collect::<Vec<_>>());
        let d = dot(x.view(), y.view());
        let mut z = y.clone();
        axpy(0.5, x.view(), &mut z);
        let mut reference = y.clone();
        reference.scaled_add(0.5, &x);
        assert!((d - x.dot(&y)).abs() < 1e-12 * d.abs().max(1.0));
        assert_eq!(z, reference);
        assert!((nrm2(x.view()) - x.dot(&x).sqrt()).abs() < 1e-12);
        assert!((sum(x.view()) - x.sum()).abs() < 1e-12);
    }

    #[test]
    fn the_infinity_norm_never_calls_a_broken_vector_small() {
        let x = Array1::from(vec![0.0, f64::NAN, 1.0]);
        assert!(nrminf(x.view()).is_infinite());
    }

    #[test]
    fn the_cpu_vector_is_the_slice_path_verbatim() {
        let a = Array1::from((0..64).map(|i| (i as f64).sin()).collect::<Vec<_>>());
        let b = Array1::from((0..64).map(|i| (i as f64).cos()).collect::<Vec<_>>());
        let vx = Vector::from_host(a.clone());
        let mut vy = Vector::from_host(b.clone());
        assert_eq!(vdot(&vx, &vy), dot(a.view(), b.view()));
        assert_eq!(vnrm2(&vx), nrm2(a.view()));
        vaxpy(0.25, &vx, &mut vy);
        let mut reference = b.clone();
        axpy(0.25, a.view(), &mut reference);
        assert_eq!(vy.into_host(), reference);
    }

    #[test]
    fn a_device_without_a_backend_is_refused_not_staged() {
        let cuda = dlpk::sys::DLDevice {
            device_type: dlpk::sys::DLDeviceType::kDLCUDA,
            device_id: 0,
        };
        let err = Vector::try_on(cuda, Array1::zeros(4)).unwrap_err();
        assert!(matches!(
            err,
            crate::Error::UnsupportedDevice { device_type }
                if device_type == dlpk::sys::DLDeviceType::kDLCUDA as i32
        ));
    }
}

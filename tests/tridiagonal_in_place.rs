//! `tridiagonal_eig_in_place` allocates nothing, so a loop may solve one small
//! matrix per iteration in storage it keeps.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use rgmin::{TridiagVectors, tridiagonal_eig, tridiagonal_eig_in_place};

struct Counting;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.with(|n| n.set(n.get() + 1));
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        ALLOCATIONS.with(|n| n.set(n.get() + 1));
        unsafe { System.realloc(ptr, layout, size) }
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

/// Allocations of this thread while `work` runs, and its result.
fn counted<T>(work: impl FnOnce() -> T) -> (usize, T) {
    let before = ALLOCATIONS.with(Cell::get);
    let result = work();
    (ALLOCATIONS.with(Cell::get) - before, result)
}

#[test]
fn a_solve_in_borrowed_storage_allocates_nothing() {
    const N: usize = 24;
    let diag: [f64; N] = std::array::from_fn(|i| (i as f64).cos());
    let off: [f64; N] = std::array::from_fn(|i| 0.5 + 0.1 * (i as f64).sin());
    let (owned, eig) = counted(|| tridiagonal_eig(&diag, &off[..N - 1], TridiagVectors::All));
    assert!(owned > 0, "the counter sees the owned solve");

    let (mut values, mut couplings) = (diag, off);
    let mut vectors = [0.0; N * N];
    let (borrowed, solved) =
        counted(|| tridiagonal_eig_in_place(&mut values, &mut couplings, &mut vectors));
    assert_eq!(solved, Ok(()));
    assert_eq!(borrowed, 0);
    values.sort_by(f64::total_cmp);
    assert_eq!(values.to_vec(), eig.unwrap().values);
}

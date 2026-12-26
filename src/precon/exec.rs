//! The threads of a metric.
//!
//! [`Exec`] is the choice of the caller. [`Exec::run`] turns it into a
//! [`Crew`] for one product, one solve or one assembly, and the crew hands out
//! the pieces of its loops. A piece is large enough to be worth another thread,
//! however many of them wait for work. Every piece writes values of its own, so
//! no result depends on the number of threads.

#[cfg(feature = "par")]
use std::collections::BTreeMap;
#[cfg(feature = "par")]
use std::panic::{RefUnwindSafe, UnwindSafe};
#[cfg(feature = "par")]
use std::sync::{Arc, Mutex, PoisonError, Weak};

use crate::error::{Error, Result};

/// Multiply-adds of a product that are worth another thread, about 20 µs.
const PIECE_WORK: usize = 36_864;

/// Pieces of one loop that are worth a thread which starts for that loop
/// alone.
#[cfg(not(feature = "par"))]
const SPAWN: usize = 16;

/// Rows in one piece of a product. `work` is the number of multiply-adds in all
/// `rows`.
pub(super) fn rows_per_piece(rows: usize, work: usize) -> usize {
    (PIECE_WORK * rows / work.max(1)).max(1)
}

/// The threads that a metric may use.
#[derive(Clone, Debug, Default)]
pub(crate) enum Exec {
    /// The threads of the pool that the caller runs on. Outside of a pool the
    /// calling thread.
    #[default]
    Ambient,
    /// The calling thread.
    Serial,
    /// Threads of its own.
    #[cfg(feature = "par")]
    Pool(Pool),
    /// As many threads, started for each loop.
    #[cfg(not(feature = "par"))]
    Threads(usize),
}

/// A pool that every user of the same number of threads shares.
#[cfg(feature = "par")]
#[derive(Clone, Debug)]
pub(crate) struct Pool(Arc<rayon::ThreadPool>);

// Rayon passes a panic on to the caller and keeps the pool usable.
#[cfg(feature = "par")]
impl UnwindSafe for Pool {}
#[cfg(feature = "par")]
impl RefUnwindSafe for Pool {}

#[cfg(feature = "par")]
impl Pool {
    /// The pool of `threads` threads. They end with its last user. `None` when
    /// the system has no room for them.
    fn of(threads: usize) -> Option<Self> {
        static POOLS: Mutex<BTreeMap<usize, Weak<rayon::ThreadPool>>> = Mutex::new(BTreeMap::new());
        let mut pools = POOLS.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(pool) = pools.get(&threads).and_then(Weak::upgrade) {
            return Some(Self(pool));
        }
        let builder = rayon::ThreadPoolBuilder::new().num_threads(threads);
        let pool = Arc::new(builder.build().ok()?);
        pools.insert(threads, Arc::downgrade(&pool));
        Some(Self(pool))
    }
}

impl Exec {
    /// `threads` threads, or the pool of the caller for `None`.
    pub(crate) fn new(threads: Option<usize>) -> Result<Self> {
        match threads {
            None => Ok(Self::Ambient),
            Some(0) => Err(Error::Precon {
                what: "thread count is zero",
            }),
            Some(1) => Ok(Self::Serial),
            #[cfg(feature = "par")]
            Some(threads) => Ok(Pool::of(threads).map_or(Self::Serial, Self::Pool)),
            #[cfg(not(feature = "par"))]
            Some(threads) => Ok(Self::Threads(threads)),
        }
    }

    /// Calls `work` with the crew for it, which is the calling thread alone
    /// unless there is work for `many`.
    ///
    /// `work` runs on a thread of the pool, so its loops reach the other
    /// threads at once. From a thread outside of the pool every single loop
    /// would wait for a thread to wake up.
    pub(crate) fn run<R: Send>(&self, many: bool, work: impl FnOnce(Crew) -> R + Send) -> R {
        if !many {
            return work(Crew::ALONE);
        }
        match self {
            Self::Ambient => work(Crew::here()),
            Self::Serial => work(Crew::ALONE),
            #[cfg(feature = "par")]
            Self::Pool(Pool(pool)) => {
                let here = Crew::here();
                if here.hands == pool.current_num_threads() {
                    return work(here);
                }
                pool.install(|| work(Crew::here()))
            }
            #[cfg(not(feature = "par"))]
            Self::Threads(hands) => work(Crew { hands: *hands }),
        }
    }
}

/// The threads that share one piece of work.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Crew {
    hands: usize,
}

impl Crew {
    /// The calling thread.
    pub(super) const ALONE: Self = Self { hands: 1 };

    /// The pool that the calling thread belongs to.
    pub(super) fn here() -> Self {
        #[cfg(feature = "par")]
        if rayon::current_thread_index().is_some() {
            return Self {
                hands: rayon::current_num_threads(),
            };
        }
        Self::ALONE
    }

    /// The threads that each of `n` equal tasks has for its own loops. Tasks on
    /// a pool share all of its threads.
    pub(super) fn share(self, n: usize) -> Self {
        if cfg!(feature = "par") {
            return self;
        }
        Self {
            hands: (self.hands / n.max(1)).max(1),
        }
    }

    /// Calls `f` for every piece of `len` entries of `y`, with the number of
    /// its first entry. The last piece may be shorter.
    pub(super) fn pieces<T: Send>(
        self,
        y: &mut [T],
        len: usize,
        f: impl Fn(usize, &mut [T]) + Sync,
    ) {
        #[cfg(feature = "par")]
        let hands = self.hands;
        #[cfg(not(feature = "par"))]
        let hands = self.hands.min(y.len().div_ceil(len) / SPAWN);
        spread(hands, y, len, &f);
    }

    /// `f(0)` to `f(n - 1)`. Each of them is worth a thread.
    pub(super) fn map<T: Send>(self, n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
        let mut found: Vec<Option<T>> = std::iter::repeat_with(|| None).take(n).collect();
        let one = |k: usize, found: &mut [Option<T>]| found.fill_with(|| Some(f(k)));
        spread(self.hands, &mut found, 1, &one);
        found.into_iter().flatten().collect()
    }

    /// `(a(), b())`, on two threads when both are `worth` one.
    pub(super) fn join<A: Send, B: Send>(
        self,
        worth: bool,
        a: impl FnOnce() -> A + Send,
        b: impl FnOnce() -> B + Send,
    ) -> (A, B) {
        #[cfg(feature = "par")]
        if worth && self.hands > 1 {
            return rayon::join(a, b);
        }
        let _ = worth;
        (a(), b())
    }
}

/// Calls `f` for every piece of `len` entries of `y` on at most `hands` threads.
fn spread<T: Send>(hands: usize, y: &mut [T], len: usize, f: &(impl Fn(usize, &mut [T]) + Sync)) {
    if hands < 2 || y.len() <= len {
        for (piece, y) in y.chunks_mut(len).enumerate() {
            f(piece * len, y);
        }
        return;
    }
    #[cfg(feature = "par")]
    {
        use rayon::prelude::*;
        let pieces = y.par_chunks_mut(len).enumerate();
        pieces.for_each(|(piece, y)| f(piece * len, y));
    }
    #[cfg(not(feature = "par"))]
    {
        let share = y.len().div_ceil(len).div_ceil(hands) * len;
        let work = |(part, y): (usize, &mut [T])| {
            for (piece, y) in y.chunks_mut(len).enumerate() {
                f(part * share + piece * len, y);
            }
        };
        std::thread::scope(|scope| {
            let mut parts = y.chunks_mut(share).enumerate();
            let own = parts.next();
            for part in parts {
                scope.spawn(move || work(part));
            }
            if let Some(part) = own {
                work(part);
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_entry_belongs_to_one_piece() {
        for threads in [None, Some(1), Some(2), Some(5)] {
            let exec = Exec::new(threads).expect("threads");
            for (entries, len) in [(0, 3), (1, 3), (3, 3), (10, 3), (257, 4), (96, 1)] {
                let mut y = vec![0usize; entries];
                exec.run(true, |crew| {
                    crew.pieces(&mut y, len, |first, y| {
                        assert!(y.len() <= len && first % len == 0);
                        for (i, y) in (first..).zip(y) {
                            *y += i + 1;
                        }
                    });
                });
                assert!(y.iter().copied().eq(1..=entries), "{threads:?} {y:?}");
            }
        }
    }

    #[test]
    fn a_map_keeps_the_order() {
        let square = |k: usize| k * k;
        for threads in [1, 2, 7] {
            let exec = Exec::new(Some(threads)).expect("threads");
            for n in [0, 1, 2, 23] {
                let found = exec.run(true, |crew| crew.map(n, square));
                assert!(found.into_iter().eq((0..n).map(square)));
            }
        }
    }

    #[test]
    fn a_piece_has_at_least_one_row() {
        assert_eq!(rows_per_piece(0, 0), 1);
        assert_eq!(rows_per_piece(4, 1_000_000), 1);
        assert_eq!(rows_per_piece(PIECE_WORK, 3 * PIECE_WORK), PIECE_WORK / 3);
    }

    #[test]
    fn a_crew_of_no_threads_is_refused() {
        let refused = Exec::new(Some(0)).unwrap_err();
        assert!(refused.to_string().contains("thread count is zero"));
    }

    #[cfg(feature = "par")]
    #[test]
    fn users_of_the_same_count_share_one_pool() {
        let pool = |exec: &Exec| match exec {
            Exec::Pool(Pool(pool)) => Arc::clone(pool),
            other => panic!("no pool in {other:?}"),
        };
        // No other test asks for this number of threads.
        let one = Exec::new(Some(11)).expect("threads");
        let two = Exec::new(Some(11)).expect("threads");
        assert!(Arc::ptr_eq(&pool(&one), &pool(&two)));
        let ended = Arc::downgrade(&pool(&one));
        drop((one, two));
        assert!(ended.upgrade().is_none());
        // Work inside of a pool of the same size stays there.
        let outer = Exec::new(Some(3)).expect("threads");
        let inner = Exec::new(Some(3)).expect("threads");
        let (before, within) = outer.run(true, |_| {
            let before = rayon::current_thread_index();
            (before, inner.run(true, |_| rayon::current_thread_index()))
        });
        assert!(before.is_some() && before == within);
    }
}

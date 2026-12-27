//! The threads of a metric.
//!
//! [`Exec`] is the choice of the caller. [`Exec::run`] turns it into a [`Crew`]
//! for one solve or one assembly. The calling thread leads: it hands out one loop
//! after another and works on each of them. Its helpers stay awake between the
//! loops, because a loop of a solve is shorter than the time in which a sleeping
//! thread wakes up. No loop waits for a helper that has not come, so a crew also
//! works in a pool whose threads are busy elsewhere.
//!
//! A thread has the same share of a loop each time and finds its numbers in its
//! own cache. One that is done takes pieces from the shares of the others. Every
//! piece writes values of its own, so no result depends on the number of threads.

use std::any::Any;
#[cfg(feature = "par")]
use std::collections::BTreeMap;
use std::marker::PhantomData;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
#[cfg(feature = "par")]
use std::panic::{RefUnwindSafe, UnwindSafe};
use std::ptr;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release, SeqCst};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize};
#[cfg(feature = "par")]
use std::sync::{Arc, Weak};
use std::sync::{Mutex, MutexGuard, PoisonError};

use crate::error::{Error, Result};

/// Multiply-adds of a product that are worth another thread, 8 to 18 µs.
const PIECE_WORK: usize = 36_864;

/// Helpers that one thread of a team calls. The leader then pays for few of the
/// calls, however many helpers are to come.
const CALLS: usize = 2;

/// How often a waiting thread looks for work before it offers its processor to
/// others in between.
const PATIENCE: usize = 2_000;

/// [`Team::round`] after the last loop.
const OVER: usize = usize::MAX;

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
    /// The calling thread and the ones of a pool.
    #[cfg(feature = "par")]
    Pool(Pool),
    /// As many threads, the calling one included. The others start for each run.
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
    /// The pool of `helpers` threads. They end with its last user. `None` when
    /// the system has no room for them.
    fn of(helpers: usize) -> Option<Self> {
        static POOLS: Mutex<BTreeMap<usize, Weak<rayon::ThreadPool>>> = Mutex::new(BTreeMap::new());
        let mut pools = lock(&POOLS);
        if let Some(pool) = pools.get(&helpers).and_then(Weak::upgrade) {
            return Some(Self(pool));
        }
        let builder = rayon::ThreadPoolBuilder::new().num_threads(helpers);
        let pool = Arc::new(builder.build().ok()?);
        pools.insert(helpers, Arc::downgrade(&pool));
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
            Some(threads) => Ok(Pool::of(threads - 1).map_or(Self::Serial, Self::Pool)),
            #[cfg(not(feature = "par"))]
            Some(threads) => Ok(Self::Threads(threads)),
        }
    }

    /// The threads for each of `n` tasks that run side by side. Tasks on a pool
    /// share all of its threads.
    pub(super) fn share(&self, n: usize) -> Self {
        match self {
            #[cfg(not(feature = "par"))]
            Self::Threads(threads) => Self::Threads(threads / n.max(1)),
            _ => {
                let _ = n;
                self.clone()
            }
        }
    }

    /// Threads that a run on the calling thread can have, this one included.
    fn threads(&self) -> usize {
        match self {
            Self::Serial => 1,
            #[cfg(feature = "par")]
            Self::Ambient if rayon::current_thread_index().is_some() => {
                rayon::current_num_threads()
            }
            Self::Ambient => 1,
            #[cfg(feature = "par")]
            Self::Pool(Pool(pool)) => {
                pool.current_num_threads() + usize::from(pool.current_thread_index().is_none())
            }
            #[cfg(not(feature = "par"))]
            Self::Threads(threads) => *threads,
        }
    }

    /// Calls `work` on this thread with a crew of at most `hands` threads, as
    /// many as its loops can keep busy.
    pub(crate) fn run<R>(&self, hands: usize, work: impl FnOnce(Crew) -> R) -> R {
        let hands = hands.min(self.threads());
        if hands < 2 {
            return work(Crew::ALONE);
        }
        let team = Team::new(hands);
        #[cfg(feature = "par")]
        {
            let team = Arc::new(team);
            let _over = Over(&team);
            match self {
                Self::Pool(Pool(pool)) => call(&team, |helper| pool.spawn(helper)),
                _ => call(&team, rayon::spawn),
            }
            work(Crew::of(&team))
        }
        #[cfg(not(feature = "par"))]
        std::thread::scope(|scope| {
            let _over = Over(&team);
            call(&team, scope);
            work(Crew::of(&team))
        })
    }
}

/// Calls helpers with `spawn`. Each of them calls the next ones from its pool.
#[cfg(feature = "par")]
fn call(team: &Arc<Team>, spawn: impl Fn(Box<dyn FnOnce() + Send>)) {
    for _ in 0..CALLS {
        if team.wants_another() {
            let team = Arc::clone(team);
            spawn(Box::new(move || {
                call(&team, rayon::spawn);
                team.help();
            }));
        }
    }
}

/// Starts helpers, each of which starts the next ones. A crew does without a
/// thread that the system refuses.
#[cfg(not(feature = "par"))]
fn call<'scope>(team: &'scope Team, scope: &'scope std::thread::Scope<'scope, '_>) {
    for _ in 0..CALLS {
        if team.wants_another() {
            let _ = std::thread::Builder::new().spawn_scoped(scope, move || {
                call(team, scope);
                team.help();
            });
        }
    }
}

/// The calling thread and the helpers of one [`Exec::run`]. Only the thread that
/// leads them hands out loops, so a crew does not leave its thread.
#[derive(Clone, Copy)]
pub(crate) struct Crew<'t> {
    team: Option<&'t Team>,
    stays: PhantomData<*const ()>,
}

impl<'t> Crew<'t> {
    /// The calling thread.
    pub(super) const ALONE: Self = Self {
        team: None,
        stays: PhantomData,
    };

    fn of(team: &'t Team) -> Self {
        Self {
            team: Some(team),
            ..Self::ALONE
        }
    }

    /// Calls `f` with every one of `parts` and its number.
    pub(super) fn each<P: Send>(self, parts: impl Iterator<Item = P>, f: impl Fn(usize, P) + Sync) {
        let Some(team) = self.team else {
            for (k, part) in parts.enumerate() {
                f(k, part);
            }
            return;
        };
        let parts: Vec<Mutex<Option<P>>> = parts.map(|part| Mutex::new(Some(part))).collect();
        team.lead(parts.len(), &|k| {
            let part = lock(&parts[k]).take();
            if let Some(part) = part {
                f(k, part);
            }
        });
    }

    /// `f(0)` to `f(n - 1)`.
    pub(super) fn map<T: Send>(self, n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
        let mut found: Vec<Option<T>> = std::iter::repeat_with(|| None).take(n).collect();
        self.each(found.iter_mut(), |k, found| *found = Some(f(k)));
        found.into_iter().flatten().collect()
    }
}

/// A loop: what to do with the piece of a number.
type Body<'a> = &'a (dyn Fn(usize) + Sync);

/// The threads of one [`Exec::run`] and the loop they work on.
///
/// The leader lends its loop through `open`. A helper marks its seat before it
/// looks at `open`, and the leader empties `open` before it looks at the seats.
/// These four accesses have one order for all threads. So either the helper finds
/// no loop, or the leader finds the mark and waits until it is gone.
struct Team {
    /// The open loop. Null between two loops.
    open: AtomicPtr<Body<'static>>,
    /// Number of the last loop, or [`OVER`].
    round: AtomicUsize,
    /// Threads that were called, the leader included.
    called: AtomicUsize,
    /// Threads that have come, the leader included. They sit in this order.
    present: AtomicUsize,
    /// One for the leader, which is the first, and one for each helper.
    seats: Vec<Seat>,
    /// What a helper panicked with.
    panicked: Mutex<Option<Box<dyn Any + Send>>>,
}

/// The place of one thread, on cache lines of its own.
#[derive(Default)]
#[repr(align(128))]
struct Seat {
    /// First piece of the share of this thread that nobody has taken.
    next: AtomicUsize,
    /// End of that share.
    end: AtomicUsize,
    /// Whether the thread may hold the open loop.
    inside: AtomicBool,
}

impl Seat {
    /// The next piece of the share.
    fn take(&self) -> Option<usize> {
        let end = self.end.load(Relaxed);
        if self.next.load(Relaxed) >= end {
            return None;
        }
        let piece = self.next.fetch_add(1, Relaxed);
        (piece < end).then_some(piece)
    }
}

impl Team {
    fn new(hands: usize) -> Self {
        Self {
            open: AtomicPtr::new(ptr::null_mut()),
            round: AtomicUsize::new(0),
            called: AtomicUsize::new(1),
            present: AtomicUsize::new(1),
            seats: std::iter::repeat_with(Seat::default).take(hands).collect(),
            panicked: Mutex::new(None),
        }
    }

    /// Whether one more helper has a seat. The thread that asks then calls it.
    fn wants_another(&self) -> bool {
        self.round.load(Relaxed) != OVER && self.called.fetch_add(1, Relaxed) < self.seats.len()
    }

    /// Calls `body` with every number below `pieces`. Only the leader does so,
    /// for one loop at a time, because a [`Crew`] stays on its thread and no loop
    /// can hold one.
    fn lead(&self, pieces: usize, body: Body) {
        if pieces < 2 {
            return (0..pieces).for_each(body);
        }
        // The first share is never empty.
        let present = self.present.load(Relaxed);
        let share = |hand: usize| (pieces * hand).div_ceil(present);
        for (hand, seat) in self.seats[..present].iter().enumerate() {
            seat.next.store(share(hand), Relaxed);
            seat.end.store(share(hand + 1), Relaxed);
        }
        let lent = Lent(self);
        let open = ptr::from_ref(&body).cast::<Body<'static>>();
        self.open.store(open.cast_mut(), SeqCst);
        self.round.store(self.round.load(Relaxed) + 1, Release);
        self.work(0, body);
        drop(lent);
        let panicked = lock(&self.panicked).take();
        if let Some(panic) = panicked {
            resume_unwind(panic);
        }
    }

    /// Works on the loops of the leader until it has no more.
    fn help(&self) {
        let hand = self.present.fetch_add(1, Relaxed);
        let seat = &self.seats[hand];
        let (mut seen, mut idle) = (0, Idle::default());
        loop {
            let round = self.round.load(Acquire);
            if round == OVER {
                return;
            }
            if round == seen {
                idle.wait();
                continue;
            }
            (seen, idle) = (round, Idle::default());
            seat.inside.store(true, SeqCst);
            let open = self.open.load(SeqCst);
            // SAFETY: `open` is null or points to the loop of a leader in
            // `lead`. This seat was marked before, so the leader stays there
            // until the mark is gone, and the loop lives as long.
            if let Some(&body) = unsafe { open.as_ref() } {
                let worked = catch_unwind(AssertUnwindSafe(|| self.work(hand, body)));
                if let Err(panic) = worked {
                    lock(&self.panicked).get_or_insert(panic);
                }
            }
            seat.inside.store(false, Release);
        }
    }

    /// Takes the pieces of the own share, then those that the others have left.
    fn work(&self, hand: usize, body: Body) {
        let present = self.present.load(Relaxed);
        let (before, from) = self.seats[..present].split_at(hand);
        for seat in from.iter().chain(before) {
            while let Some(piece) = seat.take() {
                body(piece);
            }
        }
    }
}

/// The loop that a leader has lent. It comes back on every way out of
/// [`Team::lead`].
struct Lent<'t>(&'t Team);

impl Drop for Lent<'_> {
    fn drop(&mut self) {
        self.0.open.store(ptr::null_mut(), SeqCst);
        for seat in &self.0.seats[1..] {
            let mut idle = Idle::default();
            while seat.inside.load(SeqCst) {
                idle.wait();
            }
        }
    }
}

/// Sends the helpers away at the end of a run.
struct Over<'t>(&'t Team);

impl Drop for Over<'_> {
    fn drop(&mut self) {
        self.0.round.store(OVER, Release);
    }
}

/// How often a thread has looked for work in vain.
#[derive(Default)]
struct Idle(usize);

impl Idle {
    fn wait(&mut self) {
        if self.0 < PATIENCE {
            self.0 += 1;
            std::hint::spin_loop();
        } else {
            std::thread::yield_now();
        }
    }
}

/// What `mutex` holds, also after a panic of another holder.
fn lock<T: ?Sized>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn every_entry_belongs_to_one_piece() {
        for threads in [None, Some(1), Some(2), Some(5)] {
            let exec = Exec::new(threads).expect("threads");
            for (entries, len) in [(0, 3), (1, 3), (3, 3), (10, 3), (257, 4), (96, 1)] {
                let mut y = vec![0usize; entries];
                exec.run(8, |crew| {
                    // The helpers come in at some of the loops.
                    for _ in 0..100 {
                        crew.each(y.chunks_mut(len), |k, y| {
                            for (i, y) in (k * len..).zip(y) {
                                *y += i;
                            }
                        });
                    }
                });
                assert!(y.into_iter().eq((0..entries).map(|i| 100 * i)));
            }
        }
    }

    #[test]
    fn a_map_keeps_the_order() {
        let square = |k: usize| k * k;
        for threads in [1, 2, 7] {
            let exec = Exec::new(Some(threads)).expect("threads");
            for n in [0, 1, 2, 23] {
                let found = exec.run(n, |crew| crew.map(n, square));
                assert!(found.into_iter().eq((0..n).map(square)));
            }
        }
    }

    /// Waits until both flags are up, for at most ten seconds.
    fn meet(flags: &[AtomicBool; 2], own: usize) -> bool {
        flags[own].store(true, SeqCst);
        let start = Instant::now();
        while !flags[1 - own].load(SeqCst) {
            if start.elapsed() > Duration::from_secs(10) {
                return false;
            }
            std::thread::yield_now();
        }
        true
    }

    #[test]
    fn a_helper_takes_a_piece() {
        let exec = Exec::new(Some(2)).expect("threads");
        for _ in 0..3 {
            let flags = Default::default();
            let met = exec.run(2, |crew| crew.map(2, |own| meet(&flags, own)));
            assert_eq!(met, [true, true]);
        }
    }

    #[test]
    fn a_task_of_a_loop_has_a_crew_of_its_own() {
        let exec = Exec::new(Some(4)).expect("threads");
        let sums = exec.run(5, |crew| {
            let own = exec.share(5);
            crew.map(5, |k| {
                let parts = own.run(3, |crew| crew.map(100, |i| i * k));
                parts.into_iter().sum::<usize>()
            })
        });
        assert_eq!(sums, [0, 4950, 9900, 14850, 19800]);
    }

    #[test]
    fn a_panic_reaches_the_caller() {
        let exec = Exec::new(Some(2)).expect("threads");
        for bad in 0..2 {
            // One of the two pieces belongs to the helper.
            let flags = Default::default();
            let caught = catch_unwind(AssertUnwindSafe(|| {
                exec.run(2, |crew| {
                    crew.map(2, |own| {
                        meet(&flags, own);
                        assert!(own != bad, "piece {own}");
                    })
                })
            }));
            let panic = caught.expect_err("a panic");
            let text = panic.downcast_ref::<String>().expect("a message");
            assert!(text.contains(&format!("piece {bad}")), "{text}");
            assert_eq!(exec.run(2, |crew| crew.map(3, |k| k)), [0, 1, 2]);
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
        assert_eq!(one.threads(), 11);
        assert_eq!(pool(&one).install(|| two.threads()), 10);
        let ended = Arc::downgrade(&pool(&one));
        drop((one, two));
        assert!(ended.upgrade().is_none());
    }

    #[cfg(feature = "par")]
    #[test]
    fn the_pool_of_the_caller_helps() {
        let exec = Exec::Ambient;
        assert_eq!(exec.threads(), 1);
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2);
        let met = pool.build().expect("pool").install(|| {
            assert_eq!(exec.threads(), 2);
            let flags = Default::default();
            exec.run(2, |crew| crew.map(2, |own| meet(&flags, own)))
        });
        assert_eq!(met, [true, true]);
    }
}

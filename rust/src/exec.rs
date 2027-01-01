//! Ordered, deterministic execution of independent tasks.

use crate::error::{Result, invalid};
use rayon::prelude::*;
use std::sync::Arc;

/// Runs tasks serially or on a pool. Results keep the task order and
/// task sizes never depend on the worker count, so neither do results.
#[derive(Clone, Default)]
pub struct Exec {
    pool: Option<Arc<rayon::ThreadPool>>,
}

impl Exec {
    pub fn new(workers: usize) -> Result<Self> {
        if !(1..=64).contains(&workers) {
            return invalid("Workers must be an integer from 1 to 64");
        }
        let build = || rayon::ThreadPoolBuilder::new().num_threads(workers).build();
        let pool = match workers {
            1 => None,
            _ => Some(Arc::new(build().map_err(|e| crate::Error::Io(e.to_string()))?)),
        };
        Ok(Self { pool })
    }

    pub fn workers(&self) -> usize {
        self.pool.as_ref().map_or(1, |p| p.current_num_threads())
    }

    /// Evaluate `count` tasks; `init` makes scratch storage that a worker
    /// reuses between its tasks.
    pub fn tasks<S, T: Send>(
        &self,
        count: usize,
        init: impl Fn() -> S + Sync + Send,
        task: impl Fn(&mut S, usize) -> T + Sync + Send,
    ) -> Vec<T> {
        match &self.pool {
            Some(pool) if count > 1 => {
                pool.install(|| (0..count).into_par_iter().map_init(&init, &task).collect())
            }
            _ => {
                let mut scratch = init();
                (0..count).map(|k| task(&mut scratch, k)).collect()
            }
        }
    }

    /// One value per index, for cheap functions of a cell or face.
    pub fn collect<T: Send>(&self, count: usize, f: impl Fn(usize) -> T + Sync + Send) -> Vec<T> {
        match &self.pool {
            Some(pool) => pool.install(|| (0..count).into_par_iter().with_min_len(1024).map(&f).collect()),
            None => (0..count).map(f).collect(),
        }
    }
}

/// Component arrays that tasks write at disjoint cells.
pub struct Shared<'a> {
    data: Vec<(*mut f64, usize)>,
    _borrow: std::marker::PhantomData<&'a mut f64>,
}

// SAFETY: access goes through `slice`, whose callers keep tasks disjoint.
unsafe impl Sync for Shared<'_> {}
unsafe impl Send for Shared<'_> {}

impl<'a> Shared<'a> {
    pub fn new(arrays: &'a mut [Vec<f64>]) -> Self {
        let data = arrays.iter_mut().map(|a| (a.as_mut_ptr(), a.len())).collect();
        Self { data, _borrow: std::marker::PhantomData }
    }

    /// Cells `start..start + len` of one component.
    ///
    /// # Safety
    /// No other live slice may overlap this range of the component.
    #[allow(clippy::mut_from_ref)]
    #[inline(always)]
    pub unsafe fn slice(&self, component: usize, start: usize, len: usize) -> &mut [f64] {
        let (pointer, size) = self.data[component];
        assert!(start + len <= size);
        // SAFETY: in bounds by the assertion, disjoint by contract.
        unsafe { std::slice::from_raw_parts_mut(pointer.add(start), len) }
    }
}

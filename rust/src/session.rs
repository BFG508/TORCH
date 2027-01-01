//! Resumable simulations on uniform grids or adaptive leaf meshes.

use crate::adaptive::{self, Remeshed};
use crate::checkpoint;
use crate::config::{Amr, Config};
use crate::error::{Error, Result, invalid};
use crate::exec::Exec;
use crate::geometry::{Corner, Metrics};
use crate::mesh::LeafMesh;
use crate::output::SeriesWriter;
use crate::transport::{State, ssprk2};
use crate::uniform;
use std::path::{Path, PathBuf};

/// Adaptive mesh with its counters.
#[derive(Clone)]
pub struct Tree {
    pub mesh: LeafMesh,
    pub regrids: u64,
    pub revision: u64,
    /// The last regrid deferred refinements to respect `max_cells`.
    pub budget_limited: bool,
}

#[derive(Clone)]
pub enum Grid {
    Uniform(Metrics),
    Adaptive(Tree),
}

/// A session holds the current conservative state and its integrated
/// balances, and advances one complete step at a time.
#[derive(Clone)]
pub struct Simulation {
    pub config: Config,
    pub grid: Grid,
    pub state: State,
    pub time: f64,
    pub steps: u64,
    pub run_id: String,
    pub initial_integral: Vec<f64>,
    pub boundary_integral: Vec<f64>,
    pub source_integral: Vec<f64>,
    pub exec: Exec,
}

fn add(total: &mut [f64], change: &[f64]) {
    total.iter_mut().zip(change).for_each(|(t, c)| *t += c);
}

impl Simulation {
    /// Start from primitive fields `[rho, u_1 .. u_d, p]` and the
    /// fractions `lambda` and `beta` that the chemistry transports, all
    /// flat with x fastest.
    pub fn new(mut config: Config, primitive: &[Vec<f64>], fractions: Vec<Vec<f64>>) -> Result<Self> {
        config.validate()?;
        if config.amr.is_some() {
            return invalid("Create a uniform session and convert it with to_adaptive");
        }
        let n = config.cells();
        if primitive.len() != config.dimension + 2 || primitive.iter().any(|p| p.len() != n) {
            return invalid("Primitives need dimension + 2 fields with one value per cell");
        }
        let positive = |p: &Vec<f64>| p.iter().all(|&v| v > 0.0);
        if primitive.iter().flatten().any(|v| !v.is_finite())
            || !positive(&primitive[0])
            || !positive(primitive.last().unwrap())
        {
            return invalid("Initial density and pressure must be positive and finite");
        }
        check_fractions(&config, &fractions, n)?;
        let u = uniform::conservative_state(&config, primitive, &fractions);
        let state = State { u, q: fractions };
        if !state.physical() {
            return invalid("Nonphysical initial conservative state");
        }
        let components = config.dimension + 2;
        let mut session = Self {
            grid: Grid::Uniform(Metrics::new(&config)),
            config,
            state,
            time: 0.0,
            steps: 0,
            run_id: uuid::Uuid::new_v4().to_string(),
            initial_integral: vec![],
            boundary_integral: vec![0.0; components],
            source_integral: vec![0.0; components],
            exec: Exec::default(),
        };
        session.initial_integral = session.integral();
        Ok(session)
    }

    /// Fully burnable fractions for the configured chemistry.
    pub fn unit_fractions(config: &Config) -> Vec<Vec<f64>> {
        vec![vec![1.0; config.cells()]; config.fractions()]
    }

    /// Use `workers` (1-64) CPU threads; results do not change.
    pub fn set_workers(&mut self, workers: usize) -> Result<()> {
        self.exec = Exec::new(workers)?;
        Ok(())
    }

    /// Continue on an adaptive mesh whose root cells are this grid.
    pub fn to_adaptive(mut self, amr: Amr) -> Result<Self> {
        if self.tree().is_some() {
            return invalid("Session is already adaptive");
        }
        let levels = amr.max_level;
        self.config.amr = Some(amr);
        self.config.validate()?;
        let mesh = LeafMesh::root(&self.config)?;
        self.grid = Grid::Adaptive(Tree { mesh, regrids: 0, revision: 0, budget_limited: false });
        for _ in 0..levels {
            self.regrid(None, true)?;
        }
        Ok(self)
    }

    pub fn tree(&self) -> Option<&Tree> {
        match &self.grid {
            Grid::Uniform(_) => None,
            Grid::Adaptive(tree) => Some(tree),
        }
    }

    pub fn cells(&self) -> usize {
        self.state.cells()
    }

    pub fn volume(&self, cell: usize) -> f64 {
        match &self.grid {
            Grid::Uniform(metrics) => metrics.volumes.get(cell),
            Grid::Adaptive(tree) => tree.mesh.volumes[cell],
        }
    }

    /// Low and high logical corners of a cell.
    pub fn cell_box(&self, cell: usize) -> (Corner, Corner) {
        match &self.grid {
            Grid::Adaptive(t) => (t.mesh.low[cell], t.mesh.high[cell]),
            Grid::Uniform(m) => {
                let (mut low, mut high, mut rest) = ([0.0; 3], [0.0; 3], cell);
                for (k, n) in self.config.counts_xyz.iter().enumerate() {
                    (low[k], high[k]) = (m.edges[k][rest % n], m.edges[k][rest % n + 1]);
                    rest /= n;
                }
                (low, high)
            }
        }
    }

    /// Logical boxes of all cells in storage order.
    pub fn boxes(&self) -> Vec<(Corner, Corner)> {
        (0..self.cells()).map(|i| self.cell_box(i)).collect()
    }

    /// Primitive fields `[rho, u_1 .. u_d, p]`.
    pub fn primitive(&self) -> Vec<Vec<f64>> {
        uniform::primitive_fields(&self.config, &self.state)
    }

    /// Volume integral of every conservative component.
    pub fn integral(&self) -> Vec<f64> {
        let sum = |u: &Vec<f64>| u.iter().enumerate().map(|(i, v)| v * self.volume(i)).sum();
        self.state.u.iter().map(sum).collect()
    }

    /// Integral change plus outward flux minus sources; zero up to
    /// roundoff.
    pub fn balance_residual(&self) -> Vec<f64> {
        let now = self.integral();
        (0..now.len())
            .map(|v| now[v] - self.initial_integral[v] + self.boundary_integral[v] - self.source_integral[v])
            .collect()
    }

    pub fn completed(&self) -> bool {
        self.time == self.config.t_end
    }

    /// Move the end time of a loaded run.
    pub fn extend(&mut self, t_end: f64) -> Result<()> {
        if !t_end.is_finite() || t_end < self.time {
            return invalid("New end time must be finite and not precede checkpoint");
        }
        self.config.t_end = t_end;
        Ok(())
    }

    /// Adapt the mesh now, by indicator or an explicit leaf mask.
    pub fn regrid(&mut self, refine: Option<&[bool]>, coarsen: bool) -> Result<()> {
        let Grid::Adaptive(tree) = &mut self.grid else {
            return invalid("Only adaptive sessions regrid");
        };
        let Remeshed { changed, budget_limited } =
            adaptive::remesh(&tree.mesh, &self.state, &self.config, refine, coarsen, &self.exec)?;
        tree.budget_limited = budget_limited;
        tree.regrids += 1;
        if let Some((mesh, state)) = changed {
            tree.mesh = mesh;
            tree.revision += 1;
            self.state = state;
        }
        Ok(())
    }

    fn stable_step(&self, state: &State) -> Result<f64> {
        match &self.grid {
            Grid::Uniform(metrics) => uniform::stable_step(state, &self.config, metrics, &self.exec),
            Grid::Adaptive(tree) => adaptive::stable_step(&tree.mesh, state, &self.config, &self.exec),
        }
    }

    fn advance(&self, state: &State, dt: f64) -> Result<(State, Vec<f64>, Vec<f64>)> {
        let (c, exec) = (&self.config, &self.exec);
        match &self.grid {
            Grid::Uniform(metrics) => {
                ssprk2(|s, first| uniform::rates(s, c, metrics, first, exec), state, dt)
            }
            Grid::Adaptive(tree) => {
                ssprk2(|s, first| adaptive::rates(&tree.mesh, s, c, first, exec), state, dt)
            }
        }
    }

    /// Advance one Strang-split step. A failed step leaves the session
    /// unchanged.
    pub fn step(&mut self) -> Result<()> {
        if self.completed() {
            return Ok(());
        }
        let (t_end, reactive) = (self.config.t_end, self.config.reactive);
        if self.steps >= self.config.max_steps {
            return invalid("Maximum steps reached before requested final time");
        }
        let limit = self.state.reaction_step(&self.config, &self.exec);
        let mut dt = self.stable_step(&self.state)?.min(t_end - self.time).min(limit);
        for _ in 0..60 {
            if !dt.is_finite() || dt <= 0.0 || self.time + dt == self.time {
                return invalid("Integration stalled before requested final time");
            }
            let mut reacted = None;
            if reactive {
                let mut state = self.state.clone();
                let released = state.react(&self.config, dt / 2.0, &self.exec);
                let allowed = self.stable_step(&state)?;
                if dt > allowed * (1.0 + 1e-12) {
                    dt = (dt / 2.0).min(allowed);
                    continue;
                }
                reacted = Some((state, released));
            }
            let start = reacted.as_ref().map_or(&self.state, |r| &r.0);
            let (mut state, boundary, mut source) = match self.advance(start, dt) {
                Err(Error::Positivity) => {
                    dt /= 2.0;
                    continue;
                }
                result => result?,
            };
            if let Some((_, first)) = reacted {
                let second = state.react(&self.config, dt / 2.0, &self.exec);
                let energy = first.iter().zip(second).enumerate().map(|(i, (a, b))| (a + b) * self.volume(i));
                *source.last_mut().unwrap() += energy.sum::<f64>();
                if !state.physical() {
                    return invalid("Reaction produced a nonphysical state");
                }
            }
            let previous = std::mem::replace(&mut self.state, state);
            if self.config.amr.as_ref().is_some_and(|amr| (self.steps + 1).is_multiple_of(amr.regrid_every))
                && let Err(error) = self.regrid(None, true)
            {
                self.state = previous;
                return Err(error);
            }
            add(&mut self.boundary_integral, &boundary);
            add(&mut self.source_integral, &source);
            self.time = (self.time + dt).min(t_end);
            self.steps += 1;
            return Ok(());
        }
        invalid("Could not find a positive, stable step")
    }
}

/// Periodic files and the pause of [`Simulation::run`].
#[derive(Debug, Clone, Default)]
pub struct RunOptions {
    /// Pause after this many additional steps.
    pub step_limit: Option<u64>,
    /// Written at the end and every `checkpoint_every` steps, if not 0.
    pub checkpoint: Option<PathBuf>,
    pub checkpoint_every: u64,
    /// Prefix, formats (`vtk`, `xdmf`) and step interval of a series.
    pub series: Option<(PathBuf, Vec<String>, u64)>,
}

impl Simulation {
    /// Run to the end time or the step limit. Files never shorten a step,
    /// so a restart repeats the uninterrupted run. `callback` runs after
    /// every step.
    pub fn run(&mut self, options: &RunOptions, mut callback: impl FnMut(&Self)) -> Result<()> {
        let every = options.checkpoint_every;
        if every > 0 && options.checkpoint.is_none() {
            return invalid("checkpoint_every requires a checkpoint destination");
        }
        let mut series = None;
        if let Some((prefix, formats, interval)) = &options.series {
            if *interval < 1 {
                return invalid("output_every must be positive");
            }
            let mut writer = SeriesWriter::new(prefix, self, formats)?;
            writer.append(self)?;
            series = Some((writer, *interval));
        }
        let mut count = 0;
        while !self.completed() && options.step_limit.is_none_or(|limit| count < limit) {
            self.step()?;
            count += 1;
            if let Some(path) = &options.checkpoint
                && every > 0
                && self.steps.is_multiple_of(every)
            {
                self.save(path)?;
            }
            if let Some((writer, interval)) = &mut series
                && self.steps.is_multiple_of(*interval)
            {
                writer.append(self)?;
            }
            callback(self);
        }
        if let Some(path) = &options.checkpoint {
            self.save(path)?;
        }
        if let Some((writer, _)) = &mut series {
            writer.append(self)?;
        }
        Ok(())
    }

    /// Write a restart checkpoint.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        checkpoint::write(path.as_ref(), self, false)
    }

    /// Read a checkpoint of any implementation or readable version.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        checkpoint::read(path.as_ref())
    }
}

/// Fractions must match the chemistry, the cells and `[0, 1]`.
pub fn check_fractions(c: &Config, q: &[Vec<f64>], cells: usize) -> Result<()> {
    if q.len() != c.fractions() {
        return invalid("Fractions do not match the chemistry");
    }
    if q.iter().any(|q| q.len() != cells || q.iter().any(|v| !(0.0..=1.0).contains(v))) {
        return invalid("Fractions need one value in [0,1] per cell");
    }
    Ok(())
}

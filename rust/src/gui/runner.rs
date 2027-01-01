//! One worker thread that owns the session while it runs.

use crate::error::{Error, Result, invalid};
use crate::output::{MANIFEST, Series, SeriesWriter};
use crate::session::Simulation;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

/// Latest state of a run. The worker leaves a new frame only after the
/// window has taken the previous one.
#[derive(Default)]
pub struct Progress {
    pub time: f64,
    pub steps: u64,
    pub frame: Option<Simulation>,
}

#[derive(Default)]
struct Shared {
    pause: AtomicBool,
    progress: Mutex<Progress>,
}

/// A session that returned from its thread, and why it stopped early.
pub struct Finished {
    pub session: Option<Simulation>,
    pub error: Option<Error>,
}

pub struct Runner {
    shared: Arc<Shared>,
    thread: JoinHandle<(Simulation, Result<()>)>,
}

fn work(
    session: &mut Simulation,
    prefix: &Path,
    interval: u64,
    shared: &Shared,
    notify: &dyn Fn(),
) -> Result<()> {
    let mut manifest = prefix.as_os_str().to_owned();
    manifest.push(MANIFEST);
    let formats =
        if PathBuf::from(manifest).exists() { Series::read(prefix)?.formats } else { vec!["xdmf".into()] };
    let mut series = SeriesWriter::new(prefix, session, &formats)?;
    series.append(session)?;
    while !session.completed() && !shared.pause.load(Relaxed) {
        session.step()?;
        let record = session.steps.is_multiple_of(interval);
        if record {
            series.append(session)?;
        }
        let mut progress = shared.progress.lock().unwrap();
        (progress.time, progress.steps) = (session.time, session.steps);
        if record && progress.frame.is_none() {
            progress.frame = Some(session.clone());
        }
        drop(progress);
        notify();
    }
    series.append(session)
}

impl Runner {
    /// Run until the end time or a pause, recording every `interval`
    /// steps. `notify` is called after each step and at the end.
    pub fn start(
        mut session: Simulation,
        prefix: PathBuf,
        interval: u64,
        notify: impl Fn() + Send + 'static,
    ) -> Result<Self> {
        if interval < 1 {
            return invalid("Record every N steps must be positive");
        }
        let shared = Arc::new(Shared::default());
        let other = shared.clone();
        let thread = std::thread::spawn(move || {
            let result = work(&mut session, &prefix, interval, &other, &notify);
            notify();
            (session, result)
        });
        Ok(Self { shared, thread })
    }

    /// Stop after the current step.
    pub fn pause(&self) {
        self.shared.pause.store(true, Relaxed);
    }

    pub fn pausing(&self) -> bool {
        self.shared.pause.load(Relaxed)
    }

    /// Time and step, with a frame if a new one was recorded.
    pub fn progress(&self) -> Progress {
        let mut progress = self.shared.progress.lock().unwrap();
        Progress { time: progress.time, steps: progress.steps, frame: progress.frame.take() }
    }

    pub fn is_finished(&self) -> bool {
        self.thread.is_finished()
    }

    /// Wait for the thread and take the session back.
    pub fn join(self) -> Finished {
        match self.thread.join() {
            Ok((session, result)) => Finished { session: Some(session), error: result.err() },
            Err(_) => {
                Finished { session: None, error: Some(Error::Invalid("The simulation thread failed".into())) }
            }
        }
    }
}

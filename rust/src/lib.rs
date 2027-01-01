//! TORCH: Transient Omni-dimensional Reactive Computational Hydrodynamics.
//!
//! Conservative finite volumes for the compressible Euler equations with
//! reduced H2/O2 chemistry in 1D, 2D and 3D. [`Simulation`] is the entry
//! point; [`case`] runs the portable case files.

pub mod adaptive;
pub mod analysis;
pub mod benchmark;
pub mod boundary;
pub mod case;
pub mod checkpoint;
pub mod config;
pub mod error;
pub mod exec;
pub mod figure;
pub mod flux;
pub mod geometry;
#[cfg(feature = "gui")]
pub mod gui;
pub mod mesh;
pub mod output;
pub mod physics;
pub mod presets;
pub mod session;
pub mod transport;
pub mod uniform;
pub mod verify;
pub mod view;

pub use config::{Boundary, Config, Face, Geometry};
pub use error::{Error, Result};
pub use session::Simulation;

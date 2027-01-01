//! TORCH: Transient Omni-dimensional Reactive Computational Hydrodynamics.
//!
//! Conservative finite volumes for the compressible Euler equations with
//! reduced chemistry of any premixed gas in 1D, 2D and 3D. Start with
//! [`Simulation`], or with [`case`] for portable case files.

pub mod adaptive;
pub mod analysis;
pub mod benchmark;
pub mod boundary;
pub mod case;
pub mod checkpoint;
pub mod chemistry;
pub mod config;
pub mod detonation;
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

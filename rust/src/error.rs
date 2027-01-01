//! The error type of the crate.

use std::fmt;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// Invalid input, or a state the physical model cannot continue.
    Invalid(String),
    /// A transport step lost positive density, pressure or bounded
    /// fractions. The session retries it with a shorter step.
    Positivity,
    /// A file could not be read or written.
    Io(String),
}

/// Shorthand for `Err(Error::Invalid(..))`.
pub fn invalid<T>(message: impl Into<String>) -> Result<T> {
    Err(Error::Invalid(message.into()))
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Error::Invalid(text) | Error::Io(text) => f.write_str(text),
            Error::Positivity => f.write_str("Finite-volume update lost positivity; reduce CFL"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e.to_string())
    }
}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Error::Invalid(format!("Invalid JSON: {e}"))
    }
}

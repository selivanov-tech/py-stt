//! Re-exports the tinyasr crate so its `extern "C"` functions (feature
//! `c-api`, declared in the crate's include/tinyasr.h) end up in this cdylib.
pub use tinyasr;

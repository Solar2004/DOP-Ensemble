//! DOP-Ensemble: Divergent–Originality–Precision Ensemble Framework
//!
//! A mathematical-algorithmic system for enhancing creativity and precision
//! in generative language models through multi-candidate generation,
//! scoring, and selection.
//!
//! # Core Concept
//!
//! The framework implements a composite creativity score:
//!
//! ```text
//! S = α·D + β·O + γ·P
//! ```
//!
//! Where:
//! - **D** = Diversity (inter-response dissimilarity)
//! - **O** = Originality (distance from generic patterns)
//! - **P** = Precision (factual accuracy + relevance)
//!
//! # Architecture
//!
//! ```text
//! Input → Divergent Generator → Metric Computation → Selector → Output
//!                                    ↑
//!                    D, O, P scores (via various analyzers)
//! ```
//!
//! # Example
//!
//! ```rust
//! use dop_ensemble::{DOPEngine, Config};
//!
//! let config = Config::default();
//! let engine = DOPEngine::new(config);
//! // Use the engine to generate creative outputs
//! ```
//!
//! # Papers Referenced
//!
//! - "A Mathematical Model to Enhance Creativity in Generative AI Systems"
//! - "Harnessing Multiple Large Language Models: A Survey on LLM Ensemble"
//! - "Ensembling Language Models with Sequential Monte Carlo"
//! - "Creativity in LLM-based Multi-Agent Systems: A Survey"

pub mod config;
pub mod engine;
pub mod generator;
pub mod scoring;
pub mod types;

pub use config::{Config, ScoreWeights};
pub use engine::DOPEngine;
pub use generator::{ApiType, LLMBackend};
pub use scoring::{DiversityAnalyzer, OriginalityScorer, PrecisionEngine, Scorer};
pub use types::{Candidate, DOPResponse, Schema};

/// Current version of the DOP-Ensemble crate
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_version() {
        assert!(!VERSION.is_empty());
    }

    #[test]
    fn test_default_config() {
        let config = Config::default();
        assert_eq!(config.n_candidates, 5);
        assert!((config.weights.alpha - 0.33).abs() < 0.01);
    }
}

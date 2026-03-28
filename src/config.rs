//! Configuration types for DOP-Ensemble
//!
//! Defines all configurable parameters for the ensemble framework,
//! including weights for the creativity score and generation parameters.

use serde::{Deserialize, Serialize};
use crate::generator::ApiType;

/// Weights for the composite creativity score: S = α·D + β·O + γ·P
///
/// # Example
///
/// ```rust
/// use dop_ensemble::ScoreWeights;
///
/// let weights = ScoreWeights {
///     alpha: 0.4,  // Diversity weight
///     beta: 0.3,   // Originality weight
///     gamma: 0.3, // Precision weight
/// };
/// ```
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ScoreWeights {
    /// Weight for Diversity score (D)
    /// Higher values prioritize diverse responses
    pub alpha: f32,
    
    /// Weight for Originality score (O)
    /// Higher values prioritize unique responses
    pub beta: f32,
    
    /// Weight for Precision score (P)
    /// Higher values prioritize accurate responses
    pub gamma: f32,
}

impl Default for ScoreWeights {
    fn default() -> Self {
        Self {
            alpha: 0.33,
            beta: 0.33,
            gamma: 0.34,
        }
    }
}

impl ScoreWeights {
    /// Create new weights with validation
    pub fn new(alpha: f32, beta: f32, gamma: f32) -> Self {
        Self { alpha, beta, gamma }
    }
    
    /// Validate that weights sum to approximately 1.0
    pub fn validate(&self) -> bool {
        let sum = self.alpha + self.beta + self.gamma;
        (sum - 1.0).abs() < 0.01
    }
    
    /// Normalize weights to sum to 1.0
    pub fn normalize(&self) -> Self {
        let sum = self.alpha + self.beta + self.gamma;
        if sum == 0.0 {
            return Self::default();
        }
        Self {
            alpha: self.alpha / sum,
            beta: self.beta / sum,
            gamma: self.gamma / sum,
        }
    }
}

/// Configuration for the DOP-Ensemble engine
///
/// # Example
///
/// ```rust
/// use dop_ensemble::Config;
///
/// let config = Config {
///     alpha: 0.4,
///     beta: 0.3,
///     gamma: 0.3,
///     n_candidates: 10,
///     temperature: 0.8,
///     top_p: 0.9,
///     threshold: 0.5,
///     max_tokens: 2048,
/// };
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    /// Diversity weight (α)
    pub alpha: f32,
    
    /// Originality weight (β)
    pub beta: f32,
    
    /// Precision weight (γ)
    pub gamma: f32,
    
    /// Number of candidate responses to generate
    #[serde(default = "default_n_candidates")]
    pub n_candidates: usize,
    
    /// Temperature for sampling (higher = more creative)
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    
    /// Nucleus sampling parameter (0.0-1.0)
    #[serde(default = "default_top_p")]
    pub top_p: f32,
    
    /// Minimum score threshold for selection
    #[serde(default = "default_threshold")]
    pub threshold: f32,
    
    /// Maximum tokens to generate
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
    
    /// Model to use for generation
    #[serde(default = "default_model")]
    pub model: String,
    
    /// API endpoint for LLM
    #[serde(default = "default_api_endpoint")]
    pub api_endpoint: String,
    
    /// API key for authentication
    #[serde(default)]
    pub api_key: Option<String>,
    
    /// Enable RAG (Retrieval-Augmented Generation)
    #[serde(default)]
    pub enable_rag: bool,
    
    /// Enable fact-checking
    #[serde(default)]
    pub enable_fact_check: bool,
    
    /// Enable structure enforcement
    #[serde(default)]
    pub enable_structure: bool,
    
    /// API type to use (Lunaris or OpenAI compatible)
    #[serde(default = "default_api_type")]
    pub api_type: ApiType,
}

fn default_n_candidates() -> usize { 5 }
fn default_temperature() -> f32 { 0.7 }
fn default_top_p() -> f32 { 0.9 }
fn default_threshold() -> f32 { 0.5 }
fn default_max_tokens() -> usize { 2048 }
fn default_model() -> String { "gpt-4".to_string() }
fn default_api_endpoint() -> String { "https://api.openai.com/v1/chat/completions".to_string() }
fn default_api_type() -> ApiType { ApiType::Lunaris }

impl Default for Config {
    fn default() -> Self {
        Self {
            alpha: 0.33,
            beta: 0.33,
            gamma: 0.34,
            n_candidates: 5,
            temperature: 0.7,
            top_p: 0.9,
            threshold: 0.5,
            max_tokens: 2048,
            model: "gpt-4".to_string(),
            api_endpoint: "https://api.openai.com/v1/chat/completions".to_string(),
            api_key: None,
            enable_rag: false,
            enable_fact_check: false,
            enable_structure: false,
            api_type: ApiType::Lunaris,
        }
    }
}

impl Config {
    /// Create a new config with custom weights
    pub fn with_weights(alpha: f32, beta: f32, gamma: f32) -> Self {
        Self {
            alpha,
            beta,
            gamma,
            ..Default::default()
        }
    }
    
    /// Get the weights as a ScoreWeights struct
    pub fn weights(&self) -> ScoreWeights {
        ScoreWeights {
            alpha: self.alpha,
            beta: self.beta,
            gamma: self.gamma,
        }
    }
    
    /// Validate the configuration
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.n_candidates == 0 {
            return Err(ConfigError::InvalidNCandidates);
        }
        if !(0.0..=2.0).contains(&self.temperature) {
            return Err(ConfigError::InvalidTemperature);
        }
        if !(0.0..=1.0).contains(&self.top_p) {
            return Err(ConfigError::InvalidTopP);
        }
        if !(0.0..=1.0).contains(&self.threshold) {
            return Err(ConfigError::InvalidThreshold);
        }
        if !(0.0..=1.0).contains(&self.alpha) 
            || !(0.0..=1.0).contains(&self.beta) 
            || !(0.0..=1.0).contains(&self.gamma) {
            return Err(ConfigError::InvalidWeights);
        }
        
        let weights = self.weights();
        if !weights.validate() {
            return Err(ConfigError::WeightsNotNormalized);
        }
        
        Ok(())
    }
}

/// Configuration errors
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("Number of candidates must be > 0")]
    InvalidNCandidates,
    
    #[error("Temperature must be between 0.0 and 2.0")]
    InvalidTemperature,
    
    #[error("top_p must be between 0.0 and 1.0")]
    InvalidTopP,
    
    #[error("Threshold must be between 0.0 and 1.0")]
    InvalidThreshold,
    
    #[error("Weights must be between 0.0 and 1.0")]
    InvalidWeights,
    
    #[error("Weights must sum to approximately 1.0")]
    WeightsNotNormalized,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_config() {
        let config = Config::default();
        assert_eq!(config.n_candidates, 5);
        assert_eq!(config.temperature, 0.7);
    }
    
    #[test]
    fn test_weights_normalize() {
        let weights = ScoreWeights { alpha: 0.4, beta: 0.3, gamma: 0.3 };
        assert!((weights.alpha + weights.beta + weights.gamma - 1.0).abs() < 0.01);
    }
    
    #[test]
    fn test_config_validation() {
        let mut config = Config::default();
        assert!(config.validate().is_ok());
        
        config.n_candidates = 0;
        assert!(config.validate().is_err());
    }
}

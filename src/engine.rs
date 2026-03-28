//! Core DOP-Ensemble Engine
//!
//! The main orchestration module that combines:
//! - Divergent Generator
//! - Scoring Components (Diversity, Originality, Precision)
//! - Selection Strategy
//!
//! # Architecture
//!
//! ```text
//! Request → Generate N candidates → Score all → Select best → Response
//!                                      ↑
//!                    D, O, P scores via analyzers
//! ```

use crate::config::{Config, ScoreWeights};
use crate::generator::ai_client::AiClient;
use crate::generator::{DivergentGenerator, FactChecker, JimmyBackend, StructureEnforcer};
use crate::scoring::{DiversityAnalyzer, OriginalityScorer, PrecisionEngine};
use crate::types::{Candidate, CandidateMetadata, DOPResponse, GenerateRequest, Schema, SelectionStrategy};

/// The main DOP-Ensemble engine
///
/// # Example
///
/// ```rust
/// use dop_ensemble::{DOPEngine, Config};
///
/// #[tokio::main]
/// async fn main() {
///     let config = Config::default();
///     let engine = DOPEngine::new(config);
///
///     let result = engine.generate("Create a marketing team", None, None).await;
///     println!("{:?}", result);
/// }
/// ```
pub struct DOPEngine {
    /// Configuration
    config: Config,
    /// Divergent generator for creating multiple candidates
    generator: DivergentGenerator,
    /// AI Client for calling Jimmy (used by generator if no backend set)
    ai_client: AiClient,
    /// Diversity analyzer
    diversity_analyzer: DiversityAnalyzer,
    /// Originality scorer
    originality_scorer: OriginalityScorer,
    /// Precision engine
    precision_engine: PrecisionEngine,
    /// Fact checker
    fact_checker: FactChecker,
    /// Structure enforcer
    structure_enforcer: StructureEnforcer,
    /// Selection strategy
    selection_strategy: SelectionStrategy,
}

impl DOPEngine {
    /// Create a new DOP-Engine with configuration
    pub fn new(config: Config) -> Self {
        let api_type = config.api_type;
        Self {
            config: config.clone(),
            generator: DivergentGenerator::with_api_type(config.clone(), api_type)
                .with_backend(Box::new(JimmyBackend::with_api_type(api_type))),
            ai_client: AiClient::with_api_type(api_type),
            diversity_analyzer: DiversityAnalyzer::default(),
            originality_scorer: OriginalityScorer::default(),
            precision_engine: PrecisionEngine::new(),
            fact_checker: FactChecker::new(),
            structure_enforcer: StructureEnforcer::new(),
            selection_strategy: SelectionStrategy::default(),
        }
    }
    
    /// Generate with custom weights
    pub fn with_weights(mut self, weights: ScoreWeights) -> Self {
        self.config.alpha = weights.alpha;
        self.config.beta = weights.beta;
        self.config.gamma = weights.gamma;
        self
    }
    
    /// Enable RAG context
    pub fn with_rag_context(mut self, context: impl Into<String>) -> Self {
        self.config.enable_rag = true;
        self.precision_engine = self.precision_engine.with_context(context);
        self
    }
    
    /// Enable fact checking
    pub fn with_fact_checking(mut self) -> Self {
        self.config.enable_fact_check = true;
        self
    }
    
    /// Enable structure enforcement
    pub fn with_schema(mut self, schema: Schema) -> Self {
        self.config.enable_structure = true;
        self.structure_enforcer = self.structure_enforcer.with_schema(schema);
        self
    }
    
    /// Set selection strategy
    pub fn with_selection_strategy(mut self, strategy: SelectionStrategy) -> Self {
        self.selection_strategy = strategy;
        self
    }
    
    /// Generate a response using the DOP-Ensemble pipeline
    ///
    /// This is the main entry point for the engine.
    ///
    /// Pipeline (matching diagram and papers):
    /// 1. Generate N candidates via DivergentGenerator
    /// 2. Apply fact-checking (if enabled)
    /// 3. Apply structure enforcement (if enabled)
    /// 4. Calculate D, O, P scores on corrected candidates
    /// 5. Select best candidate
    /// 6. Build response
    pub async fn generate(
        &self,
        prompt: impl Into<String>,
        context: Option<impl Into<String>>,
        schema: Option<Schema>,
    ) -> Result<DOPResponse, EngineError> {
        let prompt = prompt.into();
        let context_str = context.map(|c| c.into());
        
        // Step 1: Generate N candidate responses using DivergentGenerator
        let mut candidates = self.generator
            .generate_candidates(
                &prompt,
                context_str.as_deref(),
                schema.as_ref(),
            )
            .await?;
        
        // Step 2: Apply fact checking to each candidate (before scoring)
        if self.config.enable_fact_check {
            for candidate in &mut candidates {
                // Check facts and potentially modify content
                let checked = self.fact_checker.check(&candidate.content).await;
                // In production: adjust precision score based on fact-check results
                // For now, log the results
                if !checked.is_empty() {
                    candidate.metadata.custom.insert(
                        "fact_check".to_string(),
                        format!("{} claims verified", checked.len())
                    );
                }
            }
        }
        
        // Step 3: Apply structure enforcement to each candidate (before scoring)
        if self.config.enable_structure {
            for candidate in &mut candidates {
                if let Ok(enforced) = self.structure_enforcer.enforce(&candidate.content) {
                    candidate.content = enforced;
                }
            }
        }
        
        // Step 4: Calculate scores for each candidate (AFTER corrections)
        let weights = self.config.weights();
        
        // Get individual scores
        let diversity_scores = self.diversity_analyzer.calculate(&candidates);
        let originality_scores = self.originality_scorer.calculate(&candidates);
        let precision_scores = self.precision_engine.calculate(&candidates);
        
        // Assign scores to candidates
        for (i, candidate) in candidates.iter_mut().enumerate() {
            let d = diversity_scores.get(i).copied().unwrap_or(0.5);
            let o = originality_scores.get(i).copied().unwrap_or(0.5);
            let p = precision_scores.get(i).copied().unwrap_or(0.5);
            
            *candidate = candidate.clone().with_scores(
                d, 
                o, 
                p, 
                weights.alpha, 
                weights.beta, 
                weights.gamma
            );
        }
        
        // Step 5: Select the best candidate (or merge via LLM)
        let selected = match self.selection_strategy {
            SelectionStrategy::LlmMerge { k: _ } => {
                self.select_best_with_merge(&candidates, &prompt, context_str.as_deref()).await?
            }
            _ => {
                self.select_best(&candidates)?.clone()
            }
        };
        
        // Step 6: Build response with detailed scoring info
        let response = DOPResponse {
            output: selected.content.clone(),
            selected_candidate_id: selected.id.clone(),
            score: selected.score.unwrap_or(0.0),
            diversity: selected.diversity_score.unwrap_or(0.0),
            originality: selected.originality_score.unwrap_or(0.0),
            precision: selected.precision_score.unwrap_or(0.0),
            all_candidates: candidates.to_vec(),
        };
        
        // Log details about winner
        tracing::info!(
            "Selected candidate: {} with score S={:.3} (D={:.3}, O={:.3}, P={:.3})",
            selected.id,
            selected.score.unwrap_or(0.0),
            selected.diversity_score.unwrap_or(0.0),
            selected.originality_score.unwrap_or(0.0),
            selected.precision_score.unwrap_or(0.0)
        );
        
        Ok(response)
    }
    
    /// Generate from a request object
    pub async fn generate_from_request(&self, request: GenerateRequest) -> Result<DOPResponse, EngineError> {
        self.generate(
            request.prompt,
            request.context,
            request.schema,
        ).await
    }
    
    /// Select best candidate with optional LLM merge (async)
    async fn select_best_with_merge(
        &self,
        candidates: &[Candidate],
        prompt: &str,
        context: Option<&str>,
    ) -> Result<Candidate, EngineError> {
        match self.selection_strategy {
            SelectionStrategy::LlmMerge { k } => {
                // 1. Sort candidates by score descending
                let mut sorted = candidates.to_vec();
                sorted.sort_by(|a, b| {
                    let score_a = a.score.unwrap_or(0.0);
                    let score_b = b.score.unwrap_or(0.0);
                    score_b.partial_cmp(&score_a).unwrap_or(std::cmp::Ordering::Equal)
                });
                
                // 2. Take top-K candidates
                let top_k: Vec<_> = sorted.into_iter().take(k).collect();
                
                if top_k.is_empty() {
                    return Err(EngineError::NoCandidates);
                }
                
                // 3. Build the merger prompt
                let merger_prompt = Self::build_merger_prompt_static(prompt, context, &top_k);
                
                // 4. Call the LLM to merge
                let system_prompt = "You are an expert at combining multiple high-quality responses into a single, coherent answer.";
                
                let merged_output = self.ai_client
                    .ask(system_prompt, &merger_prompt)
                    .await
                    .map_err(|e| EngineError::Generation(crate::generator::GeneratorError::Failed(e.to_string())))?;
                
                // 5. Create a candidate from the merged output
                // Calculate average score of top-K for the merged candidate
                let avg_score: f32 = top_k.iter().filter_map(|c| c.score).sum::<f32>() / top_k.len() as f32;
                let avg_diversity: f32 = top_k.iter().filter_map(|c| c.diversity_score).sum::<f32>() / top_k.len() as f32;
                let avg_originality: f32 = top_k.iter().filter_map(|c| c.originality_score).sum::<f32>() / top_k.len() as f32;
                let avg_precision: f32 = top_k.iter().filter_map(|c| c.precision_score).sum::<f32>() / top_k.len() as f32;
                
                Ok(Candidate {
                    id: "merged_topk".to_string(),
                    content: merged_output,
                    score: Some(avg_score),
                    diversity_score: Some(avg_diversity),
                    originality_score: Some(avg_originality),
                    precision_score: Some(avg_precision),
                    metadata: CandidateMetadata::default(),
                })
            }
            
            // For other strategies, use the synchronous version
            _ => self.select_best(candidates).map(|c| c.clone())
        }
    }
    
    /// Build the prompt for LLM-based merger (static helper)
    fn build_merger_prompt_static(
        prompt: &str,
        context: Option<&str>,
        candidates: &[Candidate],
    ) -> String {
        let mut merger_prompt = String::new();
        
        // Add context if available
        if let Some(ctx) = context {
            merger_prompt.push_str("Context: ");
            merger_prompt.push_str(ctx);
            merger_prompt.push_str("\n\n");
        }
        
        // Add original prompt
        merger_prompt.push_str("Original prompt: ");
        merger_prompt.push_str(prompt);
        merger_prompt.push_str("\n\n");
        
        // Add candidates
        merger_prompt.push_str("Here are several candidate responses, each with an identifier:\n\n");
        
        for (i, candidate) in candidates.iter().enumerate() {
            merger_prompt.push_str(&format!("[candidate_{}]:\n", i));
            merger_prompt.push_str(&candidate.content);
            
            // Include scores if available
            if let (Some(d), Some(o), Some(p)) = (
                candidate.diversity_score,
                candidate.originality_score,
                candidate.precision_score
            ) {
                merger_prompt.push_str(&format!("\n(Scores: D={:.2}, O={:.2}, P={:.2})", d, o, p));
            }
            
            merger_prompt.push_str("\n\n");
        }
        
        // Add merge instructions
        merger_prompt.push_str(r#"Task:
Analyze the central ideas of each response.
Extract the most creative, specific, and factually sound parts.
Draft a single final response that:
- combines the best from all candidates,
- removes redundancies,
- corrects any inconsistencies,
- maintains a coherent and professional tone.

Do NOT mention that you are merging responses; provide only the final answer."#);
        
        merger_prompt
    }
    
    /// Select the best candidate based on strategy
    fn select_best(&self, candidates: &[Candidate]) -> Result<Candidate, EngineError> {
        match self.selection_strategy {
            SelectionStrategy::Greedy => {
                candidates
                    .iter()
                    .max_by(|a, b| {
                        let score_a = a.score.unwrap_or(0.0);
                        let score_b = b.score.unwrap_or(0.0);
                        score_a.partial_cmp(&score_b).unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .cloned()
                    .ok_or(EngineError::NoCandidates)
            }
            
            SelectionStrategy::Threshold => {
                let threshold = self.config.threshold;
                candidates
                    .iter()
                    .filter(|c| c.score.unwrap_or(0.0) >= threshold)
                    .max_by(|a, b| {
                        let score_a = a.score.unwrap_or(0.0);
                        let score_b = b.score.unwrap_or(0.0);
                        score_a.partial_cmp(&score_b).unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .cloned()
                    .ok_or(EngineError::NoCandidatesAboveThreshold)
            }
            
            SelectionStrategy::TopK { k, merge: _ } => {
                // Get top K candidates
                let mut sorted = candidates.to_vec();
                sorted.sort_by(|a, b| {
                    let score_a = a.score.unwrap_or(0.0);
                    let score_b = b.score.unwrap_or(0.0);
                    score_b.partial_cmp(&score_a).unwrap_or(std::cmp::Ordering::Equal)
                });
                
                sorted.into_iter().take(k).next()
                    .ok_or(EngineError::NoCandidates)
            }
            
            SelectionStrategy::LlmMerge { k: _ } => {
                // For now, fallback to Greedy behavior
                // Full LLM merge requires async call, handled separately
                candidates
                    .iter()
                    .max_by(|a, b| {
                        let score_a = a.score.unwrap_or(0.0);
                        let score_b = b.score.unwrap_or(0.0);
                        score_a.partial_cmp(&score_b).unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .cloned()
                    .ok_or(EngineError::NoCandidates)
            }
        }
    }
    
    /// Get configuration
    pub fn config(&self) -> &Config {
        &self.config
    }
    
    /// Update weights at runtime
    pub fn update_weights(&mut self, weights: ScoreWeights) {
        self.config.alpha = weights.alpha;
        self.config.beta = weights.beta;
        self.config.gamma = weights.gamma;
    }
    
    /// Perturb prompt for diversity across candidates
    #[allow(dead_code)]
    fn perturb_prompt(
        &self,
        base_prompt: &str,
        context: Option<&str>,
        schema: Option<&Schema>,
        index: usize,
        _total: usize,
    ) -> String {
        // Different framing strategies based on candidate index
        let framing = match index % 6 {
            0 => "",
            1 => "Be very specific and detailed. ",
            2 => "Focus on practical implementation. ",
            3 => "Consider edge cases and alternatives. ",
            4 => "Think step by step. ",
            5 => "Provide concrete examples. ",
            _ => "",
        };
        
        // Build the perturbed prompt
        let mut prompt = String::new();
        
        // Add context if available
        if let Some(ctx) = context {
            prompt.push_str("Context: ");
            prompt.push_str(ctx);
            prompt.push_str("\n\n");
        }
        
        // Add main prompt with framing
        prompt.push_str(framing);
        prompt.push_str(base_prompt);
        
        // Add schema constraint if available
        if let Some(s) = schema {
            prompt.push_str("\n\n");
            prompt.push_str(&s.to_prompt_string());
        }
        
        // Add diversity instruction
        if index > 0 {
            prompt.push_str("\n\nProvide a different approach from previous responses.");
        }
        
        prompt
    }
}

/// Engine errors
#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error("No candidates generated")]
    NoCandidates,
    
    #[error("No candidates above threshold")]
    NoCandidatesAboveThreshold,
    
    #[error("Generation error: {0}")]
    Generation(#[from] crate::generator::GeneratorError),
    
    #[error("Invalid configuration: {0}")]
    Config(String),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_engine_creation() {
        let config = Config::default();
        let engine = DOPEngine::new(config);
        assert_eq!(engine.config().n_candidates, 5);
    }
    
    #[tokio::test]
    async fn test_engine_with_custom_weights() {
        let config = Config::default();
        let engine = DOPEngine::new(config)
            .with_weights(ScoreWeights::new(0.5, 0.3, 0.2));
        
        assert_eq!(engine.config().alpha, 0.5);
        assert_eq!(engine.config().beta, 0.3);
        assert_eq!(engine.config().gamma, 0.2);
    }
    
    #[tokio::test]
    async fn test_generation_simulated() {
        let config = Config::default();
        let engine = DOPEngine::new(config);
        
        let result = engine.generate("Test prompt", None::<&str>, None).await;
        assert!(result.is_ok());
        
        let response = result.unwrap();
        assert!(!response.output.is_empty());
        assert!(response.score > 0.0);
    }
}

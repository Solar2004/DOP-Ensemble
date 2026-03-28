//! Scoring components for DOP-Ensemble
//!
//! Implements the three core scoring components:
//! - Diversity: measures inter-response dissimilarity
//! - Originality: measures distance from generic patterns
//! - Precision: measures factual accuracy and relevance

use crate::types::Candidate;
use std::collections::HashSet;

/// Trait for scoring components
pub trait Scorer {
    /// Calculate score for a set of candidates
    fn score(&self, candidates: &[Candidate]) -> Vec<f32>;
    
    /// Get the score type name
    fn name(&self) -> &str;
}

/// Diversity Analyzer
///
/// Measures how different candidate responses are from each other.
/// 
/// Mathematical formulation:
/// ```text
/// D = (1 / N²) Σᵢ Σⱼ dist(embedding(rᵢ), embedding(rⱼ))
/// ```
///
/// Higher diversity = more different responses = more exploration of idea space
pub struct DiversityAnalyzer {
    /// Distance metric to use
    metric: DistanceMetric,
}

#[derive(Debug, Clone, Copy)]
pub enum DistanceMetric {
    /// Cosine distance (1 - cosine_similarity)
    Cosine,
    /// Euclidean distance (normalized)
    Euclidean,
    /// Levenshtein distance (normalized by length)
    EditDistance,
}

impl Default for DiversityAnalyzer {
    fn default() -> Self {
        Self::new(DistanceMetric::Cosine)
    }
}

impl DiversityAnalyzer {
    pub fn new(metric: DistanceMetric) -> Self {
        Self { metric }
    }
    
    /// Calculate diversity score for candidates
    ///
    /// Returns a score for each candidate representing its contribution to diversity
    pub fn calculate(&self, candidates: &[Candidate]) -> Vec<f32> {
        if candidates.is_empty() {
            return vec![];
        }
        
        if candidates.len() == 1 {
            return vec![1.0]; // Single candidate is maximally diverse by default
        }
        
        // Calculate pairwise distances
        let n = candidates.len();
        let mut total_distance = 0.0;
        let mut candidate_distances: Vec<f32> = vec![0.0; n];
        
        for i in 0..n {
            for j in (i + 1)..n {
                let dist = self.distance(&candidates[i].content, &candidates[j].content);
                total_distance += dist;
                candidate_distances[i] += dist;
                candidate_distances[j] += dist;
            }
        }
        
        // Average distance normalized
        let max_pairs = (n * (n - 1)) as f32 / 2.0;
        let _avg_distance = total_distance / max_pairs;
        
        // Return normalized scores (each candidate's contribution)
        if total_distance > 0.0 {
            candidate_distances.iter().map(|d| d / total_distance).collect()
        } else {
            vec![1.0 / n as f32; n]
        }
    }
    
    fn distance(&self, a: &str, b: &str) -> f32 {
        match self.metric {
            DistanceMetric::Cosine => self.cosine_distance(a, b),
            DistanceMetric::Euclidean => self.euclidean_distance(a, b),
            DistanceMetric::EditDistance => self.edit_distance(a, b),
        }
    }
    
    /// Simplified cosine-like distance using character n-grams
    fn cosine_distance(&self, a: &str, b: &str) -> f32 {
        let vec_a = self.to_ngram_vector(a);
        let vec_b = self.to_ngram_vector(b);
        
        // Calculate dot product
        let dot: f32 = vec_a.iter()
            .zip(vec_b.iter())
            .map(|(x, y)| x * y)
            .sum();
        
        // Calculate magnitudes
        let mag_a = (vec_a.iter().map(|x| x * x).sum::<f32>()).sqrt();
        let mag_b = (vec_b.iter().map(|x| x * x).sum::<f32>()).sqrt();
        
        if mag_a == 0.0 || mag_b == 0.0 {
            return 1.0;
        }
        
        // Cosine similarity = dot / (mag_a * mag_b)
        // Distance = 1 - similarity
        1.0 - (dot / (mag_a * mag_b)).clamp(0.0, 1.0)
    }
    
    /// Simplified Euclidean distance using n-gram vectors
    fn euclidean_distance(&self, a: &str, b: &str) -> f32 {
        let vec_a = self.to_ngram_vector(a);
        let vec_b = self.to_ngram_vector(b);
        
        let diff: f32 = vec_a.iter()
            .zip(vec_b.iter())
            .map(|(x, y)| (x - y).powi(2))
            .sum();
        
        diff.sqrt().clamp(0.0, 1.0)
    }
    
    /// Normalized edit distance
    fn edit_distance(&self, a: &str, b: &str) -> f32 {
        let len_a = a.len();
        let len_b = b.len();
        
        if len_a == 0 {
            return if len_b == 0 { 0.0 } else { 1.0 };
        }
        if len_b == 0 {
            return 1.0;
        }
        
        // Simple Levenshtein distance
        let mut prev = (0..=len_b).map(|i| i as f32).collect::<Vec<_>>();
        let mut curr = vec![0.0; len_b + 1];
        
        for i in 1..=len_a {
            curr[0] = i as f32;
            for j in 1..=len_b {
                let cost = if a.chars().nth(i - 1) == b.chars().nth(j - 1) { 0.0 } else { 1.0 };
                curr[j] = (prev[j] + 1.0)
                    .min(curr[j - 1] + 1.0)
                    .min(prev[j - 1] + cost);
            }
            std::mem::swap(&mut prev, &mut curr);
        }
        
        let dist = prev[len_b];
        (dist / (len_a.max(len_b)) as f32).clamp(0.0, 1.0)
    }
    
    /// Convert text to n-gram vector for similarity calculation
    fn to_ngram_vector(&self, text: &str) -> Vec<f32> {
        let n = 3; // Trigrams
        let mut ngrams: std::collections::HashMap<String, f32> = std::collections::HashMap::new();
        
        let chars: Vec<char> = text.to_lowercase().chars().collect();
        for i in 0..chars.len().saturating_sub(n - 1) {
            let ngram: String = chars[i..i + n].iter().collect();
            *ngrams.entry(ngram).or_insert(0.0) += 1.0;
        }
        
        // Normalize by text length
        let total = ngrams.values().sum::<f32>().max(1.0);
        ngrams.values().map(|v| v / total).collect()
    }
}

impl Scorer for DiversityAnalyzer {
    fn score(&self, candidates: &[Candidate]) -> Vec<f32> {
        self.calculate(candidates)
    }
    
    fn name(&self) -> &str {
        "Diversity"
    }
}

/// Originality Scorer
///
/// Measures how different responses are from "generic" patterns.
/// 
/// O = 1 - similarity(candidate, generic_patterns)
pub struct OriginalityScorer {
    /// Baseline generic patterns to compare against
    generic_patterns: Vec<String>,
    /// Similarity threshold
    threshold: f32,
}

impl Default for OriginalityScorer {
    fn default() -> Self {
        Self {
            generic_patterns: vec![
                "help you with your tasks".to_string(),
                "I can assist you with".to_string(),
                "as an AI language model".to_string(),
                "here's a general overview".to_string(),
            ],
            threshold: 0.8,
        }
    }
}

impl OriginalityScorer {
    pub fn new(generic_patterns: Vec<String>) -> Self {
        Self {
            generic_patterns,
            threshold: 0.8,
        }
    }
    
    pub fn with_threshold(mut self, threshold: f32) -> Self {
        self.threshold = threshold;
        self
    }
    
    /// Calculate originality scores for candidates
    pub fn calculate(&self, candidates: &[Candidate]) -> Vec<f32> {
        candidates
            .iter()
            .map(|c| self.calculate_one(&c.content))
            .collect()
    }
    
    fn calculate_one(&self, content: &str) -> f32 {
        let content_lower = content.to_lowercase();
        
        // Check similarity to each generic pattern
        let max_similarity = self.generic_patterns
            .iter()
            .map(|pattern| self.similarity(&content_lower, &pattern.to_lowercase()))
            .fold(0.0, f32::max);
        
        // Originality = 1 - max_similarity
        // Penalize content that's too similar to generic patterns
        (1.0 - max_similarity).clamp(0.0, 1.0)
    }
    
    /// Simple word overlap similarity
    fn similarity(&self, a: &str, b: &str) -> f32 {
        let words_a: HashSet<&str> = a.split_whitespace().collect();
        let words_b: HashSet<&str> = b.split_whitespace().collect();
        
        if words_a.is_empty() || words_b.is_empty() {
            return 0.0;
        }
        
        let intersection = words_a.intersection(&words_b).count();
        let union = words_a.union(&words_b).count();
        
        intersection as f32 / union as f32
    }
}

impl Scorer for OriginalityScorer {
    fn score(&self, candidates: &[Candidate]) -> Vec<f32> {
        self.calculate(candidates)
    }
    
    fn name(&self) -> &str {
        "Originality"
    }
}

/// Precision Engine
///
/// Measures factual accuracy, relevance, and coherence.
/// 
/// P = w₁·accuracy + w₂·relevance + w₃·coherence
pub struct PrecisionEngine {
    /// Weight for factual accuracy
    accuracy_weight: f32,
    /// Weight for relevance
    relevance_weight: f32,
    /// Weight for coherence
    coherence_weight: f32,
    /// RAG context (optional)
    context: Option<String>,
}

impl Default for PrecisionEngine {
    fn default() -> Self {
        Self {
            accuracy_weight: 0.4,
            relevance_weight: 0.3,
            coherence_weight: 0.3,
            context: None,
        }
    }
}

impl PrecisionEngine {
    pub fn new() -> Self {
        Self::default()
    }
    
    pub fn with_context(mut self, context: impl Into<String>) -> Self {
        self.context = Some(context.into());
        self
    }
    
    pub fn with_weights(
        mut self, 
        accuracy: f32, 
        relevance: f32, 
        coherence: f32,
    ) -> Self {
        self.accuracy_weight = accuracy;
        self.relevance_weight = relevance;
        self.coherence_weight = coherence;
        self
    }
    
    /// Calculate precision scores for candidates
    pub fn calculate(&self, candidates: &[Candidate]) -> Vec<f32> {
        candidates
            .iter()
            .map(|c| self.calculate_one(&c.content))
            .collect()
    }
    
    fn calculate_one(&self, content: &str) -> f32 {
        let accuracy = self.measure_accuracy(content);
        let relevance = self.measure_relevance(content);
        let coherence = self.measure_coherence(content);
        
        self.accuracy_weight * accuracy 
            + self.relevance_weight * relevance 
            + self.coherence_weight * coherence
    }
    
    /// Measure factual accuracy (placeholder - in production would use fact-checking)
    fn measure_accuracy(&self, _content: &str) -> f32 {
        // In a real implementation, this would:
        // 1. Extract claims from the content
        // 2. Verify against knowledge base
        // 3. Return accuracy score
        0.8 // Placeholder
    }
    
    /// Measure relevance to context (using RAG if available)
    fn measure_relevance(&self, content: &str) -> f32 {
        if let Some(ref ctx) = self.context {
            // Simple word overlap with context
            let content_words: HashSet<&str> = content.split_whitespace().collect();
            let ctx_words: HashSet<&str> = ctx.split_whitespace().collect();
            
            if content_words.is_empty() || ctx_words.is_empty() {
                return 0.5;
            }
            
            let overlap = content_words.intersection(&ctx_words).count();
            let coverage = overlap as f32 / content_words.len() as f32;
            
            coverage.min(1.0)
        } else {
            // No context = assume neutral relevance
            0.5
        }
    }
    
    /// Measure coherence (placeholder)
    fn measure_coherence(&self, content: &str) -> f32 {
        // Simple heuristic: penalize very short or very repetitive content
        let word_count = content.split_whitespace().count();
        
        if word_count < 10 {
            return 0.3;
        }
        
        // Check for repetition
        let words: Vec<&str> = content.split_whitespace().collect();
        let unique_words: HashSet<&str> = words.iter().cloned().collect();
        
        let uniqueness = unique_words.len() as f32 / words.len() as f32;
        
        // Balance between too repetitive and too varied
        if uniqueness < 0.3 {
            0.4 // Too repetitive
        } else if uniqueness > 0.9 {
            0.7 // Very varied (might be incoherent)
        } else {
            0.8 // Good balance
        }
    }
}

impl Scorer for PrecisionEngine {
    fn score(&self, candidates: &[Candidate]) -> Vec<f32> {
        self.calculate(candidates)
    }
    
    fn name(&self) -> &str {
        "Precision"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_diversity_analyzer() {
        let analyzer = DiversityAnalyzer::default();
        let candidates = vec![
            Candidate::new("1", "This is a unique response about AI"),
            Candidate::new("2", "Another different viewpoint on machine learning"),
            Candidate::new("3", "Yet another completely distinct concept"),
        ];
        
        let scores = analyzer.calculate(&candidates);
        assert_eq!(scores.len(), 3);
        assert!(scores.iter().all(|s| *s > 0.0));
    }
    
    #[test]
    fn test_originality_scorer() {
        let scorer = OriginalityScorer::default();
        let candidates = vec![
            Candidate::new("1", "I can help you with your tasks as an AI"),
            Candidate::new("2", "Create a marketing strategy for your product"),
        ];
        
        let scores = scorer.calculate(&candidates);
        assert_eq!(scores.len(), 2);
    }
    
    #[test]
    fn test_precision_engine() {
        let engine = PrecisionEngine::new()
            .with_context("marketing AI product strategy");
            
        let candidates = vec![
            Candidate::new("1", "Marketing strategy: focus on digital channels and AI products"),
            Candidate::new("2", "To market your AI product, use targeted digital campaigns"),
        ];
        
        let scores = engine.calculate(&candidates);
        assert_eq!(scores.len(), 2);
    }
}

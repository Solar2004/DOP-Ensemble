//! Divergent Generator for DOP-Ensemble
//!
//! Responsible for generating multiple candidate responses with controlled
//! stochasticity to explore the "idea space" before selection.
//!
//! # Techniques Used
//!
//! 1. **Stochastic Sampling**: Temperature-controlled token selection
//! 2. **Context Perturbation**: Varying prompt framing per candidate
//! 3. **Diversity Constraints**: Explicit instructions to avoid similar outputs
//!
//! # API Support
//!
//! The generator supports two API backends:
//! - **Lunaris API**: Custom provider system (https://github.com/Solar2004/lunaris-ai-api)
//! - **OpenAI API Compatible**: Standard OpenAI-compatible endpoints

use crate::config::Config;
use crate::types::{Candidate, Schema};
use serde::{Deserialize, Serialize};

/// API type for LLM backend
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ApiType {
    /// Lunaris API (custom provider system)
    #[default]
    #[serde(rename = "lunaris")]
    Lunaris,
    /// OpenAI API compatible
    #[serde(rename = "openai")]
    OpenAI,
}

impl std::fmt::Display for ApiType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ApiType::Lunaris => write!(f, "lunaris"),
            ApiType::OpenAI => write!(f, "openai"),
        }
    }
}

impl std::str::FromStr for ApiType {
    type Err = String;
    
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "lunaris" => Ok(ApiType::Lunaris),
            "openai" => Ok(ApiType::OpenAI),
            _ => Err(format!("Unknown API type: {}. Use 'lunaris' or 'openai'", s)),
        }
    }
}

/// AI Client for calling LLM providers
/// Supports both Lunaris API and OpenAI API compatible endpoints
pub mod ai_client {
    use reqwest::Client;
    use serde_json::{json, Value};
    use std::env;
    use thiserror::Error;

    use super::ApiType;

    #[derive(Debug, Error)]
    pub enum AiError {
        #[error("Reqwest error: {0}")]
        Reqwest(#[from] reqwest::Error),
        #[error("Response parse error")]
        ParseError,
        #[error("API error: {0}")]
        Api(String),
    }

    #[derive(Debug, Clone)]
    pub struct AiClient {
        client: Client,
        endpoint: String,
        api_type: ApiType,
        api_key: Option<String>,
    }

    impl Default for AiClient {
        fn default() -> Self {
            Self::new()
        }
    }

    impl AiClient {
        /// Create a new AI client with default settings (Lunaris API)
        pub fn new() -> Self {
            let api_base_url = env::var("AI_API_BASE_URL")
                .unwrap_or_else(|_| "http://127.0.0.1:8789".to_string());
            let endpoint = format!("{}/chat", api_base_url.trim_end_matches('/'));

            Self {
                client: Client::new(),
                endpoint,
                api_type: ApiType::Lunaris,
                api_key: None,
            }
        }

        /// Create a new AI client with specific API type
        pub fn with_api_type(api_type: ApiType) -> Self {
            let (endpoint, api_key) = match api_type {
                ApiType::Lunaris => {
                    let api_base_url = env::var("AI_API_BASE_URL")
                        .unwrap_or_else(|_| "http://127.0.0.1:8789".to_string());
                    let endpoint = format!("{}/chat", api_base_url.trim_end_matches('/'));
                    (endpoint, None)
                }
                ApiType::OpenAI => {
                    let api_base_url = env::var("OPENAI_API_BASE_URL")
                        .unwrap_or_else(|_| "https://api.openai.com/v1".to_string());
                    let endpoint = format!("{}/chat/completions", api_base_url.trim_end_matches('/'));
                    let api_key = env::var("OPENAI_API_KEY").ok();
                    (endpoint, api_key)
                }
            };

            Self {
                client: Client::new(),
                endpoint,
                api_type,
                api_key,
            }
        }

        /// Set API type after creation
        pub fn set_api_type(&mut self, api_type: ApiType) {
            let (endpoint, api_key) = match api_type {
                ApiType::Lunaris => {
                    let api_base_url = env::var("AI_API_BASE_URL")
                        .unwrap_or_else(|_| "http://127.0.0.1:8789".to_string());
                    let endpoint = format!("{}/chat", api_base_url.trim_end_matches('/'));
                    (endpoint, None)
                }
                ApiType::OpenAI => {
                    let api_base_url = env::var("OPENAI_API_BASE_URL")
                        .unwrap_or_else(|_| "https://api.openai.com/v1".to_string());
                    let endpoint = format!("{}/chat/completions", api_base_url.trim_end_matches('/'));
                    let api_key = env::var("OPENAI_API_KEY").ok();
                    (endpoint, api_key)
                }
            };

            self.endpoint = endpoint;
            self.api_type = api_type;
            self.api_key = api_key;
        }

        /// Ask the LLM provider using the configured API type
        pub async fn ask(&self, system_prompt: &str, user_prompt: &str) -> Result<String, AiError> {
            match self.api_type {
                ApiType::Lunaris => self.ask_lunaris(system_prompt, user_prompt).await,
                ApiType::OpenAI => self.ask_openai(system_prompt, user_prompt).await,
            }
        }

        /// Ask Lunaris API (custom provider system)
        async fn ask_lunaris(&self, system_prompt: &str, user_prompt: &str) -> Result<String, AiError> {
            let payload = json!({
                "messages": [
                    { "role": "system", "content": system_prompt },
                    { "role": "user", "content": user_prompt }
                ],
                "provider": "groq", 
                "model": "llama-3.3-70b-versatile", 
                "stream": false
            });

            let response = self.client.post(&self.endpoint)
                .json(&payload)
                .send()
                .await?;

            if !response.status().is_success() {
                println!("AI Error Status: {}", response.status());
                return Err(AiError::ParseError);
            }

            let text = response.text().await?;
            let mut final_answer = text.clone();

            if let Ok(json_resp) = serde_json::from_str::<Value>(&text) {
                // Priority parsing matching the user requirements
                if let Some(c) = json_resp.get("content").and_then(|v| v.as_str()) {
                    final_answer = c.to_string();
                } else if let Some(r) = json_resp.get("response").and_then(|v| v.as_str()) {
                    final_answer = r.to_string();
                } else if let Some(c) = json_resp.pointer("/choices/0/message/content").and_then(|v| v.as_str()) {
                    final_answer = c.to_string();
                }
            }

            Ok(final_answer)
        }

        /// Ask OpenAI API compatible endpoint
        async fn ask_openai(&self, system_prompt: &str, user_prompt: &str) -> Result<String, AiError> {
            let mut request = self.client.post(&self.endpoint)
                .header("Content-Type", "application/json");

            // Add API key if available
            if let Some(ref key) = self.api_key {
                request = request.header("Authorization", format!("Bearer {}", key));
            }

            let payload = json!({
                "messages": [
                    { "role": "system", "content": system_prompt },
                    { "role": "user", "content": user_prompt }
                ],
                "model": "gpt-4",
                "temperature": 0.7,
                "max_tokens": 2048
            });

            let response = request.json(&payload).send().await?;

            if !response.status().is_success() {
                let status = response.status();
                let text = response.text().await.unwrap_or_default();
                return Err(AiError::Api(format!("Status {}: {}", status, text)));
            }

            let text = response.text().await?;
            let mut final_answer = String::new();

            if let Ok(json_resp) = serde_json::from_str::<Value>(&text) {
                if let Some(c) = json_resp.pointer("/choices/0/message/content").and_then(|v| v.as_str()) {
                    final_answer = c.to_string();
                } else if let Some(c) = json_resp.get("content").and_then(|v| v.as_str()) {
                    final_answer = c.to_string();
                }
            }

            if final_answer.is_empty() {
                return Err(AiError::ParseError);
            }

            Ok(final_answer)
        }
    }
}

/// Jimmy LLM Backend that implements LLMBackend trait for use with DivergentGenerator
pub struct JimmyBackend {
    client: ai_client::AiClient,
    api_type: ApiType,
}

impl JimmyBackend {
    pub fn new() -> Self {
        Self {
            client: ai_client::AiClient::new(),
            api_type: ApiType::Lunaris,
        }
    }

    /// Create a new backend with specific API type
    pub fn with_api_type(api_type: ApiType) -> Self {
        Self {
            client: ai_client::AiClient::with_api_type(api_type),
            api_type,
        }
    }

    /// Set the API type
    pub fn set_api_type(&mut self, api_type: ApiType) {
        self.api_type = api_type;
        self.client.set_api_type(api_type);
    }
}

impl Default for JimmyBackend {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait::async_trait]
impl LLMBackend for JimmyBackend {
    async fn generate(
        &self,
        prompt: &str,
        _temperature: f32,
        _max_tokens: usize,
    ) -> Result<String, LLMError> {
        self.client.ask("You are a creative AI assistant.", prompt)
            .await
            .map_err(|e| LLMError::Api(e.to_string()))
    }
    
    fn model(&self) -> &str {
        "llama3.1-8B"
    }
}

/// Trait for LLM backends
#[async_trait::async_trait]
pub trait LLMBackend: Send + Sync {
    /// Generate a response from the LLM
    async fn generate(
        &self,
        prompt: &str,
        temperature: f32,
        max_tokens: usize,
    ) -> Result<String, LLMError>;
    
    /// Get the model name
    fn model(&self) -> &str;
}

/// Errors that can occur during generation
#[derive(Debug, thiserror::Error)]
pub enum LLMError {
    #[error("API error: {0}")]
    Api(String),
    
    #[error("Network error: {0}")]
    Network(#[from] reqwest::Error),
    
    #[error("Parse error: {0}")]
    Parse(String),
    
    #[error("Rate limit exceeded")]
    RateLimit,
    
    #[error("Authentication failed")]
    Auth,
}

/// Divergent Generator
///
/// Generates multiple candidate responses with controlled diversity
pub struct DivergentGenerator {
    /// Configuration
    config: Config,
    /// Optional LLM backend
    backend: Option<Box<dyn LLMBackend>>,
    /// API type to use
    #[allow(dead_code)]
    api_type: ApiType,
}

impl DivergentGenerator {
    /// Create a new divergent generator (uses Lunaris API by default)
    pub fn new(config: Config) -> Self {
        Self {
            config,
            backend: None,
            api_type: ApiType::Lunaris,
        }
    }
    
    /// Create a new divergent generator with specific API type
    pub fn with_api_type(config: Config, api_type: ApiType) -> Self {
        Self {
            config,
            backend: None,
            api_type,
        }
    }
    
    /// Set the LLM backend
    pub fn with_backend(mut self, backend: Box<dyn LLMBackend>) -> Self {
        self.backend = Some(backend);
        self
    }
    
    /// Generate multiple candidates
    ///
    /// This is the main entry point for divergent generation.
    /// It generates N candidates with controlled diversity.
    pub async fn generate_candidates(
        &self,
        prompt: &str,
        context: Option<&str>,
        schema: Option<&Schema>,
    ) -> Result<Vec<Candidate>, GeneratorError> {
        let n = self.config.n_candidates;
        let mut candidates = Vec::with_capacity(n);
        
        for i in 0..n {
            // Vary temperature slightly for each candidate to increase diversity
            let temp = self.vary_temperature(i);
            
            // Perturb the prompt for this iteration
            let perturbed_prompt = self.perturb_prompt(
                prompt, 
                context, 
                schema, 
                i, 
                n
            );
            
            let content = if let Some(ref backend) = self.backend {
                // Use actual LLM backend
                backend.generate(&perturbed_prompt, temp, self.config.max_tokens).await?
            } else {
                // Simulated generation for testing
                self.simulate_generation(&perturbed_prompt, i)
            };
            
            let candidate = Candidate::new(format!("candidate_{}", i), content);
            candidates.push(candidate);
        }
        
        Ok(candidates)
    }
    
    /// Vary temperature per candidate to increase diversity
    fn vary_temperature(&self, index: usize) -> f32 {
        // Add some variation around the base temperature
        let base = self.config.temperature;
        let variation = 0.1 * ((index % 3) as f32) - 0.1; // -0.1, 0, 0.1
        (base + variation).clamp(0.1, 1.5)
    }
    
    /// Perturb the prompt to encourage different responses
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
    
    /// Simulate LLM generation for testing
    fn simulate_generation(&self, prompt: &str, index: usize) -> String {
        // This is a placeholder for actual LLM generation
        // In production, this would call the LLM backend
        format!(
            "Generated response {} for prompt: {}\n\nThis is a simulated diverse response with creative elements.",
            index + 1,
            &prompt[..prompt.len().min(50)]
        )
    }
}

/// Generator errors
#[derive(Debug, thiserror::Error)]
pub enum GeneratorError {
    #[error("No LLM backend configured")]
    NoBackend,
    
    #[error("LLM error: {0}")]
    LLM(#[from] LLMError),
    
    #[error("Generation failed: {0}")]
    Failed(String),
}

/// Context Retriever for RAG
///
/// In production, this would query a knowledge base
pub struct ContextRetriever {
    /// Knowledge base (placeholder)
    knowledge_base: Option<String>,
}

impl ContextRetriever {
    pub fn new() -> Self {
        Self { knowledge_base: None }
    }
    
    pub fn with_knowledge_base(mut self, kb: impl Into<String>) -> Self {
        self.knowledge_base = Some(kb.into());
        self
    }
    
    /// Retrieve relevant context for a query
    pub async fn retrieve(&self, _query: &str) -> Option<String> {
        // Simplified: return knowledge base if available
        // In production: semantic search over knowledge base
        self.knowledge_base.clone()
    }
}

impl Default for ContextRetriever {
    fn default() -> Self {
        Self::new()
    }
}

/// Fact Checker
///
/// Validates factual claims in generated content
pub struct FactChecker {
    /// Trusted knowledge source (placeholder)
    #[allow(dead_code)]
    trusted_source: Option<String>,
}

impl FactChecker {
    pub fn new() -> Self {
        Self { trusted_source: None }
    }
    
    /// Check facts in content
    ///
    /// Returns a map of claim -> is_valid
    pub async fn check(&self, _content: &str) -> std::collections::HashMap<String, bool> {
        // Placeholder implementation
        // In production: extract claims and verify against knowledge base
        std::collections::HashMap::new()
    }
}

impl Default for FactChecker {
    fn default() -> Self {
        Self::new()
    }
}

/// Structure Enforcer
///
/// Ensures output conforms to specified schema
pub struct StructureEnforcer {
    /// Target schema
    schema: Option<Schema>,
}

impl StructureEnforcer {
    pub fn new() -> Self {
        Self { schema: None }
    }
    
    pub fn with_schema(mut self, schema: Schema) -> Self {
        self.schema = Some(schema);
        self
    }
    
    /// Enforce structure on content
    pub fn enforce(&self, content: &str) -> Result<String, StructureError> {
        if let Some(ref schema) = self.schema {
            // In production, this would:
            // 1. Parse the content as JSON (or convert)
            // 2. Validate against schema
            // 3. Return structured output or error
            
            // For now, just return as-is with a note
            Ok(format!("[Structured: {:?}] {}", schema, content))
        } else {
            Ok(content.to_string())
        }
    }
}

impl Default for StructureEnforcer {
    fn default() -> Self {
        Self::new()
    }
}

/// Structure enforcement errors
#[derive(Debug, thiserror::Error)]
pub enum StructureError {
    #[error("Invalid format: {0}")]
    InvalidFormat(String),
    
    #[error("Schema validation failed: {0}")]
    ValidationFailed(String),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_generator_creation() {
        let config = Config::default();
        let generator = DivergentGenerator::new(config);
        assert!(generator.backend.is_none());
    }
    
    #[test]
    fn test_temperature_variation() {
        let config = Config::default();
        let generator = DivergentGenerator::new(config);
        
        let temp0 = generator.vary_temperature(0);
        let temp1 = generator.vary_temperature(1);
        
        assert!(temp0 != temp1);
    }
    
    #[test]
    fn test_context_retriever() {
        let retriever = ContextRetriever::new()
            .with_knowledge_base("test knowledge".to_string());
        
        // Synchronous for testing
        assert!(retriever.knowledge_base.is_some());
    }
}

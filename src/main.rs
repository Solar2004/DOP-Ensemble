//! DOP-Ensemble CLI
//!
//! Command-line interface for the Divergent–Originality–Precision Ensemble Framework
//!
//! # Usage
//!
//! ```bash
//! dop-ensemble generate "Create a team of AI agents for marketing"
//!
//! dop-ensemble generate "Your prompt" --alpha 0.5 --beta 0.3 --gamma 0.2
//! ```

use clap::{Parser, ValueEnum};
use dop_ensemble::types::SelectionStrategy;
use dop_ensemble::{
    ApiType, Config, DOPEngine, Schema,
};
use std::path::PathBuf;
use tracing::{info, warn};

/// DOP-Ensemble CLI
#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    /// The prompt to generate from
    #[arg(default_value = "")]
    prompt: String,
    
    /// Diversity weight (alpha)
    #[arg(long, default_value_t = 0.33)]
    alpha: f32,
    
    /// Originality weight (beta)
    #[arg(long, default_value_t = 0.33)]
    beta: f32,
    
    /// Precision weight (gamma)
    #[arg(long, default_value_t = 0.34)]
    gamma: f32,
    
    /// Number of candidates to generate
    #[arg(short, long, default_value_t = 5)]
    candidates: usize,
    
    /// Temperature for generation
    #[arg(short, long, default_value_t = 0.7)]
    temperature: f32,
    
    /// Minimum score threshold
    #[arg(long, default_value_t = 0.5)]
    threshold: f32,
    
    /// Context file for RAG
    #[arg(long)]
    context_file: Option<PathBuf>,
    
    /// Schema file for structured output
    #[arg(long)]
    schema_file: Option<PathBuf>,
    
    /// Enable fact checking
    #[arg(long)]
    fact_check: bool,
    
    /// Selection strategy
    #[arg(long, value_enum, default_value = "greedy")]
    strategy: SelectionArg,
    
    /// API type to use (lunaris or openai)
    #[arg(long, default_value = "lunaris")]
    api: String,
    
    /// Verbose output
    #[arg(short, long, action = clap::ArgAction::Count)]
    verbose: u8,
}

#[derive(Debug, Clone, ValueEnum)]
enum SelectionArg {
    Greedy,
    Threshold,
    TopK,
    LlmMerge,
}

impl From<SelectionArg> for SelectionStrategy {
    fn from(arg: SelectionArg) -> Self {
        match arg {
            SelectionArg::Greedy => SelectionStrategy::Greedy,
            SelectionArg::Threshold => SelectionStrategy::Threshold,
            SelectionArg::TopK => SelectionStrategy::top_k(3, false),
            SelectionArg::LlmMerge => SelectionStrategy::llm_merge(3),
        }
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Parse arguments
    let args = Args::parse();
    
    // Setup logging
    let log_level = match args.verbose {
        0 => tracing::Level::INFO,
        1 => tracing::Level::DEBUG,
        _ => tracing::Level::TRACE,
    };
    
    tracing_subscriber::fmt()
        .with_max_level(log_level)
        .init();
    
    info!("DOP-Ensemble v{}", dop_ensemble::VERSION);
    
    // Build configuration
    let mut config = Config::with_weights(args.alpha, args.beta, args.gamma);
    config.n_candidates = args.candidates;
    config.temperature = args.temperature;
    config.threshold = args.threshold;
    config.enable_fact_check = args.fact_check;
    
    // Parse and set API type
    let api_type: ApiType = args.api.parse().unwrap_or_else(|e| {
        eprintln!("Warning: {}. Using default (lunaris)", e);
        ApiType::Lunaris
    });
    config.api_type = api_type;
    
    info!("Using API type: {}", config.api_type);
    
    // Validate config
    if let Err(e) = config.validate() {
        warn!("Config validation warning: {}", e);
    }
    
    // Create engine
    let mut engine = DOPEngine::new(config)
        .with_selection_strategy(args.strategy.into());
    
    // Load context from file if provided
    if let Some(ctx_file) = &args.context_file {
        if ctx_file.exists() {
            let content = std::fs::read_to_string(ctx_file)?;
            engine = engine.with_rag_context(content);
            info!("Loaded context from {:?}", ctx_file);
        }
    }
    
    // Load schema from file if provided
    if let Some(schema_file) = &args.schema_file {
        if schema_file.exists() {
            let content = std::fs::read_to_string(schema_file)?;
            let schema = Schema::json(&content)?;
            engine = engine.with_schema(schema);
            info!("Loaded schema from {:?}", schema_file);
        }
    }
    
    // If no prompt provided, run interactive mode
    let prompt = if args.prompt.is_empty() {
        println!("Enter your prompt (or Ctrl+C to exit):");
        let mut input = String::new();
        std::io::stdin().read_line(&mut input)?;
        input.trim().to_string()
    } else {
        args.prompt.clone()
    };
    
    info!("Generating with prompt: {}", &prompt);
    
    // Generate
    match engine.generate(&prompt, Option::<&str>::None, None).await {
        Ok(response) => {
            println!("\n=== OUTPUT ===\n");
            println!("{}", response.output);
            
            println!("\n=== METRICS ===\n");
            println!("Composite Score (S): {:.3}", response.score);
            println!("  Diversity (D):       {:.3}", response.diversity);
            println!("  Originality (O):    {:.3}", response.originality);
            println!("  Precision (P):      {:.3}", response.precision);
            
            println!("\n=== CANDIDATES ===\n");
            for candidate in &response.all_candidates {
                let score = candidate.score.unwrap_or(0.0);
                println!("[{}] Score: {:.3}", candidate.id, score);
                println!("{}", &candidate.content);
                println!("---");
            }
        }
        
        Err(e) => {
            eprintln!("Error: {}", e);
            std::process::exit(1);
        }
    }
    
    Ok(())
}

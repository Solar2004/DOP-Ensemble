# DOP-Ensemble Documentation

## What is DOP-Ensemble?

**DOP-Ensemble** is a Rust library + CLI tool that implements a creative AI ensemble framework. It generates multiple candidate responses, scores them by creativity metrics (Diversity, Originality, Precision), and selects the best output.

## Installation

### As a CLI Tool

```bash
# Clone the repository
git clone https://github.com/yourusername/DOP-Ensemble.git
cd DOP-Ensemble

# Build the CLI
cargo build --release

# Run the binary
./target/release/dop-ensemble "Your prompt here"
```

### As a Library

Add to your `Cargo.toml`:

```toml
[dependencies]
dop-ensemble = "0.1"
```

## Usage

### Option 1: CLI (Command Line)

#### Lunaris API (Default)

```bash
# Set the Lunaris API endpoint (if different from default)
set AI_API_BASE_URL=http://127.0.0.1:8789

# Run with default Lunaris API
dop-ensemble "Create a team of AI agents for marketing"
```

#### OpenAI API Compatible

```bash
# Set your OpenAI API key
set OPENAI_API_KEY=sk-your-api-key-here

# Optional: Change API base URL (for Azure, local models, etc.)
set OPENAI_API_BASE_URL=https://api.openai.com/v1

# Run with OpenAI compatible API
dop-ensemble "Create a team of AI agents for marketing" --api openai
```

#### CLI Options

```bash
dop-ensemble "Your prompt" \
  --api openai \              # API type: lunaris (default) or openai
  --alpha 0.4 \               # Diversity weight
  --beta 0.3 \                # Originality weight  
  --gamma 0.3 \               # Precision weight
  --candidates 5 \            # Number of candidates to generate
  --temperature 0.7 \         # Sampling temperature
  --threshold 0.5 \           # Minimum score threshold
```

### Option 2: As a Rust Library

#### Basic Example

```rust
use dop_ensemble::{DOPEngine, Config};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let config = Config::default();
    let engine = DOPEngine::new(config);
    
    let result = engine.generate("Create a marketing team", None, None).await?;
    
    println!("Output: {}", result.output);
    println!("Score: {}", result.score);
    
    Ok(())
}
```

#### Using OpenAI API

```rust
use dop_ensemble::{Config, ApiType};

fn main() {
    let config = Config {
        api_type: ApiType::OpenAI,
        api_key: Some("sk-your-api-key".to_string()),
        n_candidates: 5,
        temperature: 0.7,
        ..Default::default()
    };
    
    let engine = DOPEngine::new(config);
    // ... use engine
}
```

#### Programmatic Usage with Custom Weights

```rust
use dop_ensemble::{Config, DOPEngine, ScoreWeights};

fn main() {
    // Custom creativity weights
    let weights = ScoreWeights {
        alpha: 0.5,  // More diversity
        beta: 0.3,   // Originality  
        gamma: 0.2,  // Less precision
    };
    
    let config = Config::with_weights(weights.alpha, weights.beta, weights.gamma);
    let engine = DOPEngine::new(config);
    // ... use engine
}
```

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `AI_API_BASE_URL` | Lunaris API endpoint | `http://127.0.0.1:8789` |
| `OPENAI_API_KEY` | OpenAI API key | None (required for OpenAI) |
| `OPENAI_API_BASE_URL` | OpenAI-compatible endpoint | `https://api.openai.com/v1` |

## API Configuration

### Lunaris API

The Lunaris API is a custom provider system. See: https://github.com/Solar2004/lunaris-ai-api

```rust
let config = Config {
    api_type: ApiType::Lunaris,
    ..Default::default()
};
```

### OpenAI API Compatible

Works with any OpenAI-compatible endpoint:
- OpenAI official API
- Azure OpenAI
- Local models (LM Studio, Ollama, etc.)
- Third-party compatible APIs

```rust
let config = Config {
    api_type: ApiType::OpenAI,
    api_key: Some("your-api-key".to_string()),
    ..Default::default()
};
```

## Architecture

```
User Input
    │
    ▼
Divergent Generator (N candidates)
    │
    ▼
Scoring (Diversity + Originality + Precision)
    │
    ▼
Selector (best candidate)
    │
    ▼
Final Output
```

## Configuration Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `alpha` | f32 | 0.33 | Diversity weight |
| `beta` | f32 | 0.33 | Originality weight |
| `gamma` | f32 | 0.34 | Precision weight |
| `n_candidates` | usize | 5 | Number of candidates |
| `temperature` | f32 | 0.7 | Sampling temperature |
| `api_type` | ApiType | Lunaris | API backend |

## Troubleshooting

### OpenAI API Error

If you get an authentication error:
1. Check that `OPENAI_API_KEY` is set correctly
2. Verify your API key has sufficient credits
3. For Azure: ensure `OPENAI_API_BASE_URL` points to your Azure endpoint

### Connection Error

If you can't connect to Lunaris API:
1. Verify the Lunaris server is running
2. Check `AI_API_BASE_URL` environment variable
3. Default endpoint is `http://127.0.0.1:8789`

## License

Apache License 2.0 - See LICENSE file for details.

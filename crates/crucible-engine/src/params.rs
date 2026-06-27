//! Generation parameters and output.

use crucible_sampler::SamplingParams;

/// Parameters for a single [`crate::Engine::generate`] call.
#[derive(Debug, Clone)]
pub struct GenerateParams {
    /// Maximum number of tokens to generate (excludes the prompt).
    pub max_tokens: usize,
    /// Sampling parameters (greedy by default).
    pub sampling: SamplingParams,
    /// RNG seed; with the same prompt and params, the same seed reproduces the output.
    pub seed: u64,
    /// Whether to prepend the beginning-of-sequence token to the prompt.
    pub add_bos: bool,
}

impl Default for GenerateParams {
    fn default() -> Self {
        Self {
            max_tokens: 128,
            sampling: SamplingParams::greedy(),
            seed: 0,
            add_bos: true,
        }
    }
}

impl GenerateParams {
    /// Sets the maximum number of generated tokens.
    #[must_use]
    pub fn with_max_tokens(mut self, max_tokens: usize) -> Self {
        self.max_tokens = max_tokens;
        self
    }

    /// Sets the sampling parameters.
    #[must_use]
    pub fn with_sampling(mut self, sampling: SamplingParams) -> Self {
        self.sampling = sampling;
        self
    }

    /// Sets the RNG seed.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Sets whether to prepend the BOS token.
    #[must_use]
    pub fn with_add_bos(mut self, add_bos: bool) -> Self {
        self.add_bos = add_bos;
        self
    }
}

/// The result of a generation.
#[derive(Debug, Clone)]
pub struct Generation {
    /// Number of prompt tokens (including BOS if added).
    pub prompt_tokens: usize,
    /// The generated token ids (excludes the prompt and any stopping EOS).
    pub tokens: Vec<u32>,
    /// The decoded text of [`Generation::tokens`].
    pub text: String,
    /// Whether generation stopped because the model emitted the EOS token.
    pub stopped_on_eos: bool,
}

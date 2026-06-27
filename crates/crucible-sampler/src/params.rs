//! Token sampling parameters.

/// Parameters controlling token sampling (CLAUDE.md §6).
///
/// Disabled-value conventions: `temperature <= 0` ⇒ greedy/argmax; `top_k == 0` ⇒ off;
/// `top_p >= 1.0` ⇒ off; `min_p == 0.0` ⇒ off.
#[derive(Debug, Clone, PartialEq)]
pub struct SamplingParams {
    /// Softmax temperature. `<= 0` selects greedy (argmax) decoding.
    pub temperature: f32,
    /// Keep only the `top_k` highest-probability tokens (`0` disables).
    pub top_k: usize,
    /// Nucleus sampling: keep the smallest set whose cumulative probability is `>= top_p`
    /// (`>= 1.0` disables).
    pub top_p: f32,
    /// Keep tokens whose probability is `>= min_p * max_prob` (`0.0` disables).
    pub min_p: f32,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self::greedy()
    }
}

impl SamplingParams {
    /// Greedy (deterministic argmax) decoding — all randomized filters disabled.
    #[must_use]
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
        }
    }

    /// Sets the temperature.
    #[must_use]
    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = temperature;
        self
    }

    /// Sets the top-K cutoff.
    #[must_use]
    pub fn with_top_k(mut self, top_k: usize) -> Self {
        self.top_k = top_k;
        self
    }

    /// Sets the top-P (nucleus) cutoff.
    #[must_use]
    pub fn with_top_p(mut self, top_p: f32) -> Self {
        self.top_p = top_p;
        self
    }

    /// Sets the min-P cutoff.
    #[must_use]
    pub fn with_min_p(mut self, min_p: f32) -> Self {
        self.min_p = min_p;
        self
    }
}

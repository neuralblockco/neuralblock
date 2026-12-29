//! Inference with the chain's own model (the model-access rules-8). **Not consensus:** floating point is used throughout,
//! nothing here feeds back into blocks, and the node answers from its current state.
//!
//! - [`model::Model`]: the trunk plus one lane's expert of a model state, in the GPT-NeoX layout (parallel residual,
//!   rotary on 16 of each head's 64 dimensions, GELU MLP, untied embeddings), evaluated in `f32` on the CPU from the
//!   state's `W16` weights (real value `W16 · 2^(e_t − 8)`), with a KV cache and no dropout.
//! - [`tokenizer::Tokenizer`]: the byte-level BPE of a Hugging Face `tokenizer.json` (the Comma v0.1 tokenizer), with
//!   the reserved chat IDs of the NeuralHash rules inserted by ID, never from user text.
//! - [`stats`]: the model's size and training statistics, and the level `L0`-`L5` from evaluation scores.
//! - [`eval`]: the evaluation runner over a pinned suite directory (bits per byte, zero-shot multiple choice, the
//!   NeuralBlock quiz).

pub mod eval;
mod json;
pub mod model;
pub mod stats;
pub mod tokenizer;

pub use model::{Generation, Model, Sampling};
pub use tokenizer::Tokenizer;

/// `<|begin_of_text|>`.
pub const BOS: u32 = 2;
/// `<|end_of_text|>`.
pub const EOS: u32 = 3;
/// `<|im_start|>`.
pub const IM_START: u32 = 64_000;
/// `<|im_end|>`: the stop token of a chat answer.
pub const IM_END: u32 = 64_001;

/// The ChatML prompt of the model-access rules: an optional system turn, the user turn and the opening of the assistant
/// turn. Special tokens are inserted by ID.
pub fn chat_prompt(tok: &Tokenizer, system: Option<&str>, question: &str) -> Vec<u32> {
    let mut ids = vec![BOS];
    let turn = |role: &str, content: &str, ids: &mut Vec<u32>| {
        ids.push(IM_START);
        ids.extend(tok.encode(&format!("{role}\n{content}")));
        ids.push(IM_END);
        ids.extend(tok.encode("\n"));
    };
    if let Some(s) = system {
        turn("system", s, &mut ids);
    }
    turn("user", question, &mut ids);
    ids.push(IM_START);
    ids.extend(tok.encode("assistant\n"));
    ids
}

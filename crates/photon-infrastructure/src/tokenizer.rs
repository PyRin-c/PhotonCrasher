use std::path::Path;
use std::str::FromStr;

use photon_domain::{DomainError, DomainResult, TokenizerPort};

/// Dependency-free deterministic UTF-8 byte tokenizer (`vocab_size = 256`).
///
/// Matches the `tiny()` presets (`vocab_size = 256`) out of the box for reproducible
/// cross-language end-to-end text training, evaluation, and generation tests.
#[derive(Debug, Default, Clone, Copy)]
pub struct ByteTokenizer;

impl ByteTokenizer {
    pub const fn new() -> Self {
        Self
    }
}

impl TokenizerPort for ByteTokenizer {
    fn vocab_size(&self) -> usize {
        256
    }

    fn encode(&self, text: &str) -> DomainResult<Vec<u32>> {
        Ok(text.as_bytes().iter().map(|&b| u32::from(b)).collect())
    }

    /// Decodes byte token IDs (`0..=255`) into a UTF-8 `String`.
    ///
    /// Valid UTF-8 sequences (including interior NUL `U+0000`) round-trip losslessly; arbitrary
    /// non-UTF-8 byte sequences (e.g. `[255]`) follow `String::from_utf8_lossy` replacement rules.
    fn decode(&self, token_ids: &[u32]) -> DomainResult<String> {
        let mut bytes = Vec::with_capacity(token_ids.len());
        for &id in token_ids {
            if id > 255 {
                return Err(DomainError::InvalidInput(format!(
                    "ByteTokenizer token id {id} out of range 0..=255"
                )));
            }
            bytes.push(id as u8);
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}

/// Pure-Rust HuggingFace `tokenizer.json` adapter (supports Llama 32k BPE/Unigram tokenizers).
#[derive(Debug, Clone)]
pub struct HfTokenizer {
    inner: tokenizers::Tokenizer,
}

impl HfTokenizer {
    pub fn from_file(path: &Path) -> DomainResult<Self> {
        let inner = tokenizers::Tokenizer::from_file(path).map_err(|e| {
            DomainError::InvalidInput(format!(
                "failed to load HuggingFace tokenizer {}: {e}",
                path.display()
            ))
        })?;
        Ok(Self { inner })
    }

    pub fn from_json_str(json: &str) -> DomainResult<Self> {
        let inner = tokenizers::Tokenizer::from_str(json)
            .map_err(|e| DomainError::InvalidInput(format!("invalid tokenizer JSON: {e}")))?;
        Ok(Self { inner })
    }
}

impl TokenizerPort for HfTokenizer {
    fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }

    fn encode(&self, text: &str) -> DomainResult<Vec<u32>> {
        let encoding = self
            .inner
            .encode(text, false)
            .map_err(|e| DomainError::Backend(format!("tokenizer encode failed: {e}")))?;
        Ok(encoding.get_ids().to_vec())
    }

    fn decode(&self, token_ids: &[u32]) -> DomainResult<String> {
        self.inner
            .decode(token_ids, true)
            .map_err(|e| DomainError::Backend(format!("tokenizer decode failed: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_tokenizer_roundtrips_utf8() {
        let tok = ByteTokenizer::new();
        assert_eq!(tok.vocab_size(), 256);
        let text = "PHOTON: Hierarchical Autoregressive Modeling (富士通)";
        let ids = tok.encode(text).unwrap();
        assert_eq!(tok.decode(&ids).unwrap(), text);
    }

    #[test]
    fn hf_tokenizer_loads_minimal_wordlevel_json() {
        let json = r#"{
          "version": "1.0",
          "truncation": null,
          "padding": null,
          "added_tokens": [],
          "normalizer": null,
          "pre_tokenizer": {"type": "Whitespace"},
          "post_processor": null,
          "decoder": null,
          "model": {
            "type": "WordLevel",
            "vocab": {"<unk>": 0, "hello": 1, "photon": 2, "world": 3},
            "unk_token": "<unk>"
          }
        }"#;
        let tok = HfTokenizer::from_json_str(json).unwrap();
        assert_eq!(tok.vocab_size(), 4);
        let ids = tok.encode("hello photon world").unwrap();
        assert_eq!(ids, vec![1, 2, 3]);
        assert_eq!(tok.decode(&ids).unwrap(), "hello photon world");
    }
}

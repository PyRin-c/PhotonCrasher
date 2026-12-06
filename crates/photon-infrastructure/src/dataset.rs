use photon_domain::{DomainError, DomainResult, TokenDatasetPort, TokenizerPort};

/// Contiguous chunked token dataset yielding fixed-shape `[batch_size, seq_len]` mini-batches,
/// with explicit accounting of remainder tokens/sequences dropped by `chunks_exact`.
#[derive(Debug, Clone)]
pub struct ChunkedTokenDataset {
    batches: Vec<Vec<Vec<u32>>>,
    cursor: usize,
    total_source_tokens: usize,
    dropped_tokens: usize,
    dropped_sequences: usize,
}

impl ChunkedTokenDataset {
    /// Slices a flat token stream into non-overlapping sequences of length `seq_len`
    /// grouped into mini-batches of size `batch_size`.
    pub fn from_tokens(tokens: Vec<u32>, seq_len: usize, batch_size: usize) -> DomainResult<Self> {
        if seq_len < 2 {
            return Err(DomainError::InvalidParameter {
                name: "seq_len",
                reason: "must be >= 2 for next-token prediction".into(),
            });
        }
        if batch_size == 0 {
            return Err(DomainError::InvalidParameter {
                name: "batch_size",
                reason: "must be >= 1".into(),
            });
        }

        let total_source_tokens = tokens.len();
        let seqs: Vec<Vec<u32>> = tokens
            .chunks_exact(seq_len)
            .map(|chunk| chunk.to_vec())
            .collect();
        let total_complete_seqs = seqs.len();
        let batches: Vec<Vec<Vec<u32>>> = seqs
            .chunks_exact(batch_size)
            .map(|group| group.to_vec())
            .collect();

        if batches.is_empty() {
            return Err(DomainError::InvalidInput(format!(
                "token stream length {total_source_tokens} is too short for batch_size={batch_size} * seq_len={seq_len}"
            )));
        }

        let used_seqs = batches.len() * batch_size;
        let dropped_sequences = total_complete_seqs - used_seqs;
        let dropped_tokens = total_source_tokens - (used_seqs * seq_len);

        Ok(Self {
            batches,
            cursor: 0,
            total_source_tokens,
            dropped_tokens,
            dropped_sequences,
        })
    }

    /// Tokenizes raw text via any `TokenizerPort` and partitions it into fixed mini-batches.
    pub fn from_text<T: TokenizerPort + ?Sized>(
        tokenizer: &T,
        text: &str,
        seq_len: usize,
        batch_size: usize,
    ) -> DomainResult<Self> {
        let tokens = tokenizer.encode(text)?;
        Self::from_tokens(tokens, seq_len, batch_size)
    }

    pub fn num_batches(&self) -> usize {
        self.batches.len()
    }

    pub fn total_source_tokens(&self) -> usize {
        self.total_source_tokens
    }

    /// Total source tokens excluded due to incomplete trailing sequences or trailing batch.
    pub fn dropped_tokens(&self) -> usize {
        self.dropped_tokens
    }

    /// Complete sequences excluded because they did not fill the final batch.
    pub fn dropped_sequences(&self) -> usize {
        self.dropped_sequences
    }
}

impl TokenDatasetPort for ChunkedTokenDataset {
    fn next_batch(&mut self) -> Option<Vec<Vec<u32>>> {
        let batch = self.batches.get(self.cursor)?.clone();
        self.cursor += 1;
        Some(batch)
    }

    fn reset(&mut self) {
        self.cursor = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::ByteTokenizer;

    #[test]
    fn chunked_dataset_slices_resets_and_reports_dropped_remainder() {
        let tok = ByteTokenizer::new();
        // 32 + 10 = 42 bytes; seq_len = 8 -> 5 complete seqs (+2 remainder bytes);
        // batch_size = 2 -> 2 batches (4 seqs = 32 tokens used), 1 dropped seq, 10 dropped tokens.
        let text = "0123456789abcdef0123456789abcdef0123456789";
        let mut ds = ChunkedTokenDataset::from_text(&tok, text, 8, 2).unwrap();
        assert_eq!(ds.num_batches(), 2);
        assert_eq!(ds.total_source_tokens(), 42);
        assert_eq!(ds.dropped_sequences(), 1);
        assert_eq!(ds.dropped_tokens(), 10);

        let b1 = ds.next_batch().unwrap();
        assert_eq!(b1.len(), 2);
        assert_eq!(b1[0].len(), 8);

        let b2 = ds.next_batch().unwrap();
        assert_eq!(b2.len(), 2);
        assert!(ds.next_batch().is_none());

        ds.reset();
        assert_eq!(ds.next_batch().unwrap(), b1);
    }
}

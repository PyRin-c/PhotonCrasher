use photon_domain::{
    AdamWConfig, CausalLmPort, DomainError, DomainResult, EvaluationReport, LossBreakdown,
    TokenDatasetPort, TrainableLmPort, TrainingRunReport,
};

use crate::usecases::language_model::{EvalLossUseCase, TrainStepUseCase};

/// Accumulator computing exact token-weighted corpus Perplexity (invariant to batch partitioning).
struct EvalAccumulator {
    num_batches: usize,
    num_tokens_evaluated: usize,
    num_sequences_evaluated: usize,
    weighted_token_loss_sum: f64,
    weighted_total_loss_sum: f64,
    weighted_rec_loss_sum: f64,
    rec_sequences_evaluated: usize,
}

impl EvalAccumulator {
    fn new() -> Self {
        Self {
            num_batches: 0,
            num_tokens_evaluated: 0,
            num_sequences_evaluated: 0,
            weighted_token_loss_sum: 0.0,
            weighted_total_loss_sum: 0.0,
            weighted_rec_loss_sum: 0.0,
            rec_sequences_evaluated: 0,
        }
    }

    fn record(&mut self, batch: &[Vec<u32>], loss: &LossBreakdown) {
        let batch_seqs = batch.len();
        let batch_tokens: usize = batch.iter().map(|s| s.len().saturating_sub(1)).sum();
        self.num_batches += 1;
        self.num_tokens_evaluated += batch_tokens;
        self.num_sequences_evaluated += batch_seqs;
        self.weighted_token_loss_sum += loss.token_loss * (batch_tokens as f64);
        self.weighted_total_loss_sum += loss.total_loss * (batch_tokens as f64);
        if let Some(r) = loss.recursive_loss {
            self.weighted_rec_loss_sum += r * (batch_seqs as f64);
            self.rec_sequences_evaluated += batch_seqs;
        }
    }

    fn finalize(
        self,
        architecture: photon_domain::ModelArchitectureKind,
    ) -> DomainResult<EvaluationReport> {
        if self.num_batches == 0 || self.num_tokens_evaluated == 0 {
            return Err(DomainError::InvalidInput(
                "evaluation dataset yielded zero batches".into(),
            ));
        }
        let tok_denom = self.num_tokens_evaluated as f64;
        let mean_token_loss = self.weighted_token_loss_sum / tok_denom;
        let mean_total_loss = self.weighted_total_loss_sum / tok_denom;
        let mean_recursive_loss = if self.rec_sequences_evaluated > 0 {
            Some(self.weighted_rec_loss_sum / (self.rec_sequences_evaluated as f64))
        } else {
            None
        };
        Ok(EvaluationReport {
            architecture,
            num_batches: self.num_batches,
            num_tokens_evaluated: self.num_tokens_evaluated,
            mean_total_loss,
            mean_token_loss,
            mean_recursive_loss,
            perplexity: mean_token_loss.exp(),
        })
    }
}

/// Use case: evaluates exact token-weighted corpus Perplexity (`exp(sum(n_b * loss_b) / sum(n_b))`).
pub struct EvaluatePerplexityUseCase;

impl EvaluatePerplexityUseCase {
    /// Streams batches sequentially without cloning the entire dataset into memory,
    /// checking `max_batches` BEFORE consuming the next batch.
    pub fn execute_dataset<M: CausalLmPort + ?Sized, D: TokenDatasetPort + ?Sized>(
        model: &M,
        dataset: &mut D,
        max_batches: Option<usize>,
    ) -> DomainResult<EvaluationReport> {
        let mut acc = EvalAccumulator::new();
        while max_batches.is_none_or(|limit| acc.num_batches < limit) {
            let Some(batch) = dataset.next_batch() else {
                break;
            };
            let loss = EvalLossUseCase::execute(model, &batch)?;
            acc.record(&batch, &loss);
        }
        acc.finalize(model.architecture_kind())
    }

    pub fn execute_batches<M: CausalLmPort + ?Sized>(
        model: &M,
        batches: &[Vec<Vec<u32>>],
    ) -> DomainResult<EvaluationReport> {
        let mut acc = EvalAccumulator::new();
        for batch in batches {
            let loss = EvalLossUseCase::execute(model, batch)?;
            acc.record(batch, &loss);
        }
        acc.finalize(model.architecture_kind())
    }
}

/// Use case: runs a multi-step training loop over a `TokenDatasetPort`, resetting epochs as needed.
pub struct TrainLoopUseCase;

impl TrainLoopUseCase {
    pub fn execute<M: TrainableLmPort + ?Sized, D: TokenDatasetPort + ?Sized>(
        model: &mut M,
        dataset: &mut D,
        optimizer_cfg: &AdamWConfig,
        num_steps: usize,
    ) -> DomainResult<TrainingRunReport> {
        optimizer_cfg.validate()?;
        if num_steps == 0 {
            return Err(DomainError::InvalidParameter {
                name: "num_steps",
                reason: "must be >= 1".into(),
            });
        }

        let mut step_losses: Vec<LossBreakdown> = Vec::with_capacity(num_steps);
        for _ in 0..num_steps {
            let batch = match dataset.next_batch() {
                Some(b) => b,
                None => {
                    dataset.reset();
                    dataset.next_batch().ok_or_else(|| {
                        DomainError::InvalidInput("training dataset yielded zero batches".into())
                    })?
                }
            };
            let loss = TrainStepUseCase::execute(model, &batch, optimizer_cfg)?;
            step_losses.push(loss);
        }

        Ok(TrainingRunReport {
            architecture: model.architecture_kind(),
            steps_executed: step_losses.len(),
            step_losses,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use photon_domain::{GenerationResult, ModelArchitectureKind, SamplingConfig};

    use super::*;

    struct DeterministicStubLm;

    impl CausalLmPort for DeterministicStubLm {
        fn architecture_kind(&self) -> ModelArchitectureKind {
            ModelArchitectureKind::Vanilla
        }
        fn vocab_size(&self) -> usize {
            32
        }
        fn eval_loss(&self, batch: &[Vec<u32>]) -> DomainResult<LossBreakdown> {
            // Assigns a distinct per-token loss determined by the token values so splitting
            // vs merging unequal batches tests exact token-weighting!
            let mut sum = 0.0_f64;
            let mut count = 0usize;
            for seq in batch {
                for &tok in &seq[1..] {
                    sum += f64::from(tok) * 0.1;
                    count += 1;
                }
            }
            let mean = sum / (count as f64);
            Ok(LossBreakdown {
                total_loss: mean,
                token_loss: mean,
                recursive_loss: None,
                recursive_loss_levels: vec![],
            })
        }
        fn generate(
            &self,
            _prompt: &[u32],
            _max_new: usize,
            _sampling: &SamplingConfig,
        ) -> DomainResult<GenerationResult> {
            unreachable!()
        }
        fn save_checkpoint(&self, _dir: &Path) -> DomainResult<()> {
            Ok(())
        }
        fn load_checkpoint(&mut self, _dir: &Path) -> DomainResult<()> {
            Ok(())
        }
    }

    #[test]
    fn perplexity_is_invariant_to_unequal_batch_partitioning() {
        let lm = DeterministicStubLm;
        let s1 = vec![0, 1, 2, 3]; // 3 target tokens
        let s2 = vec![0, 4, 5, 6]; // 3 target tokens
        let s3 = vec![0, 7, 8, 9]; // 3 target tokens

        // Partition A: batch of 2 + batch of 1
        let rep_a = EvaluatePerplexityUseCase::execute_batches(
            &lm,
            &[vec![s1.clone(), s2.clone()], vec![s3.clone()]],
        )
        .unwrap();
        // Partition B: single batch of 3
        let rep_b = EvaluatePerplexityUseCase::execute_batches(&lm, &[vec![s1, s2, s3]]).unwrap();

        assert_eq!(rep_a.num_tokens_evaluated, 9);
        assert_eq!(rep_b.num_tokens_evaluated, 9);
        assert!(
            (rep_a.perplexity - rep_b.perplexity).abs() < 1e-12,
            "PPL changed across batch split: a={}, b={}",
            rep_a.perplexity,
            rep_b.perplexity
        );
    }

    #[test]
    fn max_batches_zero_does_not_consume_dataset() {
        struct CountingDataset(usize);
        impl TokenDatasetPort for CountingDataset {
            fn next_batch(&mut self) -> Option<Vec<Vec<u32>>> {
                self.0 += 1;
                Some(vec![vec![1, 2, 3]])
            }
            fn reset(&mut self) {}
        }
        let lm = DeterministicStubLm;
        let mut ds = CountingDataset(0);
        let res = EvaluatePerplexityUseCase::execute_dataset(&lm, &mut ds, Some(0));
        assert!(res.is_err());
        assert_eq!(ds.0, 0, "max_batches=0 must not consume any batch");
    }
}

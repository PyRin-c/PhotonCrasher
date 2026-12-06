# PhotonCrasher Architecture Specification

本ドキュメントは、富士通らが発表した **PHOTON** (*Parallel Hierarchical Operation for TOp-down Networks*, `arXiv:2512.20687v2`) の論文実装および後続のアーキテクチャ改造実験におけるクリーンアーキテクチャ設計を定義します。

---

## 1. Design Goals & Principles

1. **言語横断の同一検証（Language-Agnostic Verification）**
   - モデル構造・学習・推論・トークナイザ抽象・KV/状態メモリ計測・TPMベンチマーク等のコアロジックをすべて Rust 側に集約します。
   - **Rust CLI (`photon-cli`) / Python (`photon-python`, PyO3+maturin) / C-ABI (`photon-ffi`)** の3系統を完全に薄いインターフェースアダプタとして並列配置し、同一設定・同一シード・同一チェックポイントに対して言語を問わず完全に同一の結果を検証できることを保証します。
2. **厳格なクリーンアーキテクチャ（Dependency Rule）**
   - 依存の方向は常に **外側から内側** への一方向のみとし、Cargo Workspace のクレート境界でコンパイル時に強制します。
3. **論文 Table 1 の完全再現基盤**
   - 共通の LLaMA Transformer ブロック基盤の上に **Vanilla Transformer (LLaMA)**、**Block Transformer**、**PHOTON** の3モデルを実装し、同一学習ループ・同一計測器で比較可能にします。
4. **改造フェーズ（Phase 2）を見据えた拡張ポート設計**
   - 論文実装から改造実験へ破壊的変更なく移行できるよう、5大拡張ポイントを最初からドメイン層のポート（Trait）として分離します。

---

## 2. Crate Layout & Dependency Graph

```text
crates/
├── photon-domain/           # [Domain] 純粋な値オブジェクト・不変条件・エラー・ポート(Trait)
│                            #   依存: serde, thiserror のみ（外部MLフレームワーク・FFI非依存）
├── photon-application/      # [Application] 学習・推論・評価・TPM計測・検査ユースケース
│                            #   依存: photon-domain のみ
├── photon-infrastructure/   # [Infrastructure] Candle (CPU/CUDA) バックエンド、共通LLaMAブロック、
│                            #   3モデル実装、safetensors I/O、Tokenizerアダプタ
│                            #   依存: photon-domain (+ candle-core, candle-nn, safetensors 等)
├── photon-cli/              # [Interface Adapter] Rust単体検証・学習・ベンチマークCLI
├── photon-python/           # [Interface Adapter] PyO3 + maturin Pythonバインディング (ハイブリッドAPI)
└── photon-ffi/              # [Interface Adapter] C-ABI (cdylib/staticlib) + Cヘッダ (photon_ffi.h)
```

```mermaid
flowchart TD
    CLI[photon-cli] --> APP[photon-application]
    CLI --> INFRA[photon-infrastructure]
    PY[photon-python] --> APP
    PY --> INFRA
    FFI[photon-ffi] --> APP
    FFI --> INFRA
    APP --> DOM[photon-domain]
    INFRA --> DOM
```

---

## 3. Five Core Extension Ports (Phase 2 Readiness)

Phase 2 のアーキテクチャ改造をプラグイン的に検証できるよう、`photon-domain` に以下の5軸の抽象を定義します。

| 拡張軸 | ドメイン抽象 / ポート | Phase 1 標準実装 | Phase 2 改造例 |
| --- | --- | --- | --- |
| **1. チャンキング境界** | `ChunkPartition` / `BoundaryPolicyPort` | `FixedChunkPolicy`（固定長 $C_l$） | エントロピー基準・学習可能境界（動的チャンキング） |
| **2. 圧縮・展開器** | `ContextChunkerPort` / `ContextConverterPort` | Concat / Linear / Conv1d | Cross-Attention / Pooling / Perceiver 型圧縮・展開 |
| **3. バックボーン & 状態** | `SequenceBackbonePort` / `StreamState` | LLaMA Decoder + KV-Cache (`memory_bytes()`) | GQA / MLA / Linear Attention / SSM (Mamba) 状態 |
| **4. 潜在更新 & 再帰損失** | `RecursiveLossPort` / `LatentUpdaterPort` | Cosine Distance / 決定論的 HierGen & RecGen | MSE / InfoNCE、確率的 `STEP`、残差・ハイブリッド更新 |
| **5. 多階層・非対称階層** | `Vec<HierarchyLevelConfig>` | $L=2$ 対称構成（Table 10–12） | $L \ge 3$ 多階層、レベル別 Encoder/Decoder 非対称層数・次元 |

---

## 4. Training, Inference, Precision & Reproducibility

### 4.1 学習モード（PHOTON）
- `TrainingDecodeMode::TeacherForced`: 論文標準の並列1パス学習（$[U_{g-1}^{(l)}; X_{I_g^{(l)}, <C_l}^{(l-1)}]$ にローカル因果マスクを適用）。
- `TrainingDecodeMode::AutoregressiveRollout`: 学習時にチャンク内を自己回帰展開し、RecGen 時の exposure bias を直接検証・抑制するモード。
- `recursive_loss_stop_grad_encoder: bool`: $\mathcal{L}_{\text{rec}}$ のエンコーダ側勾配遮断を切替可能（デフォルト `false` = 論文 Eq.1 準拠）。

### 4.2 計算バックエンド・精度（DType）
- **バックエンド**: `Candle`（デフォルト CPU、feature `cuda` で CUDA GPU 対応）。
- **精度 (`DTypeSpec`)**:
  - 学習・数式検証のデフォルト: **F32**（勾配検証・RecGen 等価性確認の精度優先）。
  - 推論・大規模 TPM ベンチマーク（600M〜1.2B）: **BF16** サポート（16GB 以上の VRAM を持つ GPU に 1.2B モデルを搭載可能）。

### 4.3 チェックポイント・再現性・言語横断 I/O
- **チェックポイント形式**: 単一世代 atomic 公開方式（`manifest.json` が不変世代ディレクトリ `generations/gen-<pid>-<ts>-<seq>/` 配下の `config.json` + `model.safetensors` を指す構成。単一 rename により並行保存・途中失敗でも世代混在を防止）。PHOTON チェックポイントの `config.json` は各階層の凍結済み境界規則 `boundary_modes`（固定長または動的 `BoundaryPolicyDescriptor` の `rule_id / version / config_fingerprint`）を必須メタデータとして記録し、通常の `from_checkpoint` / `load_checkpoint` は規則不一致および `boundary_modes` 欠落（由来未確認の旧形式）を重み代入前に拒否します。標準固定長で保存されたことが確認済みの旧形式チェックポイントは、明示的オプトイン入口 `from_legacy_fixed_checkpoint` / `load_legacy_fixed_checkpoint` で読込み、`save_checkpoint` で新形式へ移行します。Rust CLI / Python / C-ABI で完全共有。
- **再現性**: 明示的 `seed: u64` を初期化・サンプリングに伝播し、3系統アダプタ間の出力一致をテストで保証。
- **Python 環境**: `.python-version` を `3.13` に固定。高レベル API（学習・推論・TPM計測）に加え、中間潜在表現・重み I/O の観測 API を提供するハイブリッド構成。

---

## 5. Phase 1 Implementation Roadmap

1. **Step 1（基盤 & Vanilla Baseline）**
   - `photon-domain` 拡張ポート群 + `photon-cli` / `photon-ffi` / `photon-python` 3系統骨格
   - Candle バックエンド + 共通 LLaMA ブロック（RMSNorm, RoPE, SwiGLU, Causal Attention + `KvCache`）
   - **Vanilla Transformer (LLaMA)** の学習・KVキャッシュ付き推論・`safetensors` I/O・3系統パリティ検証
2. **Step 2（Block Transformer Baseline）**
   - `ContextChunker` / `ContextConverter` / ローカル有界デコーダを用いた **Block Transformer** 実装（学習・推論・比較）
3. **Step 3（PHOTON コア実装）**
   - 任意 $L$ 階層 Encoder / Decoder、`TeacherForced` & `AutoregressiveRollout` 学習、$\mathcal{L}_{\text{token}} + \alpha \mathcal{L}_{\text{rec}}$
   - **HierGen** & **RecGen** 推論、Theorem A.6（ボトルネック一致時の等価性）自動検証
4. **Step 4（Tokenizer・データパイプライン・TPM ベンチマーク）**
   - Rust `TokenizerPort` 実装、小型モデル（10M〜50M）での実学習＆PPL比較
   - CUDA GPU での 600M / 900M / 1.2B モデル PF(2048/128) & DE(128/2048) の実測 TPM ベンチマーク

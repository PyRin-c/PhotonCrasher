# PhotonCrasher

富士通らが公開した階層型自己回帰言語モデルアーキテクチャ **PHOTON** (*Parallel Hierarchical Operation for TOp-down Networks*, `arXiv:2512.20687`) の論文実装（Vanilla Transformer / Block Transformer / PHOTON の3モデル比較）およびアーキテクチャ改造・検証を行うリポジトリです。

コアロジックを **Rust（クリーンアーキテクチャ + Candle CPU/CUDA）** に集約し、**Rust CLI / Python (PyO3 + maturin) / C-ABI (`photon-ffi`)** の3系統アダプタから同一のユースケース・同一の再現性で検証できる構造になっています。詳細は [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) を参照してください。

## Architecture

依存関係は外側から内側への単方向（Dependency Rule）を Cargo Workspace のクレート境界で強制しています。

```text
crates/
├── photon-domain/           # [Domain] 3モデル設定・不変条件・Phase 2拡張ポート(Trait)
├── photon-application/      # [Application] 学習・推論・チェックポイント・検査ユースケース
├── photon-infrastructure/   # [Infrastructure] Candle (CPU/CUDA) バックエンド・LLaMA共通基盤・モデル実装
├── photon-cli/              # [Interface Adapter] Rust 単体検証・学習・推論 CLI
├── photon-python/           # [Interface Adapter] PyO3 + maturin Python バインディング
└── photon-ffi/              # [Interface Adapter] C-ABI (cdylib) + C ヘッダ (include/photon_ffi.h)

python/
└── photon_crasher/          # Python パッケージ（ラッパー・.pyi 型スタブ）
```

## Setup & Development

### Prerequisites

- Rust (`stable`, Edition 2024 / MSRV 1.88+)
- Python 3.13 (`.python-version` で固定)
- [uv](https://docs.astral.sh/uv/)
- （GPU利用時）CUDA Toolkit 12.8+

### Build & Test

```powershell
# 1. Python 3.13 開発環境の構築
uv sync --no-install-project

# 2. Rust CLI と C-ABI 共有ライブラリをビルド
cargo build -p photon-cli -p photon-ffi

# 3. PyO3 拡張モジュールをビルドして .venv に開発インストール
uv run --no-sync maturin develop

# 4. Rust ユニットテスト & 静的解析
cargo test --workspace --exclude photon-python
cargo clippy --workspace --exclude photon-python --all-targets -- -D warnings

# 5. Python テスト & 3系統（Rust CLI / Python / C-ABI）パリティテスト
uv run --no-sync pytest -v
uv run --no-sync ruff check .
```

## ライセンス・利用上の注意

本リポジトリのソースコードは [Apache License 2.0](LICENSE) のもとで公開しています（あわせて [NOTICE](NOTICE) もご確認ください）。

- 本リポジトリは、公開論文の記述をもとに研究・検証目的で独自に実装した**非公式実装**であり、富士通株式会社および論文著者らとは一切関係ありません。
- 本リポジトリのライセンスは本プロジェクト内で独自に記述したソースコードの権利にのみ適用され、富士通株式会社その他の**第三者が保有・出願する特許権その他の知的財産権を許諾・保証するものではありません**。
- 本リポジトリは研究・検証用途を想定しており、**本リポジトリのソースコードを用いた商用活動は非推奨**としています。商用利用・営利利用を検討される場合は、事前に権利者および PHOTON 論文の著者へ、権利関係や営利利用の可否をご自身で直接ご確認ください。

### 参考文献

- Yuma Ichikawa et al., *"PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation"*, [arXiv:2512.20687](https://arxiv.org/abs/2512.20687)

# Changelog

All notable changes to FineTuneX are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/).

---

## [0.3.1] — 2024-11-18

### Fixed
- `DataCollatorForCausalLM` now correctly handles batches of size 1
- CLI `eval` command now properly passes the config to `evaluate_checkpoint`
- Config `from_yaml` raises `FileNotFoundError` (not `KeyError`) on missing file

### Changed
- Bumped `trl` minimum to `0.8.0` for `SFTConfig` support
- `prepare_model_for_kbit_training` now always enables gradient checkpointing

---

## [0.3.0] — 2024-10-31

### Added
- **DoRA support** (`use_dora: true` in LoRA config) — Weight-decomposed LoRA for improved convergence
- **RSLoRA support** (`use_rslora: true`) — Rank-stabilized scaling
- **NEFTune** noise injection via `neftune_noise_alpha` in training args
- `finetunex export --format merged` CLI command to merge LoRA into base weights
- `scripts/merge_lora.py` standalone merge utility
- `DataConfig.max_samples` — limit training examples for quick debugging runs
- Support for **Qwen 2.5** and **Phi-4** model families

### Changed
- Config system migrated to **Pydantic v2** (`model_dump()` replaces `.dict()`)
- `group_by_length: true` is now the default (improves throughput ~15%)
- `optim` default changed to `paged_adamw_8bit` for QLoRA runs

### Fixed
- Flash Attention 2 is now gated behind `use_flash_attention_2: true` (not auto-detected, which caused silent failures on older CUDA versions)

---

## [0.2.2] — 2024-09-14

### Fixed
- Tokenizer padding side is now enforced to `right` (fixes shifted loss in some Mistral variants)
- `compute_perplexity` no longer crashes on empty loss list

---

## [0.2.0] — 2024-08-22

### Added
- **QLoRA** (4-bit NF4) support via `bitsandbytes`
- `finetunex eval` CLI command with perplexity reporting
- ROUGE and BLEU metric utilities in `finetunex.utils.metrics`
- W&B integration with full config logging
- `TrainingConfig.summary()` for quick config overview at training start

### Changed
- Dataset module rewritten to support instruction, conversation, and plain-text formats
- `SFTTrainer` now wraps TRL's `SFTTrainer` instead of raw HF `Trainer`

---

## [0.1.0] — 2024-07-01

### Added
- Initial release
- LoRA fine-tuning with PEFT
- Alpaca-format dataset support
- Basic CLI (`train` command)
- Pydantic config system
- GitHub Actions CI pipeline

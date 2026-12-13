# Contributing to Lipi

Thank you for your interest in contributing to **Lipi**!

## Ways to Contribute
- **Real-world evaluation samples:** Submit edge-case Romanized or code-mixed sentences (especially for Tier 2 languages or difficult pairs like Hindi/Urdu, Tamil/Malayalam, Bengali/Assamese, Punjabi/Sindhi, and Marathi/Konkani) under CC0-compatible licensing via the [Language Data issue template](.github/ISSUE_TEMPLATE/language_data.md).
- **SDK & CLI improvements:** Improve the Python (`packages/python`) or JavaScript/TypeScript (`packages/javascript`) SDKs, error handling, tests, or runnable `examples/`.
- **Benchmarks & examples:** Add reproducible evaluation baselines, adversarial test cases, or framework integration examples.

## Development Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/A35-777/lipi.git
   cd lipi
   ```

2. Set up and test the **Python SDK**:
   ```bash
   pip install -e ./packages/python[dev]
   pytest tests/python -v
   python -m lipi "yaar that meeting was so boring" --detailed
   ```

3. Build, typecheck, and test the **JavaScript / TypeScript SDK**:
   ```bash
   cd packages/javascript
   npm install
   npm run prepublishOnly
   ```
   > **Note:** If you edit `packages/javascript/src/`, copy the rebuilt `packages/javascript/dist/index.js` to `website/assets/lipi.js` so the browser playground stays in sync.

4. Reproducing benchmarks:
   Datasets under `data/` are gitignored; see [docs/benchmarks.md](docs/benchmarks.md#reproducibility) for dataset acquisition, split-building, and reproduction commands.

## Guidelines
- Never commit raw datasets, secrets, or proprietary/unlicensed corpora.
- Keep Python runtime dependencies to `numpy` only and JavaScript runtime dependencies at zero (`0`) so Lipi remains lightweight and browser-compatible.
- Every model improvement must be evaluated on `dev_next.jsonl` / `dev.jsonl` first; never tune hyperparameters against `test.jsonl` or `test_strict_ood.jsonl`.
- Keep changes focused and ensure `pytest tests/python` and `npm run prepublishOnly` pass before opening a PR.

# Contributing to Lipi

Thank you for your interest in contributing to **Lipi**!

## Ways to Contribute
- **Real-world evaluation samples:** Submit edge-case romanized or code-mixed sentences (especially for Tier 2 languages or difficult pairs like Hindi/Urdu, Tamil/Malayalam, Bengali/Assamese, and Punjabi/Sindhi) under CC0-compatible licensing.
- **Bug fixes & SDK improvements:** Improve the Python (`packages/python`) or JavaScript/TypeScript (`packages/javascript`) SDKs.
- **Benchmarks:** Add reproducible benchmark baselines or adversarial test suites.

## Development Setup
1. Clone the repository:
   ```bash
   git clone https://github.com/A35-777/lipi.git
   cd lipi
   ```
2. Run Python tests:
   ```bash
   pytest tests/python
   ```
3. Run JavaScript/TypeScript SDK tests:
   ```bash
   cd packages/javascript
   npm test
   ```

## Guidelines
- Never commit raw datasets or proprietary/unlicensed corpora.
- Every model improvement must be evaluated on the held-out dev split first; never tune hyperparameters against `test.jsonl`.
- Keep runtime dependencies minimal so Lipi stays fast, tiny, and browser-compatible.

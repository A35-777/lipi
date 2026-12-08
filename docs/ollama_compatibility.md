# Ollama Compatibility Note

**Lipi is not a generative LLM** — it is a specialized, sub-millisecond `int8`-quantized language identification classifier (`SubwordMLP` + `FNV-1a` TF-IDF Linear + Unicode Script Router).

Because Ollama serves autoregressive transformer models packaged in GGUF format for token-by-token generation, Lipi is intentionally **not** packaged as an Ollama GGUF model (forcing a classifier into an LLM runtime would add gigabytes of runtime overhead and orders of magnitude of latency).

## Recommended Integration with Ollama

Lipi works cleanly as an ultra-fast **pre-processor / router** before calling Ollama:

```python
import ollama
from lipi import Lipi

detector = Lipi.load()
user_msg = "kal school mein bahut maza aaya"
lid = detector.detect(user_msg)

# Route prompt or select system instructions based on detected language & script
system_hint = f"The user wrote in {lid.language_name} ({lid.writing_style}). Reply naturally."
resp = ollama.chat(
    model="llama3.2",
    messages=[
        {"role": "system", "content": system_hint},
        {"role": "user", "content": user_msg},
    ],
)
print(resp["message"]["content"])
```

# GPU Memory infographic
Schematics provided by Mr. Dehmolaee and explained during the webinar, recording can be found at https://www.youtube.com/@SmartEraCommunity


# LLM GPU Memory Calculator

A dependency-free Python tool that estimates how much GPU memory an LLM needs for inference, and shows where every gigabyte goes.

## Why use it

For new LLM developers, it makes hidden serving costs visible. Change one setting and watch the numbers move:

- **Weights**: parameters × bits per weight (try `--weights 4bit`)
- **KV cache**: grows with context length and concurrent requests; shrinks with FP8 KV, sliding-window layers, or prefix sharing
- **Workspace**: activations, attention scores, logits
- **Runtime overhead**: CUDA context and buffers
- **Multi-GPU**: how tensor parallelism shards (or replicates) KV heads

Typical questions: Will this model fit on a 24 GB card? What is the longest context I can serve? How much does quantization save?

## Quick start

```bash
python llm_memory_calc.py --ui          # interactive browser interface
python llm_memory_calc.py --list        # registered models
python llm_memory_calc.py -m llama-3-8b --weights 4bit --vram 24 --tokens 32k
python llm_memory_calc.py -m gemma-4-31b-it --kv fp8 --sweep
```

## Adding a model

Open the `MODEL REGISTRY` section and add a line. Every value comes from the model's `config.json`:

```python
register("my-model", plain_model("My Model 7B", params_b=7.2, layers=32,
         kv_heads=8, head_dim=128, query_heads=32, hidden=4096,
         ffn=14336, vocab=128000))
```

Hybrid sliding-window models (Gemma-style) need a full `ModelSpec`; see the Gemma entries. You can also import a config directly:

```bash
python llm_memory_calc.py --from-config config.json --params-b 12
```

## Caveats

Results are estimates, not measurements. Always compare against your inference engine's startup log.

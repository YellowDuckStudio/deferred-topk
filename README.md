# Deferred top-50 verification for Gemma 3 270M

[Paper](paper.pdf) · [Decoder](src/gemma.py) · [Measurements](results/timings.csv) · [Results checker](compare.py) · [Reproduction](reproduction/)

A batch-one decoder for Apple silicon. It returns generated text, token IDs and the 50 highest FP32 scores at every output position. The index proposes tokens while the transformer advances. The verifier checks up to 64 positions together, reusing the vocabulary matrix. If verification changes a sampled token, the decoder recomputes the dependent suffix.

![On one Apple M1 Ultra, deferred verification improved throughput by 37.25% over full projection and 9.36% over the fastest immediate selector.](results/throughput.png)

## Check the paper's results

From the repository root, Python 3.11 and NumPy are sufficient for the offline check. No model or GPU is required.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==1.26.4
python compare.py
```

The checker validates the two CSV files and reconstructs the randomized schedules, trace comparisons, rates and paired bootstrap intervals. It checks the saved measurements without rerunning inference.

| Study | Prompts | Comparison | Deferred throughput |
|---|---:|---|---:|
| `dense` | 872 | Same GPU, all 262,144 rows scored at every step | **+37.25%** |
| `controls` | 872 | Fastest of four optimized immediate selectors | **+9.36%** |
| `stock` | 180 | Fastest external configuration tested, llama.cpp Q4_0 CPU | **1.94×** |
| `stock` | 180 | MLX LM affine four-bit GPU | **4.02×** |

The first two rows come from separate experiments on one M1 Ultra. Every top-50 ID and score bit matched the dense FP32 CPU reference, covering 1,605,200 ranked pairs per method per pass. The library comparisons include device, precision and sampler differences. They measure speed only. The [paper](paper.pdf) reports the complete comparison, including identical-score CPU runs.

## Run the decoder

Use native arm64 Python 3.11, macOS 15 or later, Xcode Command Line Tools and a compatible Apple GPU. The tested setup was an M1 Ultra with macOS 27.2. Obtain the [Gemma 3 270M base checkpoint](https://huggingface.co/google/gemma-3-270m/tree/9b0cfec892e2bc2afd938c98eabe4e4a7b1e0ca1) under its terms. Set `MODEL` to the directory containing `model.safetensors` and `tokenizer.json` from that revision.

```sh
python -m pip install tokenizers==0.23.2
export MODEL="/path/to/gemma-3-270m"
python src/gemma.py --model "$MODEL" --check
python src/gemma.py --model "$MODEL" --tokens 32 --seed 42 "The first step in a proof is"
```

The first command that loads the model compiles the native code locally and builds the draft index. The check verifies a saved CPU reference digest and compares the two GPU paths. Reuse a decoder instance to avoid repeated setup.

```python
import os
from src.gemma import Decoder

with Decoder(os.environ["MODEL"]) as model:
    result = model.generate("A prime number is", seed=42, limit=24)
    print(result.text)
    print(result.ids[0, :5], result.scores[0, :5])
```

Inputs may contain up to 128 tokens including the beginning token. The maximum output length is 128. Sampling uses top 50 at temperature one. Pass `dense=True` to score the full vocabulary at each step. The decoder returns complete responses and may delay the first verified token.

## Scope

The paper's benchmarks were measured with the research build in [reproduction/](reproduction/). It holds every comparison method, the scripts that rebuild the calibration statistics, the benchmark harnesses and the paper's LaTeX source. The decoder in [src/](src/) is a smaller implementation that loads the model directly and includes the deferred and full-projection paths. [Calibration statistics](src/calibration.npz) contain the upper triangle of the normalized state second moment and aggregate top-100 frequencies from 28,593 fitting states. [Index construction](src/index.py) rebuilds the four-bit tables locally. Model weights, prompts and individual fitting states are excluded.

This decoder retries a failed verification on the full GPU path. It raises an error if that path fails. The research build uses CPU recovery. Both paths here matched the saved reference digests on all 872 prompts without recovery. To rebuild the statistics, rerun the four immediate controls or benchmark the external libraries, follow the [reproduction instructions](reproduction/README.md).

The [native host](src/decoder.mm) runs the [transformer](src/transformer.metal), [draft](src/draft.metal) and [verification](src/check.metal) kernels. The [ggml notice](LLAMA-LICENSE.txt) applies to the reference-derived routines.

## License

The code and measurements are released under the [MIT License](LICENSE). The paper and its LaTeX source are © 2026 Yellow Duck Studio, all rights reserved.

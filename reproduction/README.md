# Deferred top-50 verification for Gemma 3 270M

[Five-page paper](../paper.pdf) · [LaTeX source](paper/main.tex) · [Implementation](study/decoder.py) · [Measurements](results/) · [Results checker](compare.py)

**37.25% higher throughput than full vocabulary scoring on the same GPU.** On one Apple M1 Ultra, deferred verification raised batch-one throughput from **686.82 to 942.65 output tokens/s**. Against the fastest of four optimized immediate selectors, the gain was **9.36%**. Every returned top-50 token ID and FP32 score matched the dense llama.cpp CPU reference bit for bit in both experiments.

![Paired throughput on 872 Gemma prompts. Full projection 686.82 versus deferred 942.65 tokens per second. Best immediate 862.19 versus deferred 942.86.](paper/throughput.png)

Each pair comes from its own interleaved experiment on the same 872 prompts. Rates include the complete request, from tokenization through text decoding. The implementation is meant for applications that can wait for a complete response and need the ranked scores. Deferral may delay the first verified token.

## What changes

Gemma's vocabulary matrix is 320 MiB. Reading it once per token is expensive. At each step, the decoder runs all 18 transformer layers. A four-bit index selects 2,048 rows and the decoder scores them with the original weights to propose a token. It retains the state and a lower bound on the 50th score. A single matrix operation checks the vocabulary for up to 64 positions together. Surviving rows are scored again with the original weights. If a corrected distribution changes a token, only the dependent suffix needs to run again. The decoder can replay the request on the CPU when a guard fails.

## Reproduce the numbers offline

From this directory, use Python 3.11 and NumPy 1.26.4. No model, GPU or network access is needed once NumPy is installed.

```sh
python3.11 -B compare.py
python3.11 -B algorithm.py
```

The first command checks the packaged files, run order and recorded digests, then recomputes the three comparisons and their confidence intervals. The second demonstrates the exclusion rule, a boundary tie and suffix correction on synthetic data. The native benchmark below regenerates outputs with the model.

## Full projection and optimized screening

The [full-projection experiment](results/dense.csv) changes vocabulary scoring while keeping the transformer, weights, token draws, Metal queue and ranked output format fixed. G computes all 262,144 scores on the GPU at every step. P screens rows and verifies the top 50 before continuing. D verifies a block of positions at once.

| ID | Method | Elapsed time for 64,208 output tokens | Output tokens/s | D throughput gain (95% interval) |
|:---|:---|---:|---:|---:|
| G | Full vocabulary projection | 93.486 s | 686.82 | 37.25% (36.13–38.14%) |
| P | Immediate, exponent ⅔ | 74.516 s | 861.67 | 9.40% (8.49–10.11%) |
| D | **Deferred verification** | **68.115 s** | **942.65** | — |

D saved **25.37 seconds**, or **27.14% of elapsed time**, relative to G. Throughput gains over G were 37.06%, 37.17% and 37.54% on workloads capped at 24, 32 and 128 output tokens respectively. All 5,232 request traces matched the reference.

### Strongest optimized control

The [five-method experiment](results/timings.csv) compares D against both immediate indexes with and without lookahead. Each benchmark times D independently. The primary estimate of **9.36%** uses the fastest aggregate control from this experiment.

| ID | Method | µs per output token | Output tokens/s | Deferred throughput gain |
|:---|:---|---:|---:|---:|
| B | Balanced (½) | 1,165.19 | 858.23 | 9.86% |
| P | Two-thirds (⅔) | 1,159.83 | 862.19 | 9.36% |
| BP | Balanced with lookahead | 1,168.09 | 856.10 | 10.14% |
| PP | Two-thirds with lookahead | 1,160.80 | 861.47 | 9.45% |
| D | **Deferred verification** | **1,060.60** | **942.86** | — |

Both immediate indexes use a 448-coordinate first bound, a 192-coordinate refinement and fitted error metrics. The fractions denote the coding exponents. Each runs with and without two-position lookahead. All five methods share transformer optimizations, weight layout, Metal queue and host sampling. The four speed controls are local implementations. The dense CPU build of [llama.cpp](https://github.com/ggml-org/llama.cpp/commit/ce045362e1b7d8ee0302c3f39da47a4e481c9e09) provides the numerical reference.

- **Coverage.** Two passes over 872 distinct prompts produced 32,104 output positions and 1,605,200 ranked ID and score pairs per method per pass. All 8,720 request traces matched the reference. Each trace hashes ordered int32 IDs and FP32 logits, the generated token sequence and the decoded text separately.
- **Timing.** For 64,208 returned tokens, P took 74.470523 seconds and D took 68.098951 seconds. Their ratio gives 9.36% higher throughput, equivalent to 8.56% less elapsed time. Timing includes tokenization, prompt processing, generation, sampling, verification, retries and text decoding. It excludes model loading, compilation, fitting and hashing.
- **Uncertainty.** The 95% paired bootstrap interval is 8.40% to 10.04%. Each of 20,000 resamples keeps both passes of a prompt together, stratifies by cohort and workload, and selects the fastest aggregate control again.
- **Corrections.** D corrected 17 provisional continuations per pass and discarded 352 dependent positions. All this work was timed. No request needed full CPU recovery.
- **Scope.** The prompt set informed development. These measurements apply to complete responses on one device. The method may delay the first verified token. The paper gives the arithmetic assumptions behind the screening guard. Bitwise equality was checked on the reported workloads.

## Standard library comparisons

A [separate run](results/stock.csv) compares six library configurations and the two GPU paths on 180 conversation prompts. Every configuration received the same input token IDs, seeds, end-token rule and output limits. We ran one request at a time, shuffled prompt order and reversed the engine order per prompt on pass two. Ratios divide D's throughput by the throughput in each row. Score matches count entire top-50 traces equal to the FP32 CPU reference across 360 requests per row.

| ID | Configuration | Device | Output tokens | Tokens/s | D ratio | Score matches |
|:---|:---|:---|---:|---:|---:|---:|
| F | llama.cpp FP32 | CPU | 15,920 | 78.63 | 9.26× | 360/360 |
| L | llama.cpp FP16 | GPU | 16,032 | 250.04 | 2.91× | 0/360 |
| Q | llama.cpp Q4_0 | CPU | 15,984 | 376.21 | 1.94× | 0/360 |
| L4 | llama.cpp Q4_0 | GPU | 15,996 | 281.43 | 2.59× | 0/360 |
| M | MLX LM BF16 | GPU | 15,966 | 166.14 | 4.38× | Not captured |
| M4 | MLX LM affine 4-bit | GPU | 15,728 | 180.97 | 4.02× | Not captured |
| G | Full projection | GPU | 15,920 | 575.79 | 1.26× | 360/360 |
| D | **Deferred verification** | GPU | 15,920 | 728.17 | 1.00× | 360/360 |

The GPU decoder reached **9.26× the throughput of the FP32 CPU reference** with all 360 score traces identical. This comparison changes both the device and the implementation.

The fastest external configuration tested was Q4_0 on CPU. D delivered **1.94×** its throughput (paired 95% interval 1.86–2.01×). On the 170 prompts that reached their output limit on every engine in both passes, the ratio was **1.95×**. The ratio to four-bit MLX LM was **4.02×** over all requests. These comparisons include differences in device placement, execution and sampling. Use the 872-prompt experiments above to estimate the benefit of changing the vocabulary stage.

- **Scoring.** F, G and D matched every reference digest. A zero means that no complete ranked trace matched. It says nothing about the fraction of individual logits that agree. The [MLX LM generation loop](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/generate.py) used [native top-50 sampling](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/sample_utils.py). Its rows record sampled IDs and decoded text digests without capturing raw logits. Precision and random-number generators differ, so output lengths can differ. Throughput uses each engine's actual emitted tokens.
- **Settings.** All models used batch one, temperature one, a beginning token of 2, an end token of 1, and a limit of 24 or 128 tokens. The unmodified llama.cpp inference library used the common host sampler, flash attention and FP16 KV storage. F used 4 decode and 4 prefill threads. Q used 6 and 10. Both llama.cpp Metal configurations used 4 and 4 with layer offload enabled. The pinned llama.cpp build lacked a working BF16 Metal kernel on this Mac, so its unquantized Metal row uses FP16. Both Q4_0 runs used pure quantization. MLX LM 0.32.2 with MLX 0.32.5 used BF16 and affine four-bit weights (group size 64).
- **Timing.** The harness excludes model loading, warmup and interprocess communication. It includes prompt encoding, generation, sampling, device completion and text decoding. Absolute rates vary across workloads and sessions. Compare rows within a table.

## Run on Apple silicon

The measured system used an Apple M1 Ultra, 128 GiB unified memory, macOS 27.2 and native arm64 Python 3.11.4. Install the Xcode Command Line Tools, Git, CMake and Ninja. Obtain access to the [Gemma 3 270M base checkpoint](https://huggingface.co/google/gemma-3-270m) and authenticate with Hugging Face locally if required. The Metal implementation checks its threadgroup and matrix layout requirements at startup.

Run the following commands from this directory in one shell. The build uses a separate working directory for weights, datasets, indexes, libraries and fresh measurements.

```sh
export WORK="$(mktemp -d /tmp/deferred-topk.XXXXXXXX)"
export LLAMA="$WORK/llama.cpp"
git clone https://github.com/ggml-org/llama.cpp.git "$LLAMA"
git -C "$LLAMA" checkout --detach ce045362e1b7d8ee0302c3f39da47a4e481c9e09
python3.11 -m venv "$WORK/venv"
export PY="$WORK/venv/bin/python"
"$PY" -m pip install -r engine/requirements.txt
sh run.sh prepare
sh run.sh demo
```

The demo uses 24 output tokens and seed 42. The ordered score trace on the measured build has SHA-256 `d73c6fc1e0f436b305700bc06dd3303189fe5c3bfb59b982ac4d7f97466ed17a`.

```sh
sh run.sh check
sh run.sh reference
sh run.sh benchmark
sh run.sh dense
```

The check command exercises all six local paths and forces dense CPU recovery once per cohort. The optional reference command rebuilds the [CPU digests](results/sample/reference.csv). The benchmark and dense commands reproduce the five-method and three-method experiments respectively. Each stops on a score or trajectory mismatch, writes a fresh directory under `WORK` and runs the checker. Timing and numerical behavior can vary with hardware and compiler.

### Optional library comparison

After preparation, create a separate environment so MLX dependencies do not change the reference environment. The stock command builds the pinned Metal library, converts FP16 and pure Q4_0 weights, then runs the eight configurations sequentially.

```sh
python3.11 -m venv "$WORK/mlx-venv"
export MLXPY="$WORK/mlx-venv/bin/python"
"$MLXPY" -m pip install -r engine/requirements-mlx.txt
sh run.sh stock
```

To inspect just one archived experiment, use `python3.11 -B compare.py --study dense`, `--study controls` or `--study stock`. Append a path to a new timings CSV to check a fresh run.

## Use the decoder

After preparation, set the generated paths in the same shell.

```sh
export YDS_BASE="$WORK/engine" YDS_DATA="$WORK/data"
"$PY" -B study/decoder.py "The first step in a proof is" --tokens 32 --seed 42
```

For Python, run from this directory with the prepared interpreter.

```python
import sys
sys.path.insert(0, "study")
from decoder import Decoder

with Decoder() as decoder:
    stats, text = decoder.generate("A prime number is", seed=42, limit=24)
    print(text)
    print(stats["sha"])
```

Use one caller per instance. The limits are 128 input tokens including the beginning token and 128 generated tokens. Sampling uses top 50 at temperature one. The draft index occupies 62.13 MiB. The scaled verifier matrix uses another 320 MiB. These figures exclude the model, immediate index and runtime buffers.

## Implementation and paper

| Path | Role |
|:---|:---|
| [study/build_draft.py](study/build_draft.py) | Fit the projection, quantize rows and prepare lookahead data |
| [engine/src/draft.metal](engine/src/draft.metal) | Propose a token and obtain a lower bound on the 50th score |
| [engine/src/check.metal](engine/src/check.metal) | Screen the entire vocabulary and rescore surviving rows |
| [study/series.py](study/series.py) | Verify draws and recompute invalid suffixes |
| [study/bench_series.py](study/bench_series.py) | Run either shared-decoder comparison |
| [study/bench_stock.py](study/bench_stock.py) | Run the 180-prompt library comparison |
| [results/](results/) | Input identifiers, reference digests and per-request timings |

Build the paper from [paper/](paper/) with `tectonic main.tex` or two passes of `pdflatex main.tex`. The source includes the bibliography and vector figure. The repository distributes no model weights, evaluation prompt text, generated responses or compiled binaries. The upstream llama.cpp notice is in [engine/LLAMA-LICENSE.txt](engine/LLAMA-LICENSE.txt).


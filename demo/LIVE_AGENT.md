# Benchmark website

The Streamlit website has one purpose: compare the fine-tuned Qwen3.5-0.8B model with optional
cloud and larger-model baselines.

It keeps two evaluation populations separate:

- **Live application benchmark:** runs the local checkpoint on up to 24 held-out calendar, task,
  expense, contact, and cloud-routing questions. Selected Qwen3.5 2B/4B/9B models can then run
  sequentially on the same questions, and a capped sample can optionally be sent to OpenRouter.
- **Recorded research comparison:** displays committed BFCL accuracy plus same-hardware latency,
  throughput, and peak-memory measurements for the 0.8B fine-tune and untuned Qwen3.5 2B, 4B, and
  9B baselines. Selecting these models does not load or run them.

Keeping the sections separate avoids comparing accuracy from the 24-question application set with
accuracy from the full BFCL evaluation.

## Run it

From the repository root on the GPU machine:

```bash
cd /p/constraindiffusion/cs6501-tool-selection

export PYTHONNOUSERSITE=1
export HF_HOME=/p/constraindiffusion/hf_cache/toolsel
export TOOLSEL_MODEL_PATH="$PWD/checkpoints/v12-r16-e2/merged"

# Optional: enables the paid OpenRouter choice.
source ~/.openrouter_env
export OPENROUTER_MODEL="openai/gpt-4.1-mini"

CUDA_VISIBLE_DEVICES=1 \
  /p/constraindiffusion/conda_envs/toolsel/bin/streamlit \
  run demo/live_agent_app.py \
  --server.address 127.0.0.1 \
  --server.port 8501 \
  --server.headless true \
  --browser.gatherUsageStats false
```

From your laptop, forward the port:

```bash
ssh -L 8501:localhost:8501 USER@GPU-HOST
```

Then open `http://localhost:8501`.

## Website controls

The sidebar contains:

- **Merged local checkpoint:** normally `checkpoints/v12-r16-e2/merged`.
- **Compare against:** any combination of OpenRouter cloud, Qwen3.5-2B, Qwen3.5-4B, and
  Qwen3.5-9B.
- **Larger-model execution:** either run every selected Qwen model live and sequentially, or show
  only its recorded project results.
- **OpenRouter model:** shown only when the cloud comparison is selected.

The recorded Qwen comparison is immediate because it reads committed JSON files. Live sequential
mode uses the same Hugging Face backend, prompts, decoding, questions, and visible GPU for all four
model sizes. Each checkpoint is unloaded and the CUDA cache is released before the next one loads.
The first complete run may download roughly 30 GB of model weights into `HF_HOME`. The 9B bf16
run requires about 19 GB of GPU memory, so use a 24 GB or larger GPU slice.

OpenRouter is separate: it makes live paid calls and therefore requires the environment key, an
explicit per-run confirmation, a hard call cap, a response-token cap, and a reported-cost stop.

## What is measured

The recorded larger-model section reports:

- BFCL Multiple/Live Multiple mean accuracy;
- macro accuracy over the nine transfer categories;
- median and P90 single-request latency;
- throughput in requests per second;
- peak inference GPU memory.

The live application run reports:

- strict task, route, tool-selection, and argument accuracy;
- median and P90 warm latency;
- sequential throughput, model load time, and peak allocated GPU memory for every live local model;
- OpenRouter cost when selected;
- local-only, always-cloud, and local-first cascade results.

Model loading and one warm-up request are reported separately. New website reports are saved under
`results/demo_benchmark_web_*.json`.

The live 9B comparison uses bf16 through the same Transformers backend as the other live models.
This differs from the older recorded 9B latency result, which used vLLM FP8; the website labels the
two sections separately.

## CLI benchmark

The application benchmark remains available without Streamlit:

```bash
source ~/.openrouter_env
python -m toolsel.demo_benchmark \
  --model checkpoints/v12-r16-e2/merged \
  --cloud \
  --max-cloud-calls 10 \
  --max-cloud-cost-usd 0.05 \
  --out results/demo_benchmark_v12.json
```

Omit `--cloud` for a local-only run. CUDA is required by default; `--allow-cpu` permits a
deliberately slow CPU measurement.

## Data provenance and safety

The personal evaluation set was authored after model training and BFCL evaluation. The exact-string
overlap check scanned V1/V2 train and validation plus BFCL v4 question files: 46 identifiers over
45.8 MB, with zero matches. Re-run it with:

```bash
python scripts/check_demo_leakage.py --out demo/data/decontamination_report.json
```

The local model only receives allowlisted tool schemas. OpenRouter receives the benchmark question
and the same tool schemas; it never receives repository files or API keys.

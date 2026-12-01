# Live local-agent website

This is the practical proof of concept: the fine-tuned Qwen3.5-0.8B model runs locally and routes
ordinary personal-assistant questions into calendar, task, expense, and contact tools. If it emits
no valid tool call, the website can send the original question to a larger model through
OpenRouter. The routing trace, arguments, result, and latency are visible in the UI. A secondary
research mode retains the experiment-result tools.

This is deliberately a Python/Streamlit demo, not WebLLM: it reuses the exact Hugging Face model,
chat template, and parser used by the experiments, so it is the shortest path to a credible live
demo. A later browser-only version would require converting and validating the model for WebGPU.

## Run it

From the repository root:

```bash
source activate /home/ntr2rm/envs/toolsel
pip install -r demo/requirements.txt

export TOOLSEL_MODEL_PATH="$PWD/checkpoints/v12-r16-e2/merged"

# Optional: unsupported questions use cloud fallback when this is set.
source ~/.openrouter_env
export OPENROUTER_MODEL="openai/gpt-4.1-mini"

streamlit run demo/live_agent_app.py \
  --server.address 127.0.0.1 \
  --server.corsAllowedOrigins https://ood.hpc.virginia.edu \
  --browser.gatherUsageStats false
```

Open `http://localhost:8501`. The first question takes longer because the local checkpoint is loaded
then; later questions reuse it.

If the app runs on a remote GPU machine, forward the port from your laptop:

```bash
ssh -L 8501:localhost:8501 USER@GPU-HOST
```

Then run the same `streamlit` command on that machine and open `http://localhost:8501` locally.

The cloud portion is optional. Without `OPENROUTER_API_KEY`, local tool questions work normally
and unsupported questions clearly report that fallback is disabled.

## Good demo questions

Personal assistant mode:

- What meetings do I have tomorrow?
- How much did I spend on dining in November 2026?
- Add prepare the live demo to my high-priority tasks, due Friday.
- What is Dr. Maya Rivera's email?
- Draft a polite two-sentence email asking to reschedule a meeting. (cloud fallback)

Research results mode:

- `What BFCL score did xLAM-5K achieve?`
- `Compare v1-r16-e2 and v12-r16-e2.`
- `Where does the project discuss xLAM decontamination?`
- `Explain LoRA to a beginner in two sentences.` (cloud fallback)

## Controlled local-versus-cloud benchmark

Select Benchmark results in the website, choose the local question count and paid cloud-call cap,
confirm CPU time and any cloud spending, then click Run benchmark now. Progress and results remain
on the same page, and the report is saved under results/.

Use Reset / start over to hide the previous report, clear the cached model so cold loading is
measured again, and restore default controls. The saved JSON reports are never deleted.

The CLI below remains available for reproducible batch runs from a GPU node. It evaluates all 24
held-out questions locally, sends an evenly spaced sample of at most 10 questions to OpenRouter,
and produces the same website-compatible report:

    source ~/.openrouter_env
    python -m toolsel.demo_benchmark \
      --model checkpoints/v12-r16-e2/merged \
      --cloud \
      --max-cloud-calls 10 \
      --max-cloud-cost-usd 0.05 \
      --out results/demo_benchmark_v12.json

Cloud use is opt-in. The call cap is hard and each response is limited to 256 output tokens. The
reported-cost cap stops later calls after the accumulated provider-reported cost reaches the cap;
it cannot prevent one individual request from crossing the remaining amount. Start with
--max-cloud-calls 2 if the account balance is very small.

The report compares local-only, always-cloud, and local-first cascade task success, median/P90
latency, cloud calls, and API cost. Model-loading time is reported separately from warm request
latency, and one warm-up generation is excluded from the measured questions. Local API cost is
zero, but the recorded hardware still has compute and electricity cost. On cloud-fallback
questions, correctness means choosing no local tool; the benchmark does not grade prose quality.

## Held-out application data

The personal workspace was authored after model training and BFCL evaluation and is never used by
the training or evaluation pipelines. The exact-string overlap check scanned V1/V2 train and
validation plus BFCL v4 question files: 46 identifiers over 45.8 MB, with zero matches. The saved
report is in demo/data/decontamination_report.json. Re-run it with:

    python scripts/check_demo_leakage.py --out demo/data/decontamination_report.json

## Safety boundary

The model never gets a shell, Python execution, or arbitrary file access. It can only request the
schemas selected in the website. Every request is parsed, schema-validated, and bounded before
execution. Task additions change only Streamlit session memory. Repository search in research mode
only reads selected text formats and skips data, checkpoints, hidden paths, and large files. Cloud
fallback receives the user's question, not local file contents.

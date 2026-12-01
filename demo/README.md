# Demos

For the benchmark-only Streamlit website—sequential live 0.8B/2B/4B/9B evaluation, optional
OpenRouter calls, and recorded BFCL comparisons—see
[`LIVE_AGENT.md`](LIVE_AGENT.md).

## Recorded BFCL page

`toolsel-demo.html` is self-contained (open it in a browser, no server). Published at
https://claude.ai/artifact/8J8hJu76sYAR9cS98XL4m9 (private).

It replays recorded outputs: answers are the models' real BFCL predictions from `results/`,
timing is each model's median latency from `results/eff_vllm_*.json`. Nothing runs live.

Rebuild after new runs: `python scripts/build_demo.py` (needs `data/bfcl/` with all categories,
from `scripts/get_bfcl.sh`). Featured questions: `demo/featured.json`; layout: `demo/template.html`.

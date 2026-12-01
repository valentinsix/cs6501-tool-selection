import json
from pathlib import Path

from toolsel.demo_agent import DemoAgent, compare_runs, get_run_metrics, search_project_files


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _repo(tmp_path: Path) -> Path:
    _write(tmp_path / "results/bfcl_run-a.json", {"mean_accuracy": 0.8, "categories": {}})
    _write(tmp_path / "results/bfcl_run-b.json", {"mean_accuracy": 0.85, "categories": {}})
    _write(tmp_path / "results/v1val_run-a.json", {"overall": {"exact": 0.9}})
    _write(tmp_path / "results/v1val_run-b.json", {"overall": {"exact": 0.95}})
    return tmp_path


def test_metrics_and_comparison_are_compact(tmp_path):
    repo = _repo(tmp_path)
    metrics = get_run_metrics(repo, "run-a")
    assert metrics["bfcl_main"]["mean_accuracy"] == 0.8
    comparison = compare_runs(repo, "run-a", "run-b")
    main = next(row for row in comparison["comparison"] if row["metric"] == "BFCL main")
    assert round(main["delta_b_minus_a"], 2) == 0.05


def test_search_is_bounded_to_project_text(tmp_path):
    repo = _repo(tmp_path)
    (repo / "docs").mkdir()
    (repo / "docs/notes.md").write_text("xLAM decontamination uses a held-out benchmark.\n", encoding="utf-8")
    (repo / "data").mkdir()
    (repo / "data/private.md").write_text("xLAM decontamination secret\n", encoding="utf-8")
    result = search_project_files(repo, "xLAM decontamination")
    assert [row["path"] for row in result["matches"]] == ["docs/notes.md"]


class FakeLocal:
    def __init__(self, output):
        self.output = output

    def generate(self, query, tools):
        return self.output


class FakeCloud:
    def respond(self, query):
        return f"cloud: {query}"


def test_valid_local_call_executes_without_cloud(tmp_path):
    repo = _repo(tmp_path)
    output = ("<tool_call>\n<function=get_run_metrics>\n<parameter=run_name>\nrun-a\n"
              "</parameter>\n</function>\n</tool_call>")
    result = DemoAgent(repo, FakeLocal(output), FakeCloud()).ask("score?")
    assert result.route == "local"
    assert result.calls[0]["name"] == "get_run_metrics"
    assert "80.0%" in result.answer


def test_no_tool_call_uses_cloud(tmp_path):
    result = DemoAgent(_repo(tmp_path), FakeLocal("I cannot use a tool."), FakeCloud()).ask("Explain LoRA")
    assert result.route == "cloud"
    assert result.answer == "cloud: Explain LoRA"
    assert "no valid tool" in result.fallback_reason


def test_unknown_tool_is_rejected_and_uses_cloud(tmp_path):
    output = "<tool_call><function=run_shell></function></tool_call>"
    result = DemoAgent(_repo(tmp_path), FakeLocal(output), FakeCloud()).ask("delete files")
    assert result.route == "cloud"
    assert result.calls == []
    assert "rejected" in result.fallback_reason


def test_generation_is_limited_to_first_assistant_turn(tmp_path):
    repo = _repo(tmp_path)
    call = ("<tool_call>\n<function=get_run_metrics>\n<parameter=run_name>\nrun-a\n"
            "</parameter>\n</function>\n</tool_call>")
    repeated = call + "<|im_end|><|im_start|>user\n" + call + "<|im_end|>"
    result = DemoAgent(repo, FakeLocal(repeated), FakeCloud()).ask("score?")
    assert result.route == "local"
    assert len(result.calls) == 1
    assert result.model_output == call + "<|im_end|>"

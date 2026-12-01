"""CPU tests of real upstream model paths and benchmark accounting.

No checkpoints, CUDA timings or simulated performance numbers are needed here.
"""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from benchmarks.core import batch_ids, digest, write_json
from benchmarks.native import configuration, parser, run_matrix
from benchmarks.native_assets import ROOT, SOURCE, import_official, prepare
from benchmarks.native_metrics import (conditional_quality, flm_valid_mask, summarize_window,
                                        validate_samples)
from benchmarks.native_profile import NativeProfiler
from benchmarks.native_report import build_report, comparison_key
from benchmarks.native_runtime import NativeRuntime, count_tokens, rng_state, same_rng


@pytest.fixture(scope="module", autouse=True)
def threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


class TinyTokenizer:
    def __init__(self):
        self.hf_tokenizer = self

    def __call__(self, text):
        return {"input_ids": [int(v) for v in text.split()]}

    def decode(self, ids, **_):
        return " ".join(map(str, ids))


def tiny_runtime(task, cfg=0):
    """Real official transformer, quantizer and decoder, at diagnostic shapes."""
    official = import_official()
    from models.vqvae import VQVAE
    config = OmegaConf.load(SOURCE / "config/eval" / f"{task}.yaml")
    vocab, levels, dim = 32, [1, 2, 4], 24
    codec_config = config.tokenizer.vqvae
    codec_config.update(in_vocab_size=vocab, embed_dim=dim, context_length=4, n_layers=2,
                        vqvae_vocab_size=[8] * 3, pre_quant_groupnorm=4, dec_layers=1, dropout=0)
    q = codec_config.vector_quantizer_config
    q.levels = {"use_manual_levels": True, "manual_levels": levels}
    q.learned_l1_sampling = False
    q.learned_l1_cascade = False
    q.learned_l1_cascade_norm = False
    q.learned_l1_cascade_norm_final = False
    config.model.update(n_embd=dim, n_layer=2, n_head=2, prefix_len=1 if task == "lm1b-small" else 4,
                        context_length=8, prefix_pad_token_id=0, dropout=0,
                        vocab_size=[8] * (2 if task == "wmt14" else 3))
    codec = VQVAE(**codec_config).eval()
    model = official.NextConceptTransformer(codec, config.model).eval()
    r = official.Generator.__new__(official.Generator)
    r.model, r.decoder, r.trajectory = model, codec.decoder, False
    r.options = SimpleNamespace(compile=False, resize_matmul=False, cuda_graphs=False, kv_cache=False, precision="fp32")
    r.eos, r.pad, r.cut_at_eos = 1, 0, task != "lm1b-small"
    r.initial_probabilities = torch.ones(8) / 8 if task == "lm1b-small" else None
    r.sampling = dict(temperature=1., top_k=0 if task == "lm1b-small" else 1,
                      top_p=1. if task == "lm1b-small" else 0., cfg_scale=cfg, cfg_null_eos=1,
                      soft_decisions=task != "lm1b-small", soft_temperature=1., use_kv_cache=False,
                      return_latent=True, return_trajectory=False)
    r.tokenizer = SimpleNamespace(pre_tokenizer=TinyTokenizer(), vqvae=codec)
    penalty = task != "wmt14"
    r.pick_tokens = official.make_token_picker(2. if penalty else 0., 1.,
                                              [5., 4., .5] if penalty else None,
                                              torch.ones(vocab, dtype=torch.float64) / vocab if penalty else None)
    r.generate_tokens = r._generate
    runtime = NativeRuntime.__new__(NativeRuntime)
    runtime.official, runtime.reference, runtime.model, runtime.codec = official, r, model, codec
    runtime.task, runtime.device = task, torch.device("cpu")
    runtime.eos, runtime.pad, runtime.cut_at_eos = r.eos, r.pad, r.cut_at_eos
    runtime.prefix_length, runtime.levels = config.model.prefix_len, levels
    runtime.initial_probabilities = r.initial_probabilities
    runtime.items = (["2", "2 3 4", "4 3 2 6 7"] if task == "wmt14" else
                     [[2, 3, 0, 0, 8, 9], [2, 4, 3, 0], [4, 5, 6, 7]]) if task != "lm1b-small" else []
    runtime.refs = ["complete reference"] * 3 if runtime.items else []
    runtime._picker, runtime._versions = r.pick_tokens, runtime.versions()
    return runtime


@pytest.mark.parametrize("task,cfg", [("wmt14", 0), ("wmt14", 1), ("xsum", 0), ("lm1b-small", 0)])
def test_real_official_adapter_parity_and_profile(task, cfg):
    runtime = tiny_runtime(task, cfg)
    result = runtime.parity([[0, 1], [2]], 7)
    assert result["status"] == "PASS" and result["samples"] == 3
    assert result["max_latent_error"] == 0
    torch.manual_seed(13)
    reference = runtime.run([0, 1], capture=True)
    state = rng_state(runtime.device)
    torch.manual_seed(13)
    with NativeProfiler(runtime) as profiler:
        actual = runtime.run([0, 1], capture=True, profiler=profiler)
    assert same_rng(state, rng_state(runtime.device))
    assert actual["ids"] == reference["ids"]
    torch.testing.assert_close(actual["latent"], reference["latent"], atol=0, rtol=0)
    profile = profiler.result()
    assert profile["transformer_forwards"] == (2 if task == "lm1b-small" else 3)
    assert not any("gpu_span_ms" in row for row in profile["spans"])
    assert "level_2.latent_update" in {row["name"] for row in profile["spans"]}
    assert "_sample_level" not in runtime.model.__dict__
    assert "get_next_autoregressive_input" not in runtime.codec.vq.__dict__
    runtime.assert_native()


def test_soft_latent_is_not_hard_code_reconstruction():
    runtime = tiny_runtime("wmt14")
    with torch.inference_mode():
        output = runtime.run([0], capture=True)
        _, levels = runtime.codec.vq.idx_to_zhats(output["codes"], return_zlevels=True)
    assert not torch.allclose(output["latent"], levels[-1], atol=1e-5, rtol=1e-4)


def test_audit_rejects_accidental_optimization():
    runtime = tiny_runtime("wmt14")
    runtime.reference.options.kv_cache = True
    with pytest.raises(RuntimeError, match="optimization"):
        runtime.assert_native()
    runtime.reference.options.kv_cache = False
    runtime.reference.generate_tokens = lambda *a: None
    with pytest.raises(RuntimeError, match="Compiled/captured"):
        runtime.assert_native()


def test_profile_hooks_removed_after_failure():
    runtime = tiny_runtime("xsum")
    with pytest.raises(ValueError, match="injected"):
        with NativeProfiler(runtime):
            raise ValueError("injected failure")
    assert not runtime.model.transformer.blocks[0]._forward_pre_hooks
    assert "_sample_level" not in runtime.model.__dict__
    runtime.parity([[0]], 9)


def test_failure_inside_transformer_retains_original_error(monkeypatch):
    runtime = tiny_runtime("wmt14")
    def fail(*args, **kwargs):
        raise ValueError("injected block error")
    with monkeypatch.context() as patch:
        patch.setattr(runtime.model.transformer.blocks[0], "forward", fail)
        with pytest.raises(ValueError, match="injected block error"):
            with NativeProfiler(runtime) as profiler:
                runtime.run([0], profiler=profiler)
    assert not profiler.active
    for block in runtime.model.transformer.blocks:
        assert not block._forward_hooks and not block._forward_pre_hooks
    runtime.parity([[0]], 9)


def test_accounting_uses_completed_samples_and_full_batch_latency():
    batches = [dict(completed=2, latency_ms=1000, tokens=5, positions=8),
               dict(completed=1, latency_ms=2000, tokens=2, positions=4)]
    result = summarize_window(batches, seconds=3, expected=3)
    assert result["sequences_per_second"] == 1
    assert result["tokens_per_second"] == pytest.approx(7 / 3)
    assert result["batch_latency_p50_ms"] == 1500
    assert result["latency_observations"] == 2
    failed = summarize_window(batches[:1], seconds=3, expected=3)
    assert failed["failures"] == 1 and not failed["complete"]
    assert failed["sequences_per_second"] == pytest.approx(2 / 3)


def test_eos_counting_respects_flm_full_sequences():
    rows = [[3, 1, 5, 0], [5, 6, 0, 0]]
    assert count_tokens(rows, eos=1, pad=0, cut_at_eos=True) == 3
    assert count_tokens(rows, eos=1, pad=0, cut_at_eos=False) == 4


def test_flm_first_eos_protocol():
    ids = torch.tensor([[4, 99, 99, 7, 99], [2, 3, 4, 99, 99]])
    assert flm_valid_mask(ids, 99).tolist() == [[True, False, True, False], [True, True, True, False]]


def test_quality_rejects_missing_or_duplicate_samples():
    rows = [dict(seed=7, index=i, ids=[2, 3], text="one complete output", reference="one complete reference")
            for i in range(3)]
    validate_samples(rows, "wmt14", 3, [7])
    for bad in (rows[:-1], rows + [rows[0]]):
        with pytest.raises(ValueError, match="Missing, duplicate"):
            validate_samples(bad, "wmt14", 3, [7])


@pytest.mark.parametrize("task,metric", [("wmt14", "bleu"), ("xsum", "rougeL")])
def test_task_scorers_use_full_reference(task, metric):
    text = "This is a complete reference sentence with several words."
    exact = conditional_quality(task, [dict(text=text, reference=text)])
    truncated = conditional_quality(task, [dict(text="This is a", reference=text)])
    assert exact[metric] == pytest.approx(100)
    assert truncated[metric] < exact[metric]
    assert truncated["length_ratio"] < 1


def test_prepare_without_download_only_lists_requested_files():
    result = prepare(["wmt14"], download=False, scorer=False, max_bytes=1)
    assert not result["download"]
    assert len(result["files"]) == 9
    assert all("train" not in r["filename"] for r in result["files"])


def test_wrong_upstream_module_is_rejected():
    code = """import sys, types
from benchmarks.native_assets import import_official
m = types.ModuleType('models'); m.__file__ = '/wrong/models/__init__.py'
sys.modules['models'] = m
try: import_official()
except RuntimeError as e:
    assert 'Conflicting upstream import' in str(e)
else: raise AssertionError('wrong source accepted')
"""
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_native_config_disallows_unknown_options(tmp_path):
    args = parser().parse_args(["e2e", "--task", "xsum", "--cfg-scales", "1"])
    with pytest.raises(ValueError, match="Only WMT14"):
        configuration(args)
    args = parser().parse_args(["check", "--samples", "3", "--batch-sizes", "2"])
    assert configuration(args)["samples"] == 3
    assert configuration(parser().parse_args(["profile"]))["batch_sizes"] == [1, 4]


def test_supervisor_preserves_oom_and_skips_larger_cells(tmp_path, monkeypatch):
    args = parser().parse_args(["check", "--output", str(tmp_path / "matrix"), "--cfg-scales", "0"])
    c = configuration(args)
    c["batch_sizes"] = [1, 2, 4]
    monkeypatch.setattr("benchmarks.native.random.Random.shuffle", lambda self, seq: None)

    def worker(command, **kwargs):
        output = Path(command[command.index("--output") + 1])
        write_json(output / "run.json", {"status": "OOM", "error": "injected capacity failure"})
        return SimpleNamespace(returncode=3)

    monkeypatch.setattr("benchmarks.native.subprocess.run", worker)
    assert run_matrix(args, c) == 0  # Completed capacity sweep, not all cells passed.
    rows = json.loads((args.output / "matrix.json").read_text())["cells"]
    assert [r["status"] for r in rows] == ["OOM", "SKIPPED_CAPACITY", "SKIPPED_CAPACITY"]


def test_supervisor_timeout_records_failure(tmp_path, monkeypatch):
    args = parser().parse_args(["check", "--output", str(tmp_path / "matrix"), "--batch-sizes", "1", "--cfg-scales", "0"])

    def timeout(command, **kwargs):
        raise subprocess.TimeoutExpired(command, 1)

    monkeypatch.setattr("benchmarks.native.subprocess.run", timeout)
    assert run_matrix(args, configuration(args)) == 1
    rows = json.loads((args.output / "matrix.json").read_text())["cells"]
    assert rows[0]["status"] == "BUDGET_EXHAUSTED"


def test_report_scope_excludes_telemetry_noise_but_includes_hardware():
    manifest = dict(device="cuda", environment=dict(gpus=[dict(name="RTX 4060")],
                    telemetry="temperature 40C", disk_free_bytes=100))
    changed = deepcopy(manifest)
    changed["environment"].update(telemetry="temperature 60C", disk_free_bytes=50)
    assert comparison_key(manifest) == comparison_key(changed)
    changed["environment"]["gpus"][0]["name"] = "H100"
    assert comparison_key(manifest) != comparison_key(changed)


def test_report_preserves_partial_quality_and_detects_changed_outputs(tmp_path):
    root = tmp_path / "run"
    cell = root / "cfg0-b2"
    cell.mkdir(parents=True)
    manifest = dict(task="wmt14", mode="quality", device="cpu", boundary="text", config={},
                    effective_config=dict(generation=dict(cfg_scale=0)))
    write_json(cell / "manifest.json", manifest)
    (cell / "samples.jsonl").write_text('{"index": 0}\n', encoding="utf-8")
    write_json(cell / "run.json", dict(task="wmt14", mode="quality", status="GENERATED", device="cpu",
               batch_size=2, cfg_scale=0, provenance_valid=True, hardware_validated=False,
               artifacts={name: digest(cell / name) for name in ("manifest.json", "samples.jsonl")}))
    write_json(root / "matrix.json", dict(task="wmt14", mode="quality", device="cpu", wall_seconds=4,
               budget_seconds=10, cells=[dict(batch_size=2, cfg_scale=0, status="GENERATED"),
                                       dict(batch_size=4, cfg_scale=0, status="BUDGET_EXHAUSTED")]))
    score = cell / "score"
    score.mkdir()
    write_json(score / "quality.json", dict(status="PASS", task="wmt14", cfg_scale=0, batch_size=2,
               generation_device="cpu", full_quality_protocol=False, generation_directory=str(cell),
               generation_manifest_sha256=digest(cell / "manifest.json"), samples_sha256=digest(cell / "samples.jsonl"),
               metrics=conditional_quality("wmt14", [dict(text="one full reference sentence", reference="one full reference sentence")])))
    write_json(score / "score-status.json", dict(status="PASS", device="cpu", process_wall_seconds=2, budget_seconds=5))
    output = tmp_path / "report"
    build_report([root, cell], output)  # Overlapping inputs must not double-count resources.
    report = (output / "report.md").read_text(encoding="utf-8")
    assert "PARTIAL_DIAGNOSTIC" in report and "BUDGET_EXHAUSTED" in report
    assert "NOT_SCORED_AT_THIS_BATCH" in report
    assert not list(output.glob("*.png"))
    assert json.loads((output / "ledger.json").read_text())["total_process_wall_seconds"] == 6
    (cell / "samples.jsonl").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="Changed/missing"):
        build_report([root], tmp_path / "bad-report")


def test_cpu_performance_is_rejected_before_loading_assets(tmp_path):
    result = subprocess.run([sys.executable, "-m", "benchmarks.native", "e2e", "--device", "cpu",
                             "--samples", "1", "--batch-sizes", "1", "--cfg-scales", "0", "--output", str(tmp_path / "cpu")],
                            cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 1
    record = json.loads((tmp_path / "cpu/cfg0-b1/run.json").read_text())
    assert record["status"] == "FAILED" and "requires CUDA" in record["error"]

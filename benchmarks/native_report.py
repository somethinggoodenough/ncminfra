"""Quality scoring and reports derived exclusively from saved native runs."""
from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import statistics

from benchmarks.core import digest, write_json
from benchmarks.native_assets import source_hashes
from benchmarks.native_metrics import conditional_quality, flm_quality, validate_samples


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def comparison_key(manifest):
    """Match stable execution provenance, excluding timing and free-memory noise."""
    env = manifest.get("environment", {})
    scope = dict(device=manifest.get("device"), native_path=manifest.get("native_path"),
                 source=manifest.get("source_sha256_lf"),
                 assets={k: v["sha256"] for k, v in manifest.get("assets", {}).items()},
                 generation=manifest.get("effective_config", {}).get("generation"),
                 environment={k: env.get(k) for k in
                              ("platform", "machine", "python", "cpu", "packages", "torch_cuda", "gpus",
                               "nvidia_identity", "driver_model", "cpu_threads", "interop_threads",
                               "matmul_tf32", "cudnn_tf32", "sdpa")})
    return hashlib.sha256(json.dumps(scope, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def score_run(directory, output, device):
    from benchmarks.native import configure_process, environment
    directory, output = directory.resolve(), output.resolve()
    result, manifest = read(directory / "run.json"), read(directory / "manifest.json")
    if result.get("status") != "GENERATED" or not result.get("provenance_valid"):
        raise ValueError("score requires a successful quality generation run with valid provenance")
    for name in ("samples.jsonl", "manifest.json"):
        if digest(directory / name) != result["artifacts"][name]:
            raise ValueError(f"Changed generation artifact: {name}")
    configure_process(manifest["config"])
    rows = [json.loads(line) for line in (directory / "samples.jsonl").read_text(encoding="utf-8").splitlines()]
    validate_samples(rows, manifest["task"], result["samples_per_seed"], result["seeds"])
    metrics = flm_quality(rows, device) if manifest["task"] == "lm1b-small" else conditional_quality(manifest["task"], rows)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "quality.json", dict(status="PASS", task=manifest["task"],
               cfg_scale=result["cfg_scale"], batch_size=result["batch_size"], device=device,
               generation_device=result["device"], full_quality_protocol=result["full_quality_protocol"],
               generation_directory=str(directory), generation_manifest_sha256=digest(directory / "manifest.json"),
               samples_sha256=digest(directory / "samples.jsonl"), source_sha256_lf=source_hashes(),
               comparison_key=comparison_key(manifest),
               generation=manifest["effective_config"]["generation"], environment=environment(), metrics=metrics))


def build_report(inputs, output):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    paths = {p.resolve() for root in inputs for p in root.rglob("run.json")}
    qualities = {p.resolve() for root in inputs for p in root.rglob("quality.json")}
    cells, quality_rows, stage_rows, provenance = [], [], [], {}
    for p in sorted(qualities):
        q = read(p)
        generation = Path(q["generation_directory"])
        for name, expected in (("manifest.json", q["generation_manifest_sha256"]),
                               ("samples.jsonl", q["samples_sha256"])):
            if not (generation / name).is_file() or digest(generation / name) != expected:
                raise ValueError(f"Changed/missing scored artifact: {generation / name}")
        gm = read(generation / "manifest.json")
        if q.get("comparison_key", comparison_key(gm)) != comparison_key(gm):
            raise ValueError("Score provenance does not match its generation manifest")
        q["comparison_key"] = comparison_key(gm)
        quality_rows.append(q)
        provenance[str(p)] = digest(p)
    for path in sorted(paths):
        r = read(path)
        mpath = path.parent / "manifest.json"
        m = read(mpath) if mpath.exists() else {}
        provenance[str(path)] = digest(path)
        if m:
            provenance[str(mpath)] = digest(mpath)
        for name, expected in r.get("artifacts", {}).items():
            if not (path.parent / name).is_file() or digest(path.parent / name) != expected:
                raise ValueError(f"Changed/missing raw artifact: {path.parent / name}")
        task = r.get("task", m.get("task", "unknown"))
        cfg = r.get("cfg_scale", m.get("config", {}).get("cfg_scales", [None])[0])
        b = r.get("batch_size", m.get("config", {}).get("batch_sizes", [None])[0])
        row = dict(task=task, cfg=cfg, batch=b, mode=r.get("mode", m.get("mode", "unknown")),
                   device=r.get("device", m.get("device", "unknown")), boundary=m.get("boundary", "unknown"),
                   status=r["status"], directory=str(path.parent), error=r.get("error", ""))
        row["comparison_key"] = comparison_key(m)
        # A score from another batch/hardware/semantic configuration is not
        # silently presented as quality validation for this cell.
        matched = [q for q in quality_rows if q.get("status") == "PASS" and q.get("full_quality_protocol") and q["task"] == task
                   and q["batch_size"] == b and q["cfg_scale"] == cfg
                   and q["generation_device"] == row["device"]
                   and q["comparison_key"] == row["comparison_key"]]
        row["quality"] = "FULL_PROTOCOL_SCORED" if matched else "NOT_SCORED_AT_THIS_BATCH"
        row["exploratory"] = r.get("exploratory", False)
        row["provenance_valid"] = r.get("provenance_valid", False)
        row["hardware_validated"] = r.get("hardware_validated", False)
        if r["status"] == "PASS" and r.get("aggregate"):
            for metric, stats in r["aggregate"].items():
                row[metric] = stats["median"]
            windows = read(path.parent / "windows.json")
            row["peak_allocated_gib"] = max(w["memory"]["peak_allocated"] for w in windows) / 2**30
            row["peak_reserved_gib"] = max(w["memory"]["peak_reserved"] for w in windows) / 2**30
            if row["mode"] == "profile":
                spans = defaultdict(list)
                for batch in read(path.parent / "profile.json"):
                    for span in batch["spans"]:
                        for key in ("gpu_span_ms", "cpu_enqueue_ms", "cpu_ms"):
                            if key in span:
                                spans[span["name"], key].append(span[key])
                for (name, metric), values in spans.items():
                    stage_rows.append(dict(task=task, cfg=cfg, batch=b, stage=name, metric=metric,
                                           median_ms=statistics.median(values), samples=len(values),
                                           comparison_key=row["comparison_key"], exploratory=row["exploratory"],
                                           directory=str(path.parent)))
        cells.append(row)
    if not cells:
        raise ValueError("No native run.json files found; no measurements can be reported")
    write_json(output / "summary.json", dict(cells=cells, quality=quality_rows, profile=stage_rows))
    for name, rows in (("cells", cells), ("profile", stage_rows)):
        if rows:
            with (output / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=sorted({k for r in rows for k in r}))
                writer.writeheader()
                writer.writerows(rows)
    lines = ["# Native NCM benchmark report", "",
             "Generated from saved records. CPU checks are diagnostics. Missing quality, OOM and failed cells remain visible.", "",
             "| Task | Mode | Device | Boundary | B | CFG | Status | seq/s | batch p50 ms | Peak GiB | Quality |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in cells:
        def number(key):
            return f"{r[key]:.3f}" if key in r else "—"
        status = r["status"] + (" (exploratory)" if r["exploratory"] else "")
        lines.append(f"| {r['task']} | {r['mode']} | {r['device']} | {r['boundary']} | {r['batch']} | {r['cfg']} | {status} | "
                     f"{number('sequences_per_second')} | {number('batch_latency_p50_ms')} | {number('peak_allocated_gib')} | {r['quality']} |")
    lines += ["", "Quality scores and per-seed details are in summary.json. Raw records are listed by directory in cells.csv.",
              "Profile spans are nested and must not be added indiscriminately; GPU event spans include stream gaps.",
              "Different batch sizes, dtypes and soft-decision policies are not assumed to have identical task quality."]
    if quality_rows:
        lines += ["", "| Task | Generation device | B | CFG | Coverage | Samples | Quality | Length ratio |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for q in quality_rows:
            metrics = q["metrics"]
            keys = ("bleu", "chrf") if q["task"] == "wmt14" else (
                ("rouge1", "rouge2", "rougeL") if q["task"] == "xsum" else ("gen_ppl", "gen_ppl_std", "entropy"))
            scores = "; ".join(f"{key}={metrics[key]:.3f}" for key in keys)
            ratio = f"{metrics['length_ratio']:.3f}" if "length_ratio" in metrics else "—"
            coverage = "FULL_PROTOCOL" if q["full_quality_protocol"] else "PARTIAL_DIAGNOSTIC"
            lines.append(f"| {q['task']} | {q['generation_device']} | {q['batch_size']} | {q['cfg_scale']} | "
                         f"{coverage} | {metrics['samples']} | {scores} | {ratio} |")
    # Compare matching uninstrumented and instrumented cells without mistaking
    # profiler timings for standalone throughput measurements.
    for prof in [r for r in cells if r["mode"] == "profile" and "batch_latency_p50_ms" in r]:
        matches = [r for r in cells if r["mode"] == "e2e" and r["status"] == "PASS" and
                   all(r[k] == prof[k] for k in ("task", "batch", "cfg", "device", "boundary", "comparison_key"))]
        if len(matches) == 1:
            delta = prof["batch_latency_p50_ms"] / matches[0]["batch_latency_p50_ms"] - 1
            lines.append(f"\n{prof['task']} B={prof['batch']} CFG={prof['cfg']}: instrumented batch-median difference {delta:+.1%}. "
                         + ("Above 5%; do not treat span percentages as exact E2E attribution." if abs(delta) > .05 else
                            "Within 5%; still retain the separate timing boundaries."))
    usable = [r for r in cells if r["mode"] == "e2e" and r["device"] == "cuda" and
              r["status"] == "PASS" and r["provenance_valid"] and r["hardware_validated"] and
              not r["exploratory"] and "sequences_per_second" in r]
    if usable:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for metric, label in (("sequences_per_second", "Completed sequences/s"),
                              ("batch_latency_p50_ms", "Batch completion p50 (ms)"),
                              ("peak_allocated_gib", "Peak allocated (GiB)")):
            fig, ax = plt.subplots(figsize=(7, 4))
            groups = defaultdict(list)
            for r in usable:
                groups[r["task"], r["cfg"], r["boundary"], r["comparison_key"]].append(r)
            for (task, cfg, boundary, scope), group in groups.items():
                group.sort(key=lambda r: r["batch"])
                ax.plot([r["batch"] for r in group], [r[metric] for r in group], marker="o",
                        label=f"{task} CFG={cfg} {boundary} {scope[:8]}")
            ax.set(xlabel="Batch size", ylabel=label, title="Official eager FP32 — quality status in report")
            ax.legend()
            fig.tight_layout()
            fig.savefig(output / f"{metric}.png", dpi=160)
            plt.close(fig)
    stacks = [r for r in stage_rows if r["stage"].endswith(".stack") and r["metric"] == "gpu_span_ms"
              and not r["exploratory"]]
    if stacks:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 4))
        groups = defaultdict(list)
        for r in stacks:
            groups[r["task"], r["batch"], r["cfg"], r["comparison_key"]].append(r)
        for (task, batch, cfg, scope), group in groups.items():
            group.sort(key=lambda r: int(r["stage"].split(".")[0].split("_")[1]))
            ax.plot([int(r["stage"].split(".")[0].split("_")[1]) for r in group],
                    [r["median_ms"] for r in group], marker="o", label=f"{task} B={batch} CFG={cfg} {scope[:8]}")
        ax.set(xlabel="Concept level", ylabel="Transformer CUDA span (ms, includes gaps)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / "per_level_stack.png", dpi=160)
        plt.close(fig)
    # Parent matrices carry skipped/budget rows without a child run directory.
    matrices = {p.resolve() for root in inputs for p in root.rglob("matrix.json")}
    write_json(output / "matrices.json", {str(p): read(p) for p in sorted(matrices)})
    provenance.update({str(p): digest(p) for p in matrices})
    ledger = []
    for p in sorted(matrices):
        m = read(p)
        ledger.append(dict(directory=str(p.parent), task=m["task"], mode=m["mode"],
                           device=m.get("device", next((r.get("device") for r in m["cells"] if r.get("device")), "unknown")),
                           process_wall_seconds=m["wall_seconds"], budget_seconds=m["budget_seconds"]))
        incomplete = [r for r in m["cells"] if r["status"] not in ("PASS", "GENERATED")]
        for r in incomplete:
            lines.append(f"\n{m['task']} {m['mode']} B={r['batch_size']} CFG={r['cfg_scale']}: {r['status']} "
                         f"({p.parent}).")
    scores = {p.resolve() for root in inputs for p in root.rglob("score-status.json")}
    for p in sorted(scores):
        s = read(p)
        ledger.append(dict(directory=str(p.parent), task="scoring", mode="score", device=s.get("device", "unknown"),
                           status=s["status"], process_wall_seconds=s["process_wall_seconds"], budget_seconds=s["budget_seconds"]))
        provenance[str(p)] = digest(p)
    write_json(output / "ledger.json", dict(entries=ledger,
               total_process_wall_seconds=sum(r["process_wall_seconds"] for r in ledger),
               note="Sum of matrix and separate scoring wall time, including loading and gates; not GPU kernel time. "
                    "Only supplied runs are covered; setup and preflight time are excluded."))
    if ledger:
        lines += ["", "| Resource ledger | Device | Process wall seconds | Budget seconds |",
                  "| --- | --- | --- | --- |"]
        for r in ledger:
            lines.append(f"| {r['task']} {r['mode']} | {r['device']} | {r['process_wall_seconds']:.1f} | {r['budget_seconds']} |")
        lines += ["", "Ledger totals include loading, correctness gates and independent scoring; these are process wall times, not GPU kernel times.",
                  "Setup, preflight and runs outside the supplied inputs are excluded."]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(output / "figure_manifest.json", dict(inputs=provenance,
               outputs={p.name: digest(p) for p in output.iterdir() if p.is_file()}))

"""Native NCM benchmark: pinned assets, correctness, quality, E2E and profile.

Run `python -m benchmarks.native --help`. CUDA timing is never emulated on CPU.
"""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
import time
import traceback

from benchmarks.core import batch_ids, digest, git_info, write_json, warmup_stable
from benchmarks.native_assets import (ROOT, SOURCE, SOURCE_SHA, TASKS, prepare, source_hashes,
                                       source_info, verify_assets)
from benchmarks.native_metrics import aggregate_windows, summarize_window, validate_samples


def positive(value):
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "preflight", "check", "quality", "e2e", "profile", "score", "report"])
    p.add_argument("--task", choices=TASKS, default="wmt14")
    p.add_argument("--tasks", default="wmt14", help="comma-separated tasks for prepare")
    p.add_argument("--config", type=Path, help="native JSON measurement configuration")
    p.add_argument("--output", type=Path)
    p.add_argument("--input", type=Path, nargs="+", help="quality generation directory for score; run directories for report")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--batch-sizes", help="comma-separated, e.g. 1,2,4,8")
    p.add_argument("--cfg-scales", help="comma-separated 0 or 1; CFG=1 is WMT14 only")
    p.add_argument("--samples", type=positive, help="check default 32; quality default full official split")
    p.add_argument("--windows", type=positive)
    p.add_argument("--seed", type=int)
    p.add_argument("--profile-batches", type=positive)
    p.add_argument("--budget-seconds", type=positive, default=7200, help="wall-time cap for all subprocesses in this invocation")
    p.add_argument("--boundary", choices=["text", "ids"], default="text")
    p.add_argument("--download", action="store_true", help="explicitly fetch/verify pinned assets")
    p.add_argument("--with-scorer", action="store_true", help="prepare LM1B GPT-2-large scorer too")
    p.add_argument("--max-download-gib", type=float, default=8)
    p.add_argument("--dry-run", action="store_true", help="print resolved plan without loading weights")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    return p


def configuration(a):
    path = a.config or ROOT / "benchmarks/configs/native" / f"{a.task}.json"
    c = json.loads(path.read_text(encoding="utf-8"))
    required = {"task", "samples", "batch_sizes", "cfg_scales", "windows", "seed", "cpu_threads",
                "profile_batches", "quality_batch_size"}
    if set(c) != required or c["task"] != a.task:
        raise ValueError(f"Expected task {a.task} and exactly these config keys: {sorted(required)}")
    for key in ("samples", "windows", "cpu_threads", "profile_batches", "quality_batch_size"):
        if type(c[key]) is not int or c[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if a.mode == "check":
        c["samples"] = 32
    if a.mode == "profile":
        c["batch_sizes"] = [b for b in c["batch_sizes"] if b in (1, 4)]
    if a.mode == "quality":
        c["samples"] = {"wmt14": 3003, "xsum": 11334, "lm1b-small": 256}[a.task]
        c["batch_sizes"] = [c["quality_batch_size"]]
    for key in ("samples", "windows", "seed", "profile_batches"):
        value = getattr(a, key)
        if value is not None:
            c[key] = value
    for key in ("batch_sizes", "cfg_scales"):
        value = getattr(a, key)
        if value is not None:
            c[key] = [int(v) for v in value.split(",")]
        if not isinstance(c[key], list) or not c[key] or any(type(v) is not int for v in c[key]) or len(set(c[key])) != len(c[key]):
            raise ValueError(f"Invalid {key}")
    if any(v < 1 for v in c["batch_sizes"]) or any(v not in (0, 1) for v in c["cfg_scales"]):
        raise ValueError("Invalid batch sizes/CFG values")
    if a.task != "wmt14" and c["cfg_scales"] != [0]:
        raise ValueError("Only WMT14 permits CFG=1")
    if type(c["seed"]) is not int or c["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    maximum = {"wmt14": 3003, "xsum": 11334}.get(a.task)
    if maximum is not None and c["samples"] > maximum:
        raise ValueError(f"Requested more than the {maximum}-sample test split")
    return c


def environment():
    import torch
    packages = {}
    for name in ("torch", "numpy", "omegaconf", "transformers", "huggingface-hub", "sacrebleu", "rouge-score"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    try:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=name,uuid,driver_version,memory.total,memory.free,temperature.gpu,power.draw",
                              "--format=csv"], capture_output=True, text=True, timeout=10)
        telemetry = smi.stdout or smi.stderr
    except (OSError, subprocess.TimeoutExpired) as exc:
        telemetry = str(exc)
    identity = []
    if telemetry.startswith("name,"):
        identity = [row[:4] for row in list(csv.reader(telemetry.splitlines()))[1:]]
    gpus = []
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            gpus.append(dict(index=index, name=props.name, total_memory=props.total_memory,
                             compute_capability=[props.major, props.minor],
                             multiprocessors=props.multi_processor_count))
    driver_model = None
    if platform.system() == "Windows" and gpus:
        try:
            result = subprocess.run(["nvidia-smi", "--query-gpu=driver_model.current", "--format=csv"],
                                    capture_output=True, text=True, timeout=10)
            driver_model = result.stdout or result.stderr
        except (OSError, subprocess.TimeoutExpired) as exc:
            driver_model = str(exc)
    ram_bytes = None
    try:
        if platform.system() == "Windows":
            import ctypes
            class MemoryStatus(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (name, ctypes.c_ulonglong) for name in
                    ("total_phys", "avail_phys", "total_page", "avail_page", "total_virtual", "avail_virtual", "extended")]
            status = MemoryStatus()
            status.length = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                ram_bytes = status.total_phys
        else:
            ram_bytes = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, AttributeError):
        pass
    return dict(platform=platform.platform(), machine=platform.machine(), python=sys.version,
                cpu=platform.processor(), logical_cpus=os.cpu_count(),
                ram_bytes=ram_bytes, gpus=gpus, nvidia_identity=identity, driver_model=driver_model,
                disk_free_bytes=shutil.disk_usage(ROOT).free, packages=packages,
                cuda_available=torch.cuda.is_available(), torch_cuda=torch.version.cuda,
                cpu_threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
                matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                cudnn_tf32=torch.backends.cudnn.allow_tf32,
                sdpa=dict(flash=torch.backends.cuda.flash_sdp_enabled(),
                          memory_efficient=torch.backends.cuda.mem_efficient_sdp_enabled(),
                          math=torch.backends.cuda.math_sdp_enabled()), telemetry=telemetry)


def configure_process(c):
    import torch
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.set_num_threads(c["cpu_threads"])
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def save_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def samples_from_batches(runtime, batches, outputs, seed):
    rows = []
    for indices, output in zip(batches, outputs, strict=True):
        if len(indices) != len(output["ids"]):
            raise RuntimeError("Missing generated outputs")
        for j, i in enumerate(indices):
            rows.append(dict(index=i, seed=seed, ids=output["ids"][j],
                             text=output["texts"][j] if output["texts"] else "",
                             reference=runtime.refs[i] if runtime.refs else None))
    return rows


def warmup(runtime, batches, seed):
    import torch
    times = []
    for size in dict.fromkeys(map(len, batches)):
        indices = next(b for b in batches if len(b) == size)
        torch.manual_seed(seed)
        measured = []
        for _ in range(50):
            runtime.sync()
            began = time.perf_counter()
            runtime.run(indices)
            runtime.sync()
            measured.append((time.perf_counter() - began) * 1000)
            if warmup_stable(measured):
                break
        times.append(dict(batch_size=size, times_ms=measured, stable=warmup_stable(measured)))
    return times


def memory(runtime):
    import torch
    return dict(allocated=torch.cuda.memory_allocated(runtime.device),
                reserved=torch.cuda.memory_reserved(runtime.device),
                peak_allocated=torch.cuda.max_memory_allocated(runtime.device),
                peak_reserved=torch.cuda.max_memory_reserved(runtime.device))


def run_cell(a, c, out):
    import torch
    from benchmarks.native_runtime import NativeRuntime, ids_hash, count_tokens
    from benchmarks.native_profile import NativeProfiler
    configure_process(c)
    if a.mode in ("e2e", "profile") and (a.device != "cuda" or not torch.cuda.is_available()):
        raise ValueError("Performance measurement requires CUDA; CPU results cannot be labeled GPU benchmarks")
    source = source_info()
    files = verify_assets(a.task)
    fingerprint = source_hashes()
    base = dict(schema="native-ncm-v1", mode=a.mode, task=a.task, config=c, boundary=a.boundary,
                device=a.device, official_source=source, root_git=git_info(ROOT),
                source_sha256_lf=fingerprint, assets=files, environment=environment(),
                command=[sys.executable, "-m", "benchmarks.native", *sys.argv[1:]],
                status="RUNNING", hardware_validated=False)
    write_json(out / "manifest.json", base)
    runtime = NativeRuntime(a.task, a.device, c["cfg_scales"][0])
    batch_size, n = c["batch_sizes"][0], c["samples"]
    batches = batch_ids(n, batch_size)
    base.update(native_path=runtime.assert_native(), generation_config=runtime.original_config,
                effective_config=__import__("omegaconf").OmegaConf.to_container(runtime.reference.config, resolve=True),
                checkpoint_config=runtime.shipped_config, inputs=runtime.input_metadata(n),
                hierarchy_levels=runtime.levels, concept_codes_per_sequence=sum(runtime.levels),
                output_slots_per_sequence=runtime.levels[-1], eos_id=runtime.eos, pad_id=runtime.pad,
                cut_at_eos=runtime.cut_at_eos,
                timing_includes=["input preparation" if a.boundary == "text" else "pretokenized CPU IDs",
                                 "H2D", "generation and final latent", "decoder", "reference token picker", "D2H"] +
                                (["detokenization"] if a.boundary == "text" else []),
                timing_excludes=["loading", "RNG reset", "warmup", "quality gate", "scoring", "hashing", "file I/O"])
    write_json(out / "manifest.json", base)
    if a.mode == "profile" and len(batches) < c["profile_batches"]:
        raise ValueError("profile_batches exceeds the selected workload")
    gate_batches = (batch_ids(min(n, 32), batch_size) if a.mode == "quality" else
                    batches[:c["profile_batches"]] if a.mode == "profile" else batches)
    gate = runtime.parity(gate_batches, c["seed"])
    write_json(out / "correctness.json", gate)
    if a.mode == "check":
        torch.manual_seed(c["seed"])
        before = runtime.run(batches[0], capture=True)
        torch.manual_seed(c["seed"])
        with NativeProfiler(runtime) as profiler:
            after = runtime.run(batches[0], capture=True, profiler=profiler)
        if before["ids"] != after["ids"] or not torch.equal(before["codes"], after["codes"]):
            raise RuntimeError("Profiling changed outputs")
        torch.testing.assert_close(before["latent"], after["latent"], atol=1e-5, rtol=1e-4)
        write_json(out / "profile-check.json", profiler.result())
        result = dict(status="PASS", mode=a.mode, samples=n,
                      validation="CUDA correctness" if a.device == "cuda" else "CPU diagnostic only")
        if a.device == "cuda":
            result["memory"] = memory(runtime)
            allocated = []
            for _ in range(10):
                runtime.run(batches[0])
                runtime.sync()
                allocated.append(torch.cuda.memory_allocated(runtime.device))
            result["repeat_allocated_bytes"] = allocated
            result["growth_threshold_bytes"] = 2**20
            if allocated[-1] - allocated[0] > 2**20:
                raise RuntimeError("Live tensor memory grew by over 1 MiB across 10 repeated requests")
    elif a.mode == "quality":
        seeds = [42, 0, 1, 2, 3] if a.task == "lm1b-small" else [c["seed"]]
        rows = []
        for seed in seeds:
            torch.manual_seed(seed)
            outputs = [runtime.run(b) for b in batches]
            rows.extend(samples_from_batches(runtime, batches, outputs, seed))
        validate_samples(rows, a.task, n, seeds)
        save_rows(out / "samples.jsonl", rows)
        full = n == {"wmt14": 3003, "xsum": 11334, "lm1b-small": 256}[a.task]
        result = dict(status="GENERATED", mode=a.mode, samples=len(rows), samples_per_seed=n,
                      seeds=seeds, full_quality_protocol=full, scoring="pending separate score process")
    else:
        windows, profile_rows, warmups = [], [], []
        prepared = None
        if a.boundary == "ids":
            # Preserve the official initial-code RNG interleaving for LM1B.
            # Only conditional inputs can be precomputed without changing it.
            if a.task == "lm1b-small":
                raise ValueError("LM1B uses text boundary to retain initial-code sampling within the timed request")
            prepared = [runtime.prepare(b) for b in batches]
        for window in range(c["windows"]):
            stable = warmup(runtime, batches, c["seed"])
            warmups.append(dict(window=window, shapes=stable))
            write_json(out / "warmup.json", warmups)
            if not all(x["stable"] for x in stable):
                raise RuntimeError("UNSTABLE_WARMUP")
            runtime.assert_native()
            torch.manual_seed(c["seed"])
            runtime.sync()
            torch.cuda.reset_peak_memory_stats(runtime.device)
            resident = memory(runtime)
            outputs, raw = [], []
            began = time.perf_counter()
            selected = batches if a.mode == "e2e" else (batches[:c["profile_batches"]])
            if a.mode == "profile" and len(selected) < c["profile_batches"]:
                raise ValueError("profile_batches exceeds the selected workload")
            for index, indices in enumerate(selected):
                runtime.sync()
                batch_start = time.perf_counter()
                if a.mode == "profile":
                    with NativeProfiler(runtime) as profiler:
                        output = runtime.run(indices, profiler=profiler, boundary=a.boundary,
                                             prepared=prepared[index] if prepared else None)
                else:
                    output = runtime.run(indices, boundary=a.boundary, prepared=prepared[index] if prepared else None)
                runtime.sync()
                latency = (time.perf_counter() - batch_start) * 1000
                outputs.append(output)
                raw.append(dict(batch=index, completed=len(output["ids"]), latency_ms=latency))
                if a.mode == "profile":
                    profile_rows.append(dict(window=window, batch=index, **profiler.result()))
            runtime.sync()
            seconds = time.perf_counter() - began
            usage = memory(runtime)
            # Hashing, token counts, serialization and task scoring are outside timing.
            for index, (row, output) in enumerate(zip(raw, outputs, strict=True)):
                if ids_hash(output["ids"]) != gate["batch_hashes"][index]:
                    raise RuntimeError(f"Timed output differs from official reference: batch {index}")
                row.update(tokens=count_tokens(output["ids"], runtime.eos, runtime.pad, runtime.cut_at_eos),
                           positions=sum(map(len, output["ids"])), output_sha256=ids_hash(output["ids"]))
            summary = summarize_window(raw, seconds, sum(map(len, selected)))
            summary.update(window=window, resident=resident, memory=usage,
                           peak_working_set=usage["peak_allocated"] - resident["allocated"])
            windows.append(summary)
            write_json(out / f"batches-{window}.json", raw)
            write_json(out / "windows.json", windows)
            if window == 0:
                save_rows(out / "samples.jsonl", samples_from_batches(runtime, selected, outputs, c["seed"]))
            print(f"{a.task} B={batch_size} CFG={c['cfg_scales'][0]} {a.mode} window {window + 1}/{c['windows']}", flush=True)
        if a.mode == "profile":
            write_json(out / "profile.json", profile_rows)
        result = dict(status="PASS", mode=a.mode, samples=sum(map(len, selected)), input_pool_samples=n, windows=len(windows),
                      exploratory=c["windows"] < 5 or (a.mode == "e2e" and n != 1024) or
                                  (a.mode == "profile" and c["profile_batches"] != 16),
                      aggregate=aggregate_windows(windows),
                      performance_kind="uninstrumented E2E" if a.mode == "e2e" else "instrumented profile only")
    runtime.assert_native()
    if source_hashes() != fingerprint:
        raise RuntimeError("Source changed during measurement")
    verify_assets(a.task)
    base["status"] = result["status"]
    base["hardware_validated"] = a.device == "cuda"
    write_json(out / "manifest.json", base)
    result.update(task=a.task, device=a.device, batch_size=batch_size, cfg_scale=c["cfg_scales"][0],
                  provenance_valid="error" not in base["root_git"],
                  hardware_validated=a.device == "cuda", artifacts={p.name: digest(p) for p in out.iterdir() if p.is_file()})
    if not result["provenance_valid"]:
        raise RuntimeError("Git provenance unavailable")
    write_json(out / "run.json", result)
    return result


def run_matrix(a, c):
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "config.json", c)
    cells = [(b, cfg) for cfg in c["cfg_scales"] for b in c["batch_sizes"]]
    random.Random(c["seed"]).shuffle(cells)
    write_json(out / "plan.json", dict(mode=a.mode, config=c, cells=cells, budget_seconds=a.budget_seconds,
                                       boundary=a.boundary, source_sha=SOURCE_SHA))
    start, rows, capacity = time.monotonic(), [], {}
    for b, cfg in cells:
        cell = out / f"cfg{cfg}-b{b}"
        remaining = a.budget_seconds - (time.monotonic() - start)
        if remaining <= 0:
            rows.append(dict(batch_size=b, cfg_scale=cfg, status="BUDGET_EXHAUSTED"))
            continue
        if cfg in capacity and b >= capacity[cfg]:
            rows.append(dict(batch_size=b, cfg_scale=cfg, status="SKIPPED_CAPACITY"))
            continue
        command = [sys.executable, "-m", "benchmarks.native", a.mode, "--worker", "--task", a.task,
                   "--config", str(out / "config.json"), "--output", str(cell), "--device", a.device,
                   "--batch-sizes", str(b), "--cfg-scales", str(cfg), "--samples", str(c["samples"]),
                   "--windows", str(c["windows"]), "--seed", str(c["seed"]),
                   "--profile-batches", str(c["profile_batches"]), "--boundary", a.boundary]
        cell.mkdir()
        write_json(cell / "command.json", command)
        print(f"Starting {a.task} {a.mode}, B={b}, CFG={cfg}, remaining budget {remaining:.0f}s", flush=True)
        began = time.monotonic()
        with (cell / "console.log").open("w", encoding="utf-8") as log:
            try:
                completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                           timeout=remaining, env=dict(os.environ, PYTHONUNBUFFERED="1", PYTHONUTF8="1"))
                data = json.loads((cell / "run.json").read_text(encoding="utf-8")) if (cell / "run.json").exists() else {
                    "status": "FAILED", "error": f"worker exit {completed.returncode}"}
            except subprocess.TimeoutExpired:
                data = {"status": "BUDGET_EXHAUSTED", "error": "worker killed at command wall-time budget"}
                write_json(cell / "run.json", data)
        data.update(task=a.task, mode=a.mode, device=a.device, batch_size=b, cfg_scale=cfg,
                    directory=cell.name, process_wall_seconds=time.monotonic() - began)
        rows.append(data)
        if data["status"] == "OOM":
            capacity[cfg] = min(b, capacity.get(cfg, b))
        write_json(out / "matrix.json", dict(task=a.task, mode=a.mode, device=a.device, cells=rows,
                                             wall_seconds=time.monotonic() - start, budget_seconds=a.budget_seconds))
    write_json(out / "matrix.json", dict(task=a.task, mode=a.mode, device=a.device, cells=rows,
                                         wall_seconds=time.monotonic() - start, budget_seconds=a.budget_seconds))
    return 0 if all(r["status"] in ("PASS", "GENERATED", "OOM", "SKIPPED_CAPACITY") for r in rows) else 1


def main(argv=None):
    a = parser().parse_args(argv)
    try:
        if a.mode == "prepare":
            if not 0 < a.max_download_gib <= 8:
                raise ValueError("Download cap must be in (0, 8] GiB")
            result = prepare(a.tasks.split(","), download=a.download, scorer=a.with_scorer,
                             max_bytes=int(a.max_download_gib * 2**30))
            print(json.dumps(result, indent=2))
            return 0
        if a.mode == "report":
            from benchmarks.native_report import build_report
            if not a.input or not a.output:
                raise ValueError("report requires --input directories and --output")
            build_report(a.input, a.output)
            return 0
        if a.mode == "score":
            from benchmarks.native_report import score_run
            if not a.input or len(a.input) != 1 or not a.output:
                raise ValueError("score requires one --input quality cell directory and --output")
            if a.worker:
                score_run(a.input[0], a.output, a.device)
                return 0
            a.output.mkdir(parents=True, exist_ok=False)
            command = [sys.executable, "-m", "benchmarks.native", "score", "--worker",
                       "--input", str(a.input[0].resolve()), "--output", str(a.output.resolve()),
                       "--device", a.device]
            write_json(a.output / "command.json", command)
            began = time.monotonic()
            try:
                with (a.output / "console.log").open("w", encoding="utf-8") as log:
                    completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                               timeout=a.budget_seconds,
                                               env=dict(os.environ, PYTHONUNBUFFERED="1", PYTHONUTF8="1"))
                status = "PASS" if completed.returncode == 0 else "FAILED"
            except subprocess.TimeoutExpired:
                status = "BUDGET_EXHAUSTED"
            write_json(a.output / "score-status.json", dict(status=status, mode="score", device=a.device,
                       generation_directory=str(a.input[0].resolve()),
                       process_wall_seconds=time.monotonic() - began, budget_seconds=a.budget_seconds))
            return 0 if status == "PASS" else 1
        c = configuration(a)
        if a.dry_run:
            print(json.dumps(dict(mode=a.mode, device=a.device, source=str(SOURCE), source_sha=SOURCE_SHA,
                                  config=c, boundary=a.boundary), indent=2))
            return 0
        if a.mode == "preflight":
            result = {"environment": environment()}
            try:
                result.update(source=source_info(), assets=verify_assets(a.task))
                result["ready"] = a.device == "cpu" or result["environment"]["cuda_available"]
            except (ValueError, RuntimeError) as exc:
                result.update(ready=False, error=str(exc))
            if a.output:
                a.output.mkdir(parents=True, exist_ok=False)
                write_json(a.output / "preflight.json", result)
            print(json.dumps(result, indent=2))
            return 0 if result["ready"] else 1
        if not a.output:
            raise ValueError("A unique --output directory is required")
        if a.worker:
            if not a.output.is_dir():
                raise ValueError("Worker output must be created by the supervisor")
            try:
                run_cell(a, c, a.output)
                return 0
            except Exception as exc:
                import torch
                status = "OOM" if isinstance(exc, torch.OutOfMemoryError) else (
                    "UNSTABLE_WARMUP" if "UNSTABLE_WARMUP" in str(exc) else "FAILED")
                write_json(a.output / "run.json", dict(status=status, mode=a.mode, task=a.task, device=a.device,
                           batch_size=c["batch_sizes"][0], cfg_scale=c["cfg_scales"][0],
                           error=str(exc), traceback=traceback.format_exc()))
                traceback.print_exc()
                return 3 if status == "OOM" else 1
        return run_matrix(a, c)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"native: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Pinned public assets and source provenance for the native NCM benchmark.

No downloads happen at import time. Asset preparation is explicit and bounded.
"""
from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
import sys

from benchmarks.core import digest, git_info, write_json

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "upstream/ncm-native"
SOURCE_SHA = "af2cf6f63d4b4a1f8b0906a16388d6753f240992"
CHECKPOINT_SHA = "171e156fdf51d73e5013087e8eb45eb68c31fd39"
DATA_SHA = "03000aa19966439de99c85a58c8e3d2f895a70ee"
LOCK = ROOT / "artifacts/native/assets.lock.json"
TASKS = ("wmt14", "xsum", "lm1b-small")
TOKENIZERS = {
    "wmt14": ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca",
              "artifacts/qwen3-0.6b-tokenizer", ("tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json")),
    "xsum": ("openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e",
             "artifacts/native/gpt2-tokenizer", ("config.json", "tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json")),
    "lm1b-small": ("google-bert/bert-base-uncased", "86b5e0934494bd15c9632b12f734a8a67f723594",
                   "artifacts/native/bert-tokenizer", ("config.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt")),
}
SCORER = ("openai-community/gpt2-large", "32b71b12589c2f8d625668d2335a01cac3249519",
          "artifacts/native/gpt2-large", ("config.json", "tokenizer.json", "tokenizer_config.json",
                                           "merges.txt", "vocab.json", "model.safetensors"))


def specs(task: str, scorer: bool = False) -> list[dict]:
    if task not in TASKS:
        raise ValueError(f"Unsupported native task: {task}")
    folder = "lm1b/small" if task == "lm1b-small" else task
    names = [f"{folder}/generator.pt", f"{folder}/config.yaml",
             "lm1b/tokenizer.pt" if task == "lm1b-small" else f"{folder}/tokenizer.pt"]
    result = [dict(repo="hazyresearch/ncm-checkpoints", revision=CHECKPOINT_SHA,
                   repo_type="model", filename=n, path="artifacts/" + n) for n in names]
    if task != "lm1b-small":
        data_names = ("sources.pickle", "reference_translations.pickle") if task == "wmt14" else (
            "passages.pickle", "reference_summaries.pickle")
        result += [dict(repo="hazyresearch/ncm-datasets", revision=DATA_SHA, repo_type="dataset",
                        filename=f"{task}/{n}", path=f"data/{task}/{n}") for n in data_names]
    for repo, revision, directory, files in [TOKENIZERS[task]] + ([SCORER] if scorer and task == "lm1b-small" else []):
        result += [dict(repo=repo, revision=revision, repo_type="model", filename=n,
                        path=f"{directory}/{n}") for n in files]
    return result


def source_info() -> dict:
    if not (SOURCE / "utils/generation.py").is_file():
        raise ValueError("Initialize the official source: git submodule update --init upstream/ncm-native")
    info = git_info(SOURCE)
    if "error" in info or info.get("head") != SOURCE_SHA or info.get("status"):
        raise ValueError(f"Official source must be clean at {SOURCE_SHA}: {info}")
    return info


def import_official():
    """Reject module collisions instead of silently importing the historical fork."""
    source_info()
    for name, module in list(sys.modules.items()):
        if name.split(".")[0] in {"models", "tokenization", "utils", "evaluation", "kernels"}:
            path = getattr(module, "__file__", None)
            if path is None or not Path(path).resolve().is_relative_to(SOURCE):
                raise RuntimeError(f"Conflicting upstream import: {name}: {path}; use a fresh process")
    if str(SOURCE) not in sys.path:
        sys.path.insert(0, str(SOURCE))
    module = importlib.import_module("utils.generation")
    if Path(module.__file__).resolve() != SOURCE / "utils/generation.py":
        raise RuntimeError("Wrong official generation module")
    return module


def source_hashes() -> dict[str, str]:
    files = sorted((ROOT / "benchmarks").glob("*.py")) + sorted(SOURCE.rglob("*.py"))
    files += sorted((ROOT / "benchmarks/configs/native").glob("*.json"))
    files += sorted((ROOT / "benchmarks").glob("requirements*.txt"))
    files += sorted((ROOT / "scripts").glob("native*.ps1"))
    return {str(p.relative_to(ROOT)).replace("\\", "/"):
            hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in files}


def verify_assets(task: str, scorer: bool = False) -> dict:
    if not LOCK.is_file():
        raise ValueError("Missing asset lock; run prepare --download to verify pinned public assets")
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    result = {}
    for spec in specs(task, scorer):
        entry = lock.get("files", {}).get(spec["path"])
        path = ROOT / spec["path"]
        if entry is None or any(entry.get(k) != v for k, v in spec.items()):
            raise ValueError(f"Missing or wrong pinned asset entry: {spec['path']}")
        if not path.is_file() or path.stat().st_size != entry["size"] or digest(path) != entry["sha256"]:
            raise ValueError(f"Asset missing or changed: {path}")
        result[spec["path"]] = entry
    return result


def prepare(tasks: list[str], *, download: bool, scorer: bool, max_bytes: int) -> dict:
    """Fetch metadata first; never overwrite a mismatched preexisting asset.

    The cap covers the complete selected assets (even cached files), which is
    deliberately conservative. Only a single weight format is requested.
    """
    selected = {s["path"]: s for t in tasks for s in specs(t, scorer)}
    if not download:
        return {"download": False, "files": [dict(s, exists=(ROOT / s["path"]).is_file())
                                               for s in selected.values()]}
    from huggingface_hub import HfApi, hf_hub_download
    api, repositories = HfApi(), {}
    total = 0
    for spec in selected.values():
        key = spec["repo"], spec["revision"], spec["repo_type"]
        if key not in repositories:
            info = api.repo_info(spec["repo"], revision=spec["revision"],
                                 repo_type=spec["repo_type"], files_metadata=True)
            if info.sha != spec["revision"]:
                raise ValueError(f"Unexpected remote revision: {info.sha}")
            repositories[key] = {f.rfilename: f for f in info.siblings}
        meta = repositories[key][spec["filename"]]
        if meta.size is None:
            raise ValueError(f"Missing remote size: {spec['filename']}")
        total += meta.size
    if total > max_bytes:
        raise ValueError(f"Selected assets total {total} bytes, above cap {max_bytes}")

    lock = json.loads(LOCK.read_text(encoding="utf-8")) if LOCK.exists() else {"schema": 1, "files": {}}
    for spec in selected.values():
        meta = repositories[spec["repo"], spec["revision"], spec["repo_type"]][spec["filename"]]
        path = ROOT / spec["path"]
        if not path.exists():
            # local_dir preserves upstream filenames, so use a repository cache
            # and copy just the requested file to its explicit local location.
            cached = hf_hub_download(spec["repo"], spec["filename"], revision=spec["revision"],
                                     repo_type=spec["repo_type"], cache_dir=ROOT / ".cache/native-hf")
            path.parent.mkdir(parents=True, exist_ok=True)
            import shutil
            shutil.copyfile(cached, path)
        sha = digest(path)
        if meta.lfs is not None:
            expected = meta.lfs.sha256
            matches = sha == expected
        else:
            payload = path.read_bytes()
            expected = meta.blob_id
            matches = hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest() == expected
        if path.stat().st_size != meta.size or not matches:
            raise ValueError(f"Asset differs from pinned upstream; preserved for inspection: {path}")
        lock["files"][spec["path"]] = dict(spec, size=meta.size, sha256=sha, upstream_oid=expected)
        LOCK.parent.mkdir(parents=True, exist_ok=True)
        write_json(LOCK, lock)
    return {"download": True, "selected_bytes": total, "files": len(selected), "lock": str(LOCK)}

"""Thin task adapter around the pinned official generator and reference picker."""
from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
import hashlib
import json
import pickle
from types import SimpleNamespace

import torch
from omegaconf import OmegaConf

from benchmarks.native_assets import ROOT, SOURCE, TOKENIZERS, import_official


def ids_hash(rows: list[list[int]]) -> str:
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def count_tokens(rows, eos, pad, cut_at_eos):
    # LM1B FLM keeps the whole packed sequence, including positions after EOS.
    return sum(sum(t not in (eos, pad) for t in (r[:r.index(eos)] if cut_at_eos and eos in r else r))
               for r in rows)


def rng_state(device):
    return torch.get_rng_state(), torch.cuda.get_rng_state(device) if device.type == "cuda" else None


def restore_rng(state, device):
    torch.set_rng_state(state[0])
    if state[1] is not None:
        torch.cuda.set_rng_state(state[1], device)


def same_rng(a, b):
    return torch.equal(a[0], b[0]) and ((a[1] is None and b[1] is None) or
                                     (a[1] is not None and b[1] is not None and torch.equal(a[1], b[1])))


def cpu_reference(module, config, checkpoint_dir, options):
    """CPU correctness only. Reuse official modules and Generator methods.

    Official Generator.__init__ hardcodes .cuda(); this explicitly marked loader
    mirrors only initialization, never the model's generation algorithm.
    """
    r = module.Generator.__new__(module.Generator)
    r.config, r.options, r.trajectory = deepcopy(config), options, False
    r.checkpoint_dir = checkpoint_dir
    r.config.tokenizer.vqvae.checkpoint_path = str(checkpoint_dir / config.checkpoints.tokenizer)
    r.tokenizer = module.VQVAETokenizer.from_config(r.config.tokenizer)
    codec = r.tokenizer.vqvae.eval()
    r.model = module.NextConceptTransformer(vqvae_local=codec, config=config.model).eval()
    checkpoint = torch.load(checkpoint_dir / config.checkpoints.generator, weights_only=True, map_location="cpu")
    r.model.load_state_dict(checkpoint["model"], strict=True)

    def tensor(spec):
        filename, _, key = str(spec).partition(":")
        if filename != config.checkpoints.generator:
            raise ValueError("Only the pinned generator inference statistics are supported")
        value = checkpoint
        for field in key.split("."):
            value = value[field]
        return value.double()

    g = config.generation
    r.allowance = tensor(g.frequency_allowance) if g.get("frequency_allowance") else None
    r.initial_probabilities = tensor(g.level0_unigram).float() if g.get("level0_unigram") else None
    r.eos, r.pad = r.tokenizer.pre_tokenizer.eos_token_id, r.tokenizer.pre_tokenizer.pad_token_id
    r.cut_at_eos = bool(g.get("cut_at_eos", config.eval.metric != "genppl_flm"))
    r.sampling = dict(temperature=float(g.get("temperature", 1)), top_k=int(g.get("top_k", 1)),
                      top_p=float(g.get("top_p", 0)), cfg_scale=float(g.get("cfg_scale", 0)),
                      cfg_null_eos=r.eos, soft_decisions=bool(g.get("soft_decisions", False)),
                      soft_temperature=float(g.get("soft_temperature", 1)), use_kv_cache=False,
                      return_latent=True, return_trajectory=False)
    adjacency = [float(v) for v in str(g.adjacency_penalty).split(",")] if g.get("adjacency_penalty") else None
    r.pick_tokens = module.make_token_picker(float(g.get("frequency_penalty", 0)),
                                            float(g.get("frequency_deficit", 0)), adjacency, r.allowance)
    r.decoder, r.generate_tokens = codec.decoder, r._generate
    return r


class NativeRuntime:
    def __init__(self, task, device="cuda", cfg_scale=0):
        self.official = import_official()
        self.task, self.device = task, torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Only CUDA measurements or explicit CPU correctness checks are supported")
        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                raise ValueError("CUDA unavailable; run on the Windows RTX 4060, or use check --device cpu")
            self.device = torch.device("cuda", self.device.index or 0)
            torch.cuda.set_device(self.device)
        if cfg_scale not in (0, 1) or (task != "wmt14" and cfg_scale != 0):
            raise ValueError("Only WMT14 permits CFG=1 in this baseline")
        self.config = OmegaConf.load(SOURCE / "config/eval" / f"{task}.yaml")
        self.original_config = OmegaConf.to_container(self.config, resolve=True)
        self.config.generation.cfg_scale = cfg_scale
        self.config.tokenizer.pre_tokenizer.model_id = str(ROOT / TOKENIZERS[task][2])
        self.checkpoint_dir = ROOT / "artifacts" / ("lm1b/small" if task == "lm1b-small" else task)
        self.shipped_config = OmegaConf.to_container(OmegaConf.load(self.checkpoint_dir / "config.yaml"), resolve=True)
        options = SimpleNamespace(compile=False, resize_matmul=False, cuda_graphs=False,
                                  kv_cache=False, precision="fp32")
        if self.device.type == "cpu":
            self.reference = cpu_reference(self.official, self.config, self.checkpoint_dir, options)
        else:
            # This is a single-worker constructor. Restore the global immediately;
            # no upstream files or generator math are changed.
            fuse = self.official.fuse_token_picker
            try:
                self.official.fuse_token_picker = lambda picker, *args: picker
                self.reference = self.official.Generator(self.config, self.checkpoint_dir, options)
            finally:
                self.official.fuse_token_picker = fuse
        r = self.reference
        self.model, self.codec = r.model, r.tokenizer.vqvae
        self.eos, self.pad, self.cut_at_eos = r.eos, r.pad, r.cut_at_eos
        self.prefix_length, self.levels = int(self.config.model.prefix_len), list(map(int, self.model.levels))
        self.initial_probabilities = None if r.initial_probabilities is None else r.initial_probabilities.cpu()
        self.items, self.refs = [], []
        if task != "lm1b-small":
            for dest, filename in ((self.items, self.config.data.test), (self.refs, self.config.data.test_refs)):
                with (ROOT / "data" / task / filename).open("rb") as stream:
                    dest.extend(pickle.load(stream))
            expected = 3003 if task == "wmt14" else 11334
            if len(self.items) != expected or len(self.refs) != expected:
                raise ValueError(f"Incomplete {task} split: {len(self.items)} inputs/{len(self.refs)} refs; expected {expected}")
            if any(not isinstance(ref, str) for ref in self.refs):
                raise ValueError("Conditional references must be complete strings")
        self._picker = r.pick_tokens
        self._versions = self.versions()
        self.assert_native()

    def versions(self):
        return [(id(t), t._version) for m in (self.model, self.codec)
                for t in list(m.parameters()) + list(m.buffers())]

    def assert_native(self):
        r = self.reference
        if any(getattr(r.options, k) for k in ("compile", "resize_matmul", "cuda_graphs", "kv_cache")):
            raise RuntimeError("An inference optimization is enabled")
        if r.options.precision != "fp32" or r.sampling["use_kv_cache"] or r.trajectory:
            raise RuntimeError("Wrong precision, cache or trajectory policy")
        if r.pick_tokens is not self._picker or r.pick_tokens.__code__.co_filename != self.official.__file__:
            raise RuntimeError("Not the official Python reference picker")
        if getattr(r.generate_tokens, "__func__", None) is not self.official.Generator._generate:
            raise RuntimeError("Compiled/captured generation callable")
        if getattr(self.codec.vq, "_fast_resize_enabled", False):
            raise RuntimeError("Resize matmul optimization enabled")
        if any(m.training or hasattr(m, "_orig_mod") for root in (self.model, self.codec) for m in root.modules()):
            raise RuntimeError("Model in training mode or contains compiled modules")
        if any(p.dtype != torch.float32 for root in (self.model, self.codec) for p in root.parameters()):
            raise RuntimeError("Model parameters are not FP32")
        if self.versions() != self._versions or getattr(self.model, "_cfg", None) is not None:
            raise RuntimeError("Model weights/buffers or request state changed")
        if any(b.attn.caching or b.attn.cached_k is not None or b.attn.cached_v is not None
               for b in self.model.transformer.blocks):
            raise RuntimeError("KV state was retained")
        return {"precision": "fp32", "compile": False, "resize_matmul": False,
                "cuda_graphs": False, "kv_cache": False, "picker": "official Python reference",
                "loader": "official CUDA" if self.device.type == "cuda" else "CPU diagnostic initialization"}

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def prefix(self, item):
        ids = self.reference.tokenizer.pre_tokenizer.hf_tokenizer(item)["input_ids"] if isinstance(item, str) else list(item)
        return (ids[:self.prefix_length] + [self.pad] * self.prefix_length)[:self.prefix_length]

    def prepare(self, indices):
        if not indices:
            raise ValueError("Empty batch")
        if self.task == "lm1b-small":
            initial = None
            if self.initial_probabilities is not None:
                initial = torch.multinomial(self.initial_probabilities, len(indices) * self.levels[0],
                                            replacement=True).view(len(indices), self.levels[0])
            return torch.full((len(indices), 1), self.eos, dtype=torch.long), initial
        return torch.tensor([self.prefix(self.items[i]) for i in indices], dtype=torch.long), None

    @torch.inference_mode()
    def run(self, indices, *, capture=False, profiler=None, prepared=None, boundary="text"):
        span = profiler.span if profiler is not None else lambda *a, **k: nullcontext()
        with span("input_prepare", gpu=False):
            prefix, initial = self.prepare(indices) if prepared is None else prepared
        with span("h2d"):
            prefix = prefix.to(self.device)
            initial = None if initial is None else initial.to(self.device)
        with span("generation"):
            codes, latent = self.model.generate(initial, prefix, **self.reference.sampling)
        with span("decoder"):
            logits = self.reference.decoder(latent)
        with span("token_selection"):
            ids = self.reference.pick_tokens(logits)
        with span("d2h"):
            rows = ids.cpu().tolist()
        with span("text_decode", gpu=False):
            texts = [self.reference.decode(row) for row in rows] if boundary == "text" else []
        result = {"ids": rows, "texts": texts}
        if capture:
            result.update(codes=codes.cpu(), latent=latent.cpu())
        return result

    @torch.inference_mode()
    def oracle(self, indices):
        """Call the official Generator._generate, with independent shard-style preparation."""
        r = self.reference
        if self.task == "lm1b-small":
            initial = None if r.initial_probabilities is None else torch.multinomial(
                r.initial_probabilities.cpu(), len(indices) * self.levels[0], replacement=True
            ).view(len(indices), self.levels[0]).to(self.device)
            prefix = torch.full((len(indices), 1), r.eos, dtype=torch.long, device=self.device)
        else:
            rows = []
            for i in indices:
                item = self.items[i]
                raw = r.tokenizer.pre_tokenizer.hf_tokenizer(item)["input_ids"] if isinstance(item, str) else list(item)
                rows.append((raw[:self.prefix_length] + [r.pad] * self.prefix_length)[:self.prefix_length])
            prefix, initial = torch.tensor(rows, device=self.device), None
        original = self.model.generate
        captured = {}

        def record(*args, **kwargs):
            codes, latent = original(*args, **kwargs)
            captured.update(codes=codes, latent=latent)
            return codes, latent

        self.model.generate = record
        try:
            ids = r.generate_tokens(prefix, initial).cpu().tolist()
        finally:
            del self.model.generate
        return dict(ids=ids, texts=[r.decode(row) for row in ids],
                    codes=captured["codes"].cpu(), latent=captured["latent"].cpu())

    def parity(self, batches, seed):
        torch.manual_seed(seed)
        hashes = []
        max_error = 0.0
        for indices in batches:
            before = rng_state(self.device)
            actual = self.run(indices, capture=True)
            after = rng_state(self.device)
            restore_rng(before, self.device)
            expected = self.oracle(indices)
            if not same_rng(after, rng_state(self.device)):
                raise RuntimeError(f"RNG consumption differs from official reference: {indices}")
            if actual["ids"] != expected["ids"] or actual["texts"] != expected["texts"]:
                raise RuntimeError(f"Final outputs differ from official reference: {indices}")
            if not torch.equal(actual["codes"], expected["codes"]):
                raise RuntimeError(f"Codes differ from official reference: {indices}")
            if not torch.isfinite(actual["latent"]).all():
                raise RuntimeError(f"Non-finite latent: {indices}")
            torch.testing.assert_close(actual["latent"], expected["latent"], atol=1e-5, rtol=1e-4)
            max_error = max(max_error, (actual["latent"] - expected["latent"]).abs().max().item())
            hashes.append(ids_hash(expected["ids"]))
        self.assert_native()
        return {"status": "PASS", "samples": sum(map(len, batches)), "max_latent_error": max_error,
                "batch_hashes": hashes, "rng_equal": True}

    def input_metadata(self, count):
        if self.task == "lm1b-small":
            return {"selection": "unconditional", "samples": count, "prefix_length": 1}
        lengths = [len(self.reference.tokenizer.pre_tokenizer.hf_tokenizer(s)["input_ids"])
                   if isinstance(s, str) else len(s) for s in self.items[:count]]
        return {"selection": "first N in official stored order", "indices": list(range(count)),
                "samples": count, "full_split": len(self.items), "raw_input_lengths": lengths,
                "prefix_length": self.prefix_length, "truncated_inputs": sum(n > self.prefix_length for n in lengths),
                "input_format": "strings" if self.task == "wmt14" else "pretokenized rows (may contain target slots)"}

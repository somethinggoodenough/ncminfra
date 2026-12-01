"""Separate, removable CUDA-event instrumentation of the official eager path."""
from contextlib import contextmanager
import time

import torch


class NativeProfiler:
    def __init__(self, runtime):
        self.runtime = runtime
        self.cuda = runtime.device.type == "cuda"
        self.records, self.active, self.handles, self.restorations = [], [], [], []
        self.stack_levels = list(range(int(runtime.initial_probabilities is not None), len(runtime.levels)))
        self.stack_index, self.level = 0, self.stack_levels[0]

    @contextmanager
    def span(self, name, gpu=True, **metadata):
        start, end = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) if gpu and self.cuda else (None, None)
        index = len(self.records)
        row = dict(name=name, parent=self.active[-1] if self.active else None, **metadata)
        self.records.append(row)
        self.active.append(index)
        if start is not None:
            start.record()
        began = time.perf_counter_ns()
        try:
            yield
        finally:
            row["cpu_enqueue_ms" if start is not None else "cpu_ms"] = (time.perf_counter_ns() - began) / 1e6
            if end is not None:
                end.record()
            row["events"] = (start, end)
            if self.active.pop() != index:
                raise RuntimeError("Misnested native profile spans")

    def wrap(self, obj, name, label):
        had = name in obj.__dict__
        prior, original = obj.__dict__.get(name), getattr(obj, name)

        def wrapper(*args, **kwargs):
            with self.span(label(*args, **kwargs)):
                return original(*args, **kwargs)

        setattr(obj, name, wrapper)
        self.restorations.append((obj, name, had, prior))

    def module_span(self, module, label):
        contexts = []

        def before(_module, args):
            ctx = self.span(label(), input_shape=list(args[0].shape))
            ctx.__enter__()
            contexts.append(ctx)

        def after(_module, _args, _result):
            contexts.pop().__exit__(None, None, None)

        self.handles.extend([module.register_forward_pre_hook(before),
                             module.register_forward_hook(after, always_call=True)])

    def __enter__(self):
        model = self.runtime.model
        stack = []

        def before(_module, args):
            if self.stack_index >= len(self.stack_levels):
                raise RuntimeError("Unexpected extra transformer stack")
            self.level = self.stack_levels[self.stack_index]
            self.stack_index += 1
            ctx = self.span(f"level_{self.level}.stack", input_shape=list(args[0].shape))
            ctx.__enter__()
            stack.append(ctx)

        def after(_module, _args, _result):
            if stack:
                stack.pop().__exit__(None, None, None)

        def failed_block(module, args, result):
            # A failure in a middle block never reaches the last block's hook.
            # Close this span before the enclosing generation context unwinds.
            if result is None:
                after(module, args, result)

        self.handles.extend([model.transformer.blocks[0].register_forward_pre_hook(before),
                             model.transformer.blocks[-1].register_forward_hook(after, always_call=True)])
        self.handles.extend(block.register_forward_hook(failed_block, always_call=True)
                            for block in model.transformer.blocks)
        self.wrap(model, "_sample_level", lambda *a, **k: f"level_{self.level}.sampling")
        self.wrap(model, "_soft_code_embedding", lambda *a, **k: f"level_{self.level}.soft_embedding")
        self.wrap(self.runtime.codec.vq, "get_next_autoregressive_input",
                  lambda level, *a, **k: f"level_{level}.latent_update")
        heads = [model.lm_heads[i] for i in range(len(model.lm_heads))]
        if getattr(model, "lm_head_l0", None) is not None:
            heads.append(model.lm_head_l0)
        for head in {id(h): h for h in heads}.values():
            self.module_span(head, lambda: f"level_{self.level}.head")
        self.module_span(model.transformer.ln_f, lambda: f"level_{self.level}.final_norm")
        self.module_span(self.runtime.codec.encoder.wte, lambda: "prompt_embedding")
        return self

    def __exit__(self, *_):
        for handle in self.handles:
            handle.remove()
        for obj, name, had, prior in reversed(self.restorations):
            if had:
                setattr(obj, name, prior)
            else:
                delattr(obj, name)

    def result(self):
        self.runtime.sync()
        if self.active or self.stack_index != len(self.stack_levels):
            raise RuntimeError(f"Incomplete profile: stacks {self.stack_index}/{len(self.stack_levels)}")
        result = []
        for record in self.records:
            row = {k: v for k, v in record.items() if k != "events"}
            start, end = record["events"]
            if start is not None:
                row["gpu_span_ms"] = start.elapsed_time(end)
            result.append(row)
        return {"spans": result, "transformer_forwards": self.stack_index,
                "hierarchy_levels": len(self.runtime.levels),
                "note": "Nested spans are not additive; CUDA spans include stream gaps, not kernel-only time"}

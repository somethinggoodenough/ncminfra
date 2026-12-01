"""Statistics and task quality scoring, isolated from generation processes."""
from collections import Counter
import math
import statistics

from benchmarks.core import mean_std, percentile


def summarize_window(batch_rows, seconds, expected):
    if seconds <= 0 or not math.isfinite(seconds):
        raise ValueError("Invalid window duration")
    completed = sum(row["completed"] for row in batch_rows)
    failures = expected - completed
    if completed < 0 or failures < 0:
        raise ValueError("Invalid completion counts")
    latencies = [row["latency_ms"] for row in batch_rows if row["completed"] > 0]
    return dict(seconds=seconds, expected=expected, completed=completed, failures=failures,
                complete=failures == 0, sequences_per_second=completed / seconds,
                tokens_per_second=sum(row["tokens"] for row in batch_rows) / seconds,
                output_positions_per_second=sum(row["positions"] for row in batch_rows) / seconds,
                batch_latency_p50_ms=percentile(latencies, .5) if latencies else None,
                batch_latency_p95_ms=percentile(latencies, .95) if latencies else None,
                latency_observations=len(latencies), latency_unit="batch completion, not latency divided by batch size")


def aggregate_windows(windows):
    if not windows or any(not row["complete"] for row in windows):
        raise ValueError("Only complete windows may be aggregated")
    return {key: mean_std([row[key] for row in windows]) for key in
            ("sequences_per_second", "tokens_per_second", "batch_latency_p50_ms", "batch_latency_p95_ms")}


def validate_samples(rows, task, expected_per_seed, seeds):
    expected = {(seed, i) for seed in seeds for i in range(expected_per_seed)}
    actual = [(r["seed"], r["index"]) for r in rows]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError("Missing, duplicate or unexpected sample indices/seeds")
    for row in rows:
        if not isinstance(row["text"], str) or not isinstance(row["ids"], list) or not row["ids"]:
            raise ValueError("Malformed generation row")
        if any(type(t) is not int or t < 0 for t in row["ids"]):
            raise ValueError("Malformed output token IDs")
        if task != "lm1b-small" and not isinstance(row.get("reference"), str):
            raise ValueError("Missing full reference text")


def conditional_quality(task, rows):
    hyps, refs = [r["text"] for r in rows], [r["reference"] for r in rows]
    if task == "wmt14":
        from sacrebleu.metrics import BLEU, CHRF
        bleu, lower, chrf = BLEU(), BLEU(lowercase=True), CHRF()
        result = {"bleu": bleu.corpus_score(hyps, [refs]).score,
                  "bleu_lowercase": lower.corpus_score(hyps, [refs]).score,
                  "chrf": chrf.corpus_score(hyps, [refs]).score,
                  "bleu_signature": str(bleu.get_signature()),
                  "bleu_lowercase_signature": str(lower.get_signature()),
                  "chrf_signature": str(chrf.get_signature())}
    elif task == "xsum":
        from rouge_score.rouge_scorer import RougeScorer
        scorer = RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        values = [scorer.score(ref, hyp) for ref, hyp in zip(refs, hyps)]
        result = {name: 100 * statistics.mean(v[name].fmeasure for v in values)
                  for name in ("rouge1", "rouge2", "rougeL")}
        result["protocol"] = "mean F-measure, use_stemmer=True; ROUGE only, no XSum scorer model"
    else:
        raise ValueError(task)
    result.update(samples=len(rows), length_ratio=sum(len(s.split()) for s in hyps) /
                  max(1, sum(len(s.split()) for s in refs)),
                  empty_outputs=sum(not s.strip() for s in hyps))
    return result


def flm_valid_mask(ids, eos):
    """Pinned upstream FLM rule, including its first-EOS convention.

    Kept explicit and tested; do not silently replace this with attention_mask.
    """
    first_eos = (ids == eos).cumsum(-1) == 1
    return first_eos[..., 1:] | (ids != eos)[..., 1:]


def flm_quality(rows, device, batch_size=16):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from benchmarks.native_assets import ROOT, SCORER, TOKENIZERS, verify_assets
    verify_assets("lm1b-small", scorer=True)
    gen_tok = AutoTokenizer.from_pretrained(ROOT / TOKENIZERS["lm1b-small"][2], local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(ROOT / SCORER[2], local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(ROOT / SCORER[2], local_files_only=True,
                                               torch_dtype=torch.float32).to(device).eval()
    per_seed = []
    with torch.inference_mode():
        for seed in dict.fromkeys(r["seed"] for r in rows):
            group = [r for r in rows if r["seed"] == seed]
            # Match upstream: decode BERT raw IDs with specials kept, tokenize
            # and pad the complete seed group before scoring it in microbatches.
            texts = gen_tok.batch_decode([r["ids"] for r in group])
            enc = tokenizer(texts, return_tensors="pt", return_token_type_ids=False,
                            truncation=True, padding=True, max_length=128)
            nll_sum, tokens = 0.0, 0
            for start in range(0, len(group), batch_size):
                ids = enc["input_ids"][start:start + batch_size].to(device)
                mask = enc["attention_mask"][start:start + batch_size].to(device)
                logits = model(ids, attention_mask=mask)[0].transpose(-1, -2)
                loss = F.cross_entropy(logits[..., :-1], ids[..., 1:], reduction="none")
                valid = flm_valid_mask(ids, tokenizer.eos_token_id)
                nll_sum += (loss * valid).sum().item()
                tokens += valid.sum().item()
            if tokens == 0 or not math.isfinite(nll_sum):
                raise ValueError("No finite scored tokens")
            entropies = []
            for row in group:
                ids = torch.tensor(row["ids"])
                counts = torch.unique(ids, return_counts=True)[1].float()
                entropies.append(torch.special.entr(counts / ids.numel()).sum().item())
            per_seed.append(dict(seed=seed, samples=len(group), nll_sum=nll_sum, scored_tokens=tokens,
                                 gen_ppl=math.exp(nll_sum / tokens), entropy=statistics.mean(entropies)))
    ppls = [r["gen_ppl"] for r in per_seed]
    return dict(protocol="pinned upstream genppl_flm: first 128 GPT-2 tokens, raw BERT IDs with specials",
                per_seed=per_seed, gen_ppl=statistics.mean(ppls),
                gen_ppl_std=statistics.stdev(ppls) if len(ppls) > 1 else 0,
                entropy=statistics.mean(r["entropy"] for r in per_seed), samples=len(rows))

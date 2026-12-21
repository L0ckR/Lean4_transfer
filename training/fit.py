"""One LoRA fit and greedy, grammar-constrained evaluation of the paper's 501 questions."""

import argparse
import csv
import math
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from decode import CAP, Syntax, decode, layers, prompt
from inputs import answer_key, dump, load_data, parse_formula, sha
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

MICRO = 4
GROUP = 8
BASE = "Qwen/Qwen3-0.6B"
REV = "c1899de289a04d12100db370d81485cdf75e47ca"


def line(*parts):
    print(time.strftime("%H:%M:%S", time.gmtime()), *parts, flush=True)


def attach(base, seed):
    torch.manual_seed(seed)
    spec = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(base, spec)
    assert all(("lora_" in k) == p.requires_grad for k, p in model.named_parameters())
    assert all(p.dtype == torch.float32 for p in model.parameters() if p.requires_grad)
    return model


def train_inputs(tok, rows):
    examples = []
    for r in rows:
        messages = r["messages"]
        assert messages[-1]["role"] == "assistant"
        x = prompt(tok, messages[:-1])
        y = tok.encode(messages[-1]["content"], add_special_tokens=False) + [tok.eos_token_id]
        assert 1 < len(x) and 1 < len(y) <= CAP and len(x) + len(y) < 1024
        examples.append((r["id"], x, y))
    return examples


def loss(model, part, pad):
    net, head = layers(model)
    device = head.weight.device
    x = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(p + a[:-1]) for _, p, a in part], batch_first=True, padding_value=pad
    )
    ids = x.to(device)
    attn = (ids != pad).long()
    h = net(input_ids=ids, attention_mask=attn, use_cache=False, return_dict=True).last_hidden_state
    answer_states = torch.cat(
        [h[j, len(p) - 1 : len(p) - 1 + len(a)] for j, (_, p, a) in enumerate(part)]
    )
    labels = torch.tensor([k for _, _, y in part for k in y], device=device)
    logits = head(answer_states)
    return torch.nn.functional.cross_entropy(logits.float(), labels, reduction="sum")


def learn(model, examples, pad, tag, seed, micro=MICRO):
    active = [p for p in model.parameters() if p.requires_grad]
    device = active[0].device
    torch.manual_seed(seed)
    model.train()
    optimizer = torch.optim.AdamW(active, lr=1e-4, weight_decay=0.0)
    scaler = torch.amp.GradScaler(
        "cuda", init_scale=128, growth_interval=5000, enabled=device.type == "cuda"
    )
    records = []
    start = time.monotonic()
    for i in range(0, len(examples), GROUP):
        chunk = examples[i : i + GROUP]
        count = sum(len(y) for _, _, y in chunk)
        for retry in range(13):
            optimizer.zero_grad(set_to_none=True)
            total = torch.zeros((), device=device)
            for j in range(0, len(chunk), micro):
                objective = loss(model, chunk[j : j + micro], pad) / count
                total += objective.detach()
                scaler.scale(objective).backward()
            scaler.unscale_(optimizer)
            norm = float(torch.nn.utils.clip_grad_norm_(active, 1.0, error_if_nonfinite=False))
            assert math.isfinite(float(total)), "non-finite training loss"
            if not math.isfinite(norm):
                assert device.type == "cuda" and retry < 12, "gradient overflow"
                scaler.update(new_scale=scaler.get_scale() / 2)
                continue
            scaler.step(optimizer)
            scaler.update()
            break
        records.append(
            {
                "step": len(records) + 1,
                "examples": len(chunk),
                "targets": count,
                "loss": float(total),
                "norm": norm,
                "retries": retry,
                "seconds": time.monotonic() - start,
                "order": sha(dump([uid for uid, _, _ in chunk])),
            }
        )
        if i == 0 or len(records) % 25 == 0 or i + GROUP >= len(examples):
            line(
                seed,
                tag,
                "update",
                len(records),
                "loss",
                round(float(total), 5),
                "elapsed",
                round(records[-1]["seconds"], 1),
                "retries",
                retry,
            )
    optimizer.zero_grad(set_to_none=True)
    assert all(int(s["step"]) == len(records) for s in optimizer.state.values())
    return records


SEEDS = (31, 37, 41, 43, 47, 53, 59, 61)
COUNTS = {"proof": 8878, "point": 9279}


def inputs(tok, train):
    """Match every batch's ordered IDs and target count against the original 2,256 updates."""
    digest = {}
    data = {}
    for arm, rows in train.items():
        encoded = train_inputs(tok, rows)
        assert sum(len(y) for _, _, y in encoded) == COUNTS[arm]
        for seed in SEEDS:
            examples = sorted(encoded, key=lambda x: sha(f"order|{seed}|{x[0]}".encode()))
            data[arm, seed] = examples
            batches = [examples[i : i + GROUP] for i in range(0, len(examples), GROUP)]
            digest[f"{arm}-{seed}"] = sha(
                dump(
                    [
                        (sha(dump([uid for uid, _, _ in b])), sum(len(y) for _, _, y in b))
                        for b in batches
                    ]
                )
            )
    assert sha(dump(digest)) == "7dc1eb4334420a2bca85b88d7fb44debc8c777ee83113218efec1e1639478613"
    return data


def batches(tok, queries):
    # The original length-sorted decode also included unrelated panels. Retain the
    # shape and row placement without shipping any prompts from those panels.
    groups = {}
    for q in queries:
        group = groups.setdefault(q["batch"], [None] * q["size"])
        assert group[q["slot"]] is None
        tokens = prompt(tok, q["messages"])
        assert len(tokens) <= q["width"]
        group[q["slot"]] = {"row": q["row"], "dim": q["dim"], "tokens": tokens, "width": q["width"]}
    for _, group in sorted(groups.items()):
        (width,) = {q["width"] for q in group if q}
        filler = {"row": None, "dim": 1, "tokens": [0] * width}
        batch = [q or filler for q in group]
        assert max(len(q["tokens"]) for q in batch) == width
        yield batch


def predict(net, syntax, groups, arm, seed):
    rows = []
    for group in groups:
        for q, (raw, _, _) in zip(group, decode(net, syntax, group), strict=True):
            if q["row"] is not None:
                rows.append((q["row"], arm, seed, parse_formula(raw, q["dim"])))
    assert len(rows) == 501
    return sorted(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["check", "base", "proof", "point"])
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--data-dir", type=Path, help="Local directory with both original Parquet files")
    parser.add_argument(
        "--model-dir", type=Path, help="Local directory containing the pinned Qwen snapshot"
    )
    args = parser.parse_args()
    if (args.arm in COUNTS) != (args.seed is not None):
        parser.error("--seed is required only for proof or point")
    if args.arm != "check" and not torch.cuda.is_available():
        parser.error("Use an NVIDIA GPU for fitting/decoding, or run check on CPU")
    source = args.model_dir or BASE
    kwargs = {"local_files_only": True} if args.model_dir else {"revision": REV}
    tok = AutoTokenizer.from_pretrained(source, **kwargs)
    syntax = Syntax(tok)
    assert (
        len(syntax.ids) == 223
        and sha(dump(syntax.names)) == "bb12f4eb664b922b32cfb787b359f1e311727e898050248081cd92472bf0447b"
    )
    train, queries = load_data(args.data_dir)
    examples = inputs(tok, train)
    groups = list(batches(tok, queries))
    line("OK: 2 x 1128 examples, 2256 batches, 501 queries, 223 grammar tokens")
    if args.arm == "check":
        answer_key(queries, args.data_dir)
        line("OK: 501 answer keys")
        return
    seed = args.seed or 17  # Original generator without LoRA was evaluated once in the pilot.
    dest = args.out / f"{args.arm}-{args.seed or 0}"
    dest.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    net = attach(
        AutoModelForCausalLM.from_pretrained(
            source, **kwargs, dtype=torch.float16, attn_implementation="sdpa"
        ).to("cuda"),
        seed,
    )
    if args.seed:
        log = learn(net, examples[args.arm, seed], tok.pad_token_id, args.arm, seed)
        assert len(log) == 141
        (dest / "train.jsonl").write_bytes(b"".join(map(dump, log)))
        net.save_pretrained(dest / "adapter", save_embedding_layers=False)
    with net.disable_adapter() if not args.seed else nullcontext():
        rows = predict(net, syntax, groups, args.arm, args.seed or 0)
    keys = answer_key(queries, args.data_dir)
    with (dest / "predictions.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["row", "model", "seed", "rpn", "values", "answer"])
        writer.writerows((*row, *keys[row[0]]) for row in rows)
    line("Saved", dest)


if __name__ == "__main__":
    main()

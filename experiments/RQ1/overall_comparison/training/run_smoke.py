"""CPU-only, Train/Dev-only smoke test for three category-conditioned baselines."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import psutil
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel

HERE = Path(__file__).resolve().parent
DATA = HERE / "tokenized"
sys.path.insert(0, str(DATA))
from dataset_reader import load_supervised, restore_span

KINDS = ("language_error", "lexical", "pragmatic", "semantic", "syntactic", "syntax")
MODELS = {"bert_crf": "bert", "roberta_crf": "roberta", "spanbert": "spanbert"}
TAGS = {kind: code for kind, code in zip(KINDS, ("Err", "Lex", "Prag", "Sem", "Syn", "Gram"))}


class LinearChainCRF(nn.Module):
    """O/B/I CRF with legal BIO starts and transitions."""

    def __init__(self):
        super().__init__()
        self.transitions = nn.Parameter(torch.zeros(3, 3))
        self.start = nn.Parameter(torch.zeros(3))
        self.end = nn.Parameter(torch.zeros(3))
        self.register_buffer("start_invalid", torch.tensor([False, False, True]))
        self.register_buffer("transition_invalid", torch.tensor([[False, False, True],
                                                                  [False, False, False],
                                                                  [False, False, False]]))

    def constraints(self):
        return (self.start.masked_fill(self.start_invalid, -1e4),
                self.transitions.masked_fill(self.transition_invalid, -1e4))

    def loss(self, emissions, tags):
        start, transitions = self.constraints()
        score = start + emissions[0]
        for row in emissions[1:]:
            score = torch.logsumexp(score[:, None] + transitions, dim=0) + row
        norm = torch.logsumexp(score + self.end, dim=0)
        gold = start[tags[0]] + emissions[0, tags[0]] + self.end[tags[-1]]
        if len(tags) > 1:
            gold = gold + (emissions[1:].gather(1, tags[1:, None]).squeeze(1)
                           + transitions[tags[:-1], tags[1:]]).sum()
        return norm - gold

    def decode(self, emissions):
        start, transitions = self.constraints()
        score = start + emissions[0]
        parents = []
        for row in emissions[1:]:
            value, parent = (score[:, None] + transitions).max(dim=0)
            score = value + row
            parents.append(parent)
        tags = [int((score + self.end).argmax())]
        for parent in reversed(parents):
            tags.append(int(parent[tags[-1]]))
        return list(reversed(tags))


def bio_intervals(tags):
    result, start = [], None
    for i, tag in enumerate([*tags, 0]):
        if tag != 2 and start is not None:
            result.append((start, i))
            start = None
        if tag == 1:
            start = i
        elif tag == 2 and start is None:
            raise ValueError("Illegal BIO sequence")
    return result


def select_spans(scores, limit=8):
    proposed = [(float(scores[i, j]), i, j + 1)
                for i, j in (scores >= 0).nonzero().tolist() if i <= j]
    result = []
    for _, start, end in sorted(proposed, key=lambda x: (-x[0], x[1], x[2])):
        if all(end <= a or b <= start for a, b in result):
            result.append((start, end))
            if len(result) == limit:
                break
    return sorted(result)


class CategoryConditioned(nn.Module):
    def __init__(self, encoder, span_head):
        super().__init__()
        self.encoder = encoder
        width = encoder.config.hidden_size
        self.categories = nn.Embedding(len(KINDS), width)
        nn.init.normal_(self.categories.weight, std=0.02)
        if span_head:
            self.start_projection = nn.Linear(width, 64)
            self.end_projection = nn.Linear(width, 64)
            self.span_bias = nn.Parameter(torch.tensor(0.0))
        else:
            self.emissions = nn.Linear(width, 3)
            self.crf = LinearChainCRF()
        self.span_head = span_head

    def forward(self, input_ids, attention, category, positions=None):
        # Same additive condition before contextualization for all encoders.
        word = self.encoder.get_input_embeddings()(input_ids)
        embeddings = word + self.categories(category)[:, None, :] * attention[:, :, None]
        kwargs = {"inputs_embeds": embeddings, "attention_mask": attention}
        if positions is not None:
            kwargs["position_ids"] = positions
        hidden = self.encoder(**kwargs).last_hidden_state
        if self.span_head:
            return self.start_projection(hidden) @ self.end_projection(hidden).transpose(1, 2) / 8 + self.span_bias
        return self.emissions(hidden)


def batch_input(rows, config):
    length = max(len(r["input_ids"]) for r in rows)
    size = len(rows)
    pad = config.pad_token_id
    ids = torch.full((size, length), pad, dtype=torch.long)
    attention = torch.zeros_like(ids)
    content = []
    for i, r in enumerate(rows):
        ids[i, :len(r["input_ids"])] = torch.tensor(r["input_ids"])
        attention[i, :len(r["input_ids"])] = 1
        # Decode only actual tokens with a nonempty offset, while keeping specials in the encoder.
        content.append([j for j, (special, (a, b)) in enumerate(zip(r["special_tokens_mask"], r["offset_mapping"]))
                        if not special and a < b])
    # RoBERTa otherwise cannot infer padding-aware positions from inputs_embeds.
    positions = ((ids != pad).long().cumsum(1) * (ids != pad) + pad
                 if config.model_type == "roberta" else None)
    category = torch.tensor([KINDS.index(r["known_category"]) for r in rows])
    return (ids, attention, category, positions), content


def compute_loss(model, output, rows, content):
    losses = []
    for i, (row, indices) in enumerate(zip(rows, content)):
        if model.span_head:
            lookup = {full: short for short, full in enumerate(indices)}
            scores = output[i][indices][:, indices]
            valid = torch.ones_like(scores, dtype=torch.bool).triu()
            target = torch.zeros_like(scores)
            for a, b, kind in row["span_labels"]:
                if kind != row["known_category"] or not all(k in lookup for k in range(a, b)):
                    raise ValueError("Span label incompatible with category or available offsets")
                target[lookup[a], lookup[b - 1]] = 1
            losses.append(F.binary_cross_entropy_with_logits(scores[valid], target[valid]))
        else:
            code = TAGS[row["known_category"]]
            mapping = {"O": 0, f"B-{code}": 1, f"I-{code}": 2}
            if any(tag not in (None, "O") for j, tag in enumerate(row["bio_tags"]) if j not in indices):
                raise ValueError("BIO label was masked")
            labels = torch.tensor([mapping[row["bio_tags"][k]] for k in indices])
            losses.append(model.crf.loss(output[i, indices], labels) / len(indices))
    return torch.stack(losses).mean()


def predict(model, output, rows, content):
    predictions = []
    for i, (row, indices) in enumerate(zip(rows, content)):
        if model.span_head:
            runs = select_spans(output[i][indices][:, indices])
        else:
            runs = bio_intervals(model.crf.decode(output[i, indices]))
        bounds = [restore_span(row, indices[a], indices[b - 1] + 1) for a, b in runs]
        predictions.append({"sample_id": row["sample_id"], "prediction": [
            {"char_start": a, "char_end": b, "text": row["text"][a:b],
             "type": row["known_category"]} for a, b in bounds]})
    return predictions


def choose(rows, n):
    singles = [r for r in rows if len(r["gold_spans"]) == 1]
    singles = list({r["known_category"]: r for r in reversed(singles)}.values())
    multi = [r for r in rows if len(r["gold_spans"]) > 1]
    return (multi[:2] + singles)[:n]


def fixtures():
    crf = LinearChainCRF()
    logits = torch.full((7, 3), -9.0)
    codes = [0, 1, 2, 0, 1, 0, 0]
    logits[torch.arange(7), torch.tensor(codes)] = 9
    expected = [(1, 3), (4, 5)]
    assert bio_intervals(crf.decode(logits)) == expected
    scores = torch.full((7, 7), -9.0)
    scores[1, 2], scores[4, 4] = 9, 8
    assert select_spans(scores) == expected
    return {"crf_two_spans": expected, "span_head_two_spans": expected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    args = parser.parse_args()
    settings = json.loads(args.config.read_text(encoding="utf-8-sig"))
    torch.set_num_threads(settings["threads"])
    torch.manual_seed(settings["seed"])
    train = choose(list(load_supervised(args.model, "train")), settings["train_examples"])
    dev = choose(list(load_supervised(args.model, "dev")), settings["dev_examples"])
    weights = HERE / "weights" / MODELS[args.model]
    encoder, loading = AutoModel.from_pretrained(weights, local_files_only=True,
                                                add_pooling_layer=False, output_loading_info=True)
    # Some pretraining checkpoints omit pooler or carry separate MLM heads. Encoder tensors must load.
    if loading["missing_keys"] or loading["mismatched_keys"]:
        raise ValueError(f"Encoder weights not loaded: {loading}")
    model = CategoryConditioned(encoder, args.model == "spanbert")
    process = psutil.Process()
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"])
    loss_values = []
    timer = time.perf_counter()
    batch_size = settings["batch_size"]
    model.train()
    for start in range(0, len(train), batch_size):
        rows = train[start:start + batch_size]
        inputs, content = batch_input(rows, encoder.config)
        optimizer.zero_grad(set_to_none=True)
        output = model(*inputs)
        loss = compute_loss(model, output, rows, content)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite loss")
        loss.backward()
        for param in (model.categories.weight, encoder.get_input_embeddings().weight):
            if param.grad is None or not torch.isfinite(param.grad).all() or not param.grad.abs().max() > 0:
                raise FloatingPointError("Expected finite nonzero gradients")
        optimizer.step()
        loss_values.append(float(loss.detach()))
    seconds = time.perf_counter() - timer
    model.eval()
    with torch.no_grad():
        inputs, content = batch_input(dev, encoder.config)
        output = model(*inputs)
        dev_loss = float(compute_loss(model, output, dev, content))
        if not torch.isfinite(torch.tensor(dev_loss)):
            raise FloatingPointError("Nonfinite dev loss")
        dev_predictions = predict(model, output, dev, content)
        # Re-decode saved Dev labels independently as a coordinate-control check.
        for row in dev:
            spans = [x[:2] for x in row["span_labels"]] if model.span_head else bio_intervals(
                [0 if t in (None, "O") else 1 if t.startswith("B-") else 2 for t in row["bio_tags"]])
            if sorted(restore_span(row, a, b) for a, b in spans) != sorted(
                    (r["char_start"], r["char_end"]) for r in row["gold_spans"]):
                raise ValueError("Dev coordinate-control round trip failed")
    mem = process.memory_info()
    weights_file = next(p for p in weights.iterdir() if p.name in ("model.safetensors", "pytorch_model.bin"))
    result = {"model": args.model, "encoder": type(encoder).__name__,
              "layers": encoder.config.num_hidden_layers, "hidden": encoder.config.hidden_size,
              "parameters": sum(p.numel() for p in model.parameters()),
              "weight_file_sha256": hashlib.file_digest(weights_file.open("rb"), "sha256").hexdigest(),
              "config": settings, "train_ids": [r["sample_id"] for r in train], "dev_ids": [r["sample_id"] for r in dev],
              "loss": loss_values, "dev_loss": dev_loss, "epoch_seconds": seconds,
              "process_peak_working_set": getattr(mem, "peak_wset", None),
              "status": {"forward": True, "backward": True, "optimizer_updates": len(loss_values),
                         "loss_all_finite": True, "dev_gold_roundtrip": True},
              "dev_predictions": dev_predictions, "decoder_fixtures": fixtures()}
    output = HERE / f"{args.model}_result.json"
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps({k: result[k] for k in ("model", "loss", "epoch_seconds", "process_peak_working_set")}), flush=True)


if __name__ == "__main__":
    main()



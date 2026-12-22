
"""Restore the formal nested cohorts and optionally run the shared RQ1 trainer."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
TRAINER = HERE.parents[1] / "RQ1/overall_comparison/training"
sys.path.insert(0, str(TRAINER))
import common


def cohorts(protocol):
    members = {int(size): ids for size, ids in protocol["assignments"].items()}
    source = common.rows("train")
    indexes = {r["sample_id"]: r for r in source}
    assert list(members) == [135, 270, 405, 540] and len(source) == len(indexes) == 540
    with (HERE / "scale_sampling_manifest.csv").open(encoding="utf-8-sig", newline="") as file:
        entries = list(csv.DictReader(file))
    selected = {}
    previous = set()
    for size, ids in members.items():
        chosen = set(ids)
        ordered = [r for r in source if r["sample_id"] in chosen]
        manifest = [r for r in entries if int(r["train_size"]) == size]
        assert len(chosen) == len(ordered) == len(manifest) == size and previous <= chosen
        assert [r["sample_id"] for r in manifest] == ids == [r["sample_id"] for r in ordered]
        assert [int(r["training_input_order"]) for r in manifest] == list(range(1, size + 1))
        assert {int(r["nested_selection_position"]) for r in manifest} == set(range(1, size + 1))
        selected[size] = ordered
        previous = chosen
    with (HERE / "scale_distribution.csv").open(encoding="utf-8-sig", newline="") as file:
        distribution = list(csv.DictReader(file))
    strata = {size: Counter((r["category"], r["structure"]) for r in subset)
              for size, subset in selected.items()}
    assert all(strata[int(r["train_size"])][r["category"], r["structure"]] == int(r["samples"])
               and strata[540][r["category"], r["structure"]] == int(r["base_samples"]) for r in distribution)
    return selected


def train(output, weights, selected, protocol):
    sys.path.insert(0, str(common.ROOT))
    import torch
    import train_baselines as t
    from label_conversion import load_tokenizer, convert_record

    t.WEIGHTS = weights.resolve()
    data = output / "tokenized"
    t.DATA, t.OUT = data, output
    tokenizers = {}
    for model, short in t.MODELS.items():
        tokenizer = load_tokenizer(short, t.WEIGHTS / short)
        tokenizers[model] = tokenizer
        for split in ("train", "dev", "test"):
            records = []
            if split == "test":
                for row in map(common.feature, common.rows(split)):
                    encoded = tokenizer(row["text"], truncation=False, return_offsets_mapping=True,
                                        return_special_tokens_mask=True)
                    records.append({**row, **{k: encoded[k] for k in
                                   ("input_ids", "offset_mapping", "special_tokens_mask")}})
            else:
                records = [{**row, **convert_record(row, short, tokenizer)} for row in common.refs(split)]
            path = data / model / f"{split}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf8")

    def load(model, split):
        with (data / model / f"{split}.jsonl").open(encoding="utf8") as file:
            yield from map(json.loads, file)

    t.load_supervised = load
    t.load_test_inputs = lambda model: load(model, "test")
    hashes = {p.relative_to(data).as_posix(): common.sha(p) for p in data.rglob("*.jsonl")}
    binding = dict(artifact_sha256=hashes, v2_manifest=common.sha(TRAINER / "data_hashes.json"))
    cfg = t.read(TRAINER / "config.json")
    torch.set_num_threads(cfg["threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)
    t.preflight(cfg, binding)
    assert cfg["span_positive_weight"] == protocol["fixed_span_positive_weight"]

    gold = common.refs("test")
    for model, short in t.MODELS.items():
        for row in gold:
            convert_record(row, short, tokenizers[model])
    common.save(data / "evaluation_only/test_gold.json", gold)
    hashes["evaluation_only/test_gold.json"] = common.sha(data / "evaluation_only/test_gold.json")
    t.load_final_references = lambda: iter(gold)
    for size, subset in selected.items():
        ids = {row["sample_id"] for row in subset}

        def supervised(model, split):
            return (r for r in load(model, split) if split != "train" or r["sample_id"] in ids)

        t.load_supervised = supervised
        for model in t.MODELS:
            for seed in protocol["seeds"]:
                t.OUT = output / str(size) / str(seed)
                t.OUT.mkdir(parents=True, exist_ok=True)
                config = dict(cfg, seed=seed)
                t.train(model, config)
                t.test(model, config, binding)


def main():
    parser = argparse.ArgumentParser(description="Restore the frozen RQ3 train-size cohorts.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, choices=(135, 270, 405, 540), action="append")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--train", action="store_true", help="Explicitly enable local model training.")
    args = parser.parse_args()
    if args.train and not args.weights:
        parser.error("--train requires --weights")
    common.verify()
    protocol = common.read(HERE / "sampling_protocol.json")
    restored = cohorts(protocol)
    sizes = args.size or ([135, 270, 405] if args.train else list(restored))
    args.output.mkdir(parents=True)
    selected = {size: restored[size] for size in sizes}
    for size, entries in selected.items():
        with (args.output / f"train_{size}.csv").open("x", encoding="utf8", newline="") as file:
            out = csv.DictWriter(file, fieldnames=entries[0])
            out.writeheader()
            out.writerows(entries)
    if args.train:
        train(args.output, args.weights, selected, protocol)


if __name__ == "__main__":
    main()


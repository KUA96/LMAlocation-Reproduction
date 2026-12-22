"""Convert reference components in memory, or run a read-only alignment check."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

MODELS = {
    "bert": ("google-bert/bert-base-cased", "cd5ef92a9fb2f889e972770a36d4ed042daf221e", "BERT-CRF"),
    "roberta": ("FacebookAI/roberta-base", "e2da8e2f811d1448a5b465c236feacd80ffbac7b", "RoBERTa-CRF"),
    "spanbert": ("SpanBERT/spanbert-base-cased", "b436fe68816aa04256692ce7e27711bf6be15513", "SpanBERT"),
}
EXPECTED = {
    "bert": {"tokenizer.json": "5b3360be30cdf39081153cf9d30bfb0503c011462fc9f77f097127c83ef0f4d9"},
    "roberta": {"tokenizer.json": "847bbeab6174d66a88898f729d52fa8d355fafe1bea101cf960dd404581df70e"},
    "spanbert": {"vocab.txt": "eeaa9875b23b04b4c54ef759d03db9d1ba1554838f8fb26c5d96fa551df93d02"},
}
CATEGORY_TAGS = {"lexical": "Lex", "syntactic": "Syn", "semantic": "Sem",
                 "pragmatic": "Prag", "syntax": "Gram", "language_error": "Err"}


def load_tokenizer(model, directory):
    import tokenizers
    import transformers
    from transformers import BertTokenizerFast, RobertaTokenizerFast

    if (transformers.__version__, tokenizers.__version__) != ("4.40.2", "0.19.1"):
        raise ValueError("Expected transformers 4.40.2 and tokenizers 0.19.1 as in the alignment audit")
    for name, expected in EXPECTED[model].items():
        path = directory / name
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Artifact differs from audited revision: {path}")
    if model == "spanbert":
        return BertTokenizerFast(vocab_file=str(directory / "vocab.txt"), do_lower_case=False,
                                 model_max_length=512)
    path = str(directory / "tokenizer.json")
    if model == "roberta":
        return RobertaTokenizerFast(tokenizer_file=path, add_prefix_space=False, trim_offsets=True,
                                    model_max_length=512)
    return BertTokenizerFast(tokenizer_file=path, do_lower_case=False, model_max_length=512)


def align_record(record, tokenizer):
    sid, text = record["sample_id"], record["text"]
    encoded = tokenizer(text, truncation=False, padding=False, add_special_tokens=True,
                        return_offsets_mapping=True, return_special_tokens_mask=True, verbose=False)
    offsets = encoded["offset_mapping"]
    specials = encoded["special_tokens_mask"]
    if len(encoded.input_ids) > 512:
        raise ValueError(f"{sid}: sequence longer than 512")
    used = set()
    components = []
    for span in record["gold_spans"]:
        a, b = span["char_start"], span["char_end"]
        label = f"{sid}:{span['component_id']}"
        if not 0 <= a < b <= len(text) or text[a:b] != span["text"]:
            raise ValueError(f"{label}: reference does not round-trip")
        hits = [(i, x, y) for i, ((x, y), special) in enumerate(zip(offsets, specials))
                if not special and x < y and x < b and a < y]
        if not hits or (min(x for _, x, _ in hits), max(y for _, _, y in hits)) != (a, b):
            raise ValueError(f"{label}: character boundary does not align")
        ids = [i for i, _, _ in hits]
        if ids != list(range(ids[0], ids[-1] + 1)) or used.intersection(ids):
            raise ValueError(f"{label}: noncontiguous or shared token positions")
        if any(not text[j].isspace() and not any(x <= j < y for _, x, y in hits) for j in range(a, b)):
            raise ValueError(f"{label}: non-space character was not covered")
        if any(encoded.input_ids[i] == tokenizer.unk_token_id for i in ids):
            raise ValueError(f"{label}: unknown token inside component")
        used.update(ids)
        components.append({**span, "token_start": ids[0], "token_end": ids[-1] + 1,
                           "ambiguity_type": record["gold_type"]})
    return {"sample_id": sid, "input_ids": encoded.input_ids, "offset_mapping": offsets,
            "special_tokens_mask": specials, "components": components}


def convert_record(record, model, tokenizer):
    """Return reference labels in memory; call only on the chosen supervised cohort."""
    output = align_record(record, tokenizer)
    if model in ("bert", "roberta"):
        tags = [None if special else "O" for special in output["special_tokens_mask"]]
        code = CATEGORY_TAGS[record["gold_type"]]
        for component in output["components"]:
            start, end = component["token_start"], component["token_end"]
            tags[start:end] = ["B-" + code] + ["I-" + code] * (end - start - 1)
        output["bio_tags"] = tags
    elif model == "spanbert":
        output["span_labels"] = [(c["token_start"], c["token_end"], c["ambiguity_type"])
                                 for c in output["components"]]
    else:
        raise ValueError(f"Unsupported model: {model}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("tokenizer_root", type=Path, help="Local directories bert, roberta and spanbert")
    args = parser.parse_args()
    with args.dataset.open(encoding="utf-8") as source:
        records = [json.loads(line) for line in source]
    for model in MODELS:
        tokenizer = load_tokenizer(model, args.tokenizer_root / model)
        spans = 0
        for row in records:
            result = align_record(row, tokenizer)
            if len(result["input_ids"]) != row["audit_token_lengths"][model]:
                raise ValueError(f"{row['sample_id']}: {model} length differs from audit")
            spans += len(result["components"])
        print(f"{model}: {len(records)} records, {spans} components verified")


if __name__ == "__main__":
    main()


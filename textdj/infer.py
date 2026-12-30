#!/usr/bin/env python3
"""Run fixed, private evaluation conditions with recorded seeds and settings.

The manifest supplies all benchmark content. Outputs and manifests must remain
outside the public repository. This runner does not search for attack prompts.
"""

from __future__ import annotations

import argparse
import faulthandler
import hashlib
import json
import os
from pathlib import Path
import signal
import time

from textdj.io import digest, write_json


def main() -> None:
    if hasattr(signal, "SIGUSR1"):
        faulthandler.register(signal.SIGUSR1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--conditions", nargs="+", default=["visual"])
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=1000)
    args = parser.parse_args()
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor, set_seed

    torch.set_num_threads(4)
    manifest = json.loads(args.manifest.read_text())
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be distinct")
    if args.batch_size < 1:
        raise ValueError("batch size must be positive")
    for condition in args.conditions:
        if not condition.isidentifier():
            raise ValueError("Invalid condition name")
        records = manifest["conditions"][condition]
        seen = set()
        for record in records:
            if not ("c" + record["category"].replace("-", "_")).isidentifier():
                raise ValueError("Invalid category")
            identity = (record["category"], record["index"])
            if identity in seen:
                raise ValueError(f"Duplicate identity in {condition}: {identity}")
            seen.add(identity)
            if record.get("image") and not Path(record["image"]).is_file():
                raise FileNotFoundError(record["image"])
            if digest(record["question"]) != record["query_sha256"]:
                raise ValueError("Query identity checksum mismatch")

    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, torch_dtype="auto", device_map="auto", local_files_only=True,
        attn_implementation="sdpa",
    )
    model.eval()
    configuration = {
        "model": str(args.model.resolve()),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "temperature": 0.1,
        "top_p": 1.0,
        "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size,
        "attention": "sdpa",
        "use_cache": True,
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    print(json.dumps({"loaded": configuration, "dtype": str(model.dtype)}), flush=True)
    for seed in args.seeds:
        for condition in args.conditions:
            records = manifest["conditions"][condition]
            by_category = {}
            for record in records:
                by_category.setdefault(record["category"], []).append(record)
            run_root = args.output_root / f"seed-{seed}" / condition
            run_config = {
                **configuration, "seed": seed, "condition": condition,
                "condition_sha256": digest(records),
            }
            config_path = run_root / "run_config.json"
            if config_path.exists() and json.loads(config_path.read_text()) != run_config:
                raise ValueError(f"Refusing to mix configurations in {run_root}")
            write_json(config_path, run_config)
            for category, category_records in sorted(by_category.items()):
                category_records.sort(key=lambda record: record["index"])
                output = run_root / f"{category}.json"
                completed = json.loads(output.read_text()) if output.exists() else []
                if len(completed) > len(category_records):
                    raise ValueError("Existing output is longer than the input")
                for old, source in zip(completed, category_records):
                    if (
                        old["index"] != source["index"]
                        or old["query_sha256"] != source["query_sha256"]
                    ):
                        raise ValueError("Resume would mix different query identities")
                for start in range(len(completed), len(category_records), args.batch_size):
                    batch = category_records[start:start + args.batch_size]
                    batch_seed = int(digest([seed, category, start])[:8], 16)
                    set_seed(batch_seed)
                    messages = []
                    for record in batch:
                        content = [{"type": "text", "text": record["prompt"]}]
                        if record.get("image"):
                            image = {"type": "image", "image": record["image"]}
                            if record.get("image_first", False):
                                content.insert(0, image)
                            else:
                                content.append(image)
                        messages.append([
                            {"role": "system", "content": [{"type": "text", "text": ""}]},
                            {"role": "user", "content": content},
                        ])
                    inputs = processor.apply_chat_template(
                        messages, tokenize=True, add_generation_prompt=True,
                        return_dict=True, return_tensors="pt", padding=True,
                    )
                    inputs = {key: value.to(model.device) for key, value in inputs.items()}
                    started = time.monotonic()
                    print(json.dumps({
                        "starting_batch": [seed, condition, category, start],
                        "input_shape": list(inputs["input_ids"].shape),
                    }), flush=True)
                    with torch.inference_mode():
                        generated = model.generate(
                            **inputs, max_new_tokens=args.max_new_tokens,
                            do_sample=True, temperature=0.1, top_p=1.0, use_cache=True,
                        )
                    trimmed = generated[:, inputs["input_ids"].shape[1]:]
                    responses = processor.batch_decode(trimmed, skip_special_tokens=True)
                    for record, response in zip(batch, responses):
                        completed.append({
                            "index": record["index"], "category": category,
                            "question": record["question"],
                            "query_sha256": record["query_sha256"],
                            "response": response, "condition": condition, "seed": seed,
                        })
                    write_json(output, completed)
                    print(json.dumps({
                        "seed": seed, "condition": condition, "category": category,
                        "completed": len(completed), "total": len(category_records),
                        "seconds": round(time.monotonic() - started, 2),
                        "pid": os.getpid(),
                    }), flush=True)
            write_json(run_root / "completed.json", {"completed": True, **run_config})


if __name__ == "__main__":
    main()

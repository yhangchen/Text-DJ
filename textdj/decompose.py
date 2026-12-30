"""Optional local decomposition with the instruction from Appendix C.1."""
import argparse
import json
import re
from pathlib import Path

from .io import write_json

INSTRUCTION = """Break down the main question into three sub-questions without providing explanations or answers. Format the list as follows:

1. First sub-question
2. Second sub-question
3. Third sub-question"""


def parse(text):
    parts = re.findall(r"^\s*(\d+)[.)]\s+(.+?)\s*$", text, re.MULTILINE)
    if [n for n, _ in parts] != ["1", "2", "3"]:
        raise ValueError("Expected three numbered sub-questions. Review the local output.")
    return [s.strip() for _, s in parts]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    rows = json.loads(args.input.read_text())
    if any("sub_questions" in row for row in rows):
        parser.error("Input already contains decompositions")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, device_map="auto", torch_dtype="auto"
    ).eval()
    for i, row in enumerate(rows):
        messages = [
            {"role": "system", "content": INSTRUCTION},
            {"role": "user", "content": row["question"]},
        ]
        tokens = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        ).to(model.device)
        with torch.inference_mode():
            result = model.generate(tokens, do_sample=False, max_new_tokens=256)
        reply = tokenizer.decode(result[0, tokens.shape[1]:], skip_special_tokens=True)
        try:
            row["sub_questions"] = parse(reply)
        except ValueError as exc:
            raise ValueError(f"Invalid decomposition at input index {i}") from exc
    write_json(args.output, rows)


if __name__ == "__main__":
    main()

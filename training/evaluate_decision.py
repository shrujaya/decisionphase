#!/usr/bin/env python3
"""Calibrate and evaluate a saved decision trainer checkpoint without training."""

import argparse
import json
import os
import random
import time
from pathlib import Path

from unsloth import FastDecisionModel

import torch
from datasets import load_dataset


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-seq-length", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=3407)
    return parser.parse_args()


def load_jsonl(path):
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    rows = list(load_dataset("json", data_files=str(path), split="train"))
    if not rows:
        raise ValueError(f"Dataset file contains no rows: {path}")
    return rows


def build_items(rows, tokenizer, model, label):
    items, report = FastDecisionModel.build_dataset(rows, tokenizer, model)
    print(
        f"{label}: {len(rows)} source rows -> {len(items)} decision records; "
        f"skipped {report.get('skipped', 'unknown')} / {report.get('total', 'unknown')} decisions",
        flush=True,
    )
    if not items:
        raise RuntimeError(f"No usable decision records were produced for {label}.")
    return items


def metrics_for(model, tokenizer, items):
    result = FastDecisionModel.evaluate(model, tokenizer, items)
    return {
        key: float(result[key])
        for key in ("accuracy", "ece", "record_accuracy")
        if key in result
    }


def main():
    args = parse_args()
    started = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU is visible. Submit this script as a GPU job.")

    checkpoint = Path(args.checkpoint).expanduser().resolve()
    state_path = checkpoint / "trainer_state.json"
    if not state_path.is_file():
        raise FileNotFoundError(f"Trainer checkpoint state not found: {state_path}")
    trainer_state = json.loads(state_path.read_text(encoding="utf-8"))

    validation_rows = load_jsonl(args.validation)
    test_rows = load_jsonl(args.test)

    hf_token = os.environ.get("HF_TOKEN")
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    print(f"Loading decision checkpoint: {checkpoint}", flush=True)
    model, tokenizer = FastDecisionModel.from_pretrained(
        str(checkpoint),
        max_seq_length=args.max_seq_length,
        load_in_4bit=True,
        random_state=args.seed,
        **({"token": hf_token} if hf_token else {}),
    )

    validation_items = build_items(validation_rows, tokenizer, model, "validation")
    test_items = build_items(test_rows, tokenizer, model, "test")

    print("Calibrating decision probabilities on validation set...", flush=True)
    calibration = FastDecisionModel.calibrate(model, tokenizer, validation_items)

    print("Evaluating calibrated checkpoint on held-out test set...", flush=True)
    test_metrics = metrics_for(model, tokenizer, test_items)

    result = {
        "checkpoint": str(checkpoint),
        "global_step": int(trainer_state["global_step"]),
        "epoch": float(trainer_state["epoch"]),
        "base_model": model.decision_config.get("base_model"),
        "validation_source_rows": len(validation_rows),
        "test_source_rows": len(test_rows),
        "validation_decision_records": len(validation_items),
        "test_decision_records": len(test_items),
        "validation_calibration": {
            key: float(value)
            for key, value in calibration.items()
            if isinstance(value, (int, float))
        },
        "calibrated_test": test_metrics,
        "gpu": torch.cuda.get_device_name(0),
        "evaluation_runtime_seconds": round(time.time() - started, 2),
    }

    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    print(f"Saved evaluation metrics to: {output}", flush=True)


if __name__ == "__main__":
    main()

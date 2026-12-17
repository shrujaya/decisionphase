#!/usr/bin/env python3
import argparse
import json
import os
import random
import time
from pathlib import Path

from unsloth import DecisionTrainer, FastDecisionModel

import torch
from datasets import load_dataset
from transformers import TrainerCallback, TrainingArguments


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="facebook/llm-compiler-7b")
    parser.add_argument("--train", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--output", required=True)
    # Compiler-R1 rows are ~2.6-2.9k tokens once Unsloth formats them (Qwen tokenizer);
    # anything shorter cuts off the end of the state, i.e. the pass history.
    parser.add_argument("--max-seq-length", type=int, default=4096)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--head-learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument(
        "--resume-from-checkpoint",
        help="Resume trainer state from a checkpoint directory.",
    )
    parser.add_argument(
        "--report-to",
        default="none",
        help='Where to send training logs, for example "wandb" (default: none).',
    )
    parser.add_argument("--run-name", help="Run name shown in W&B.")
    parser.add_argument(
        "--eval-every",
        type=int,
        default=0,
        help="Check validation accuracy every this many steps, and once at step 25 (default: off).",
    )
    parser.add_argument(
        "--eval-rows",
        type=int,
        default=200,
        help="Validation records used by --eval-every checks.",
    )
    return parser.parse_args()


def load_jsonl(path):
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    # Hugging Face Datasets parses each JSONL line into a row. Decision-model
    # questions/gold may be dictionaries or JSON strings, both are supported.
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


class ValidationAccuracy(TrainerCallback):
    """Score a fixed validation subset during training and log it as eval/accuracy."""

    def __init__(self, model, tokenizer, items, every):
        self.model, self.tokenizer, self.items, self.every = model, tokenizer, items, every
        self.trainer = None

    def on_step_end(self, args, state, control, **kwargs):
        step = state.global_step
        if self.trainer is None or not (step == 25 or step % self.every == 0):
            return
        started = time.time()
        try:
            metrics = metrics_for(self.model, self.tokenizer, self.items)
        except Exception as error:  # noqa: BLE001 - never stop training for a progress check
            print(f"Validation check failed at step {step}, turning it off: {error!r}", flush=True)
            self.trainer = None
            return
        logs = {f"eval_{key}": value for key, value in metrics.items()}
        logs["eval_seconds"] = round(time.time() - started, 1)
        print(f"Step {step} validation subset: {logs}", flush=True)
        self.trainer.log(logs)


def uses_wandb(args):
    return "wandb" in [name.strip() for name in args.report_to.split(",")]


def start_wandb(args):
    """Start the W&B run before the slow setup, so a connection problem shows up in the
    first minute instead of after loading and the baseline test, and never stops training.

    Transformers' W&B callback reuses a run that is already open. If W&B cannot reach its
    server, log offline instead (upload later with `wandb sync`); if even that fails, train
    without W&B.
    """
    if not uses_wandb(args):
        return
    try:
        import wandb
    except Exception as error:  # noqa: BLE001
        print(f"W&B is not installed, training without it: {error!r}", flush=True)
        args.report_to = "none"
        return
    init_args = {
        "project": os.environ.get("WANDB_PROJECT"),
        "name": args.run_name,
        "config": vars(args),
    }
    try:
        wandb.init(**init_args, settings=wandb.Settings(init_timeout=180))
        print(f"W&B run: {wandb.run.url}", flush=True)
        return
    except Exception as error:  # noqa: BLE001
        print(f"W&B could not connect, logging offline instead: {error!r}", flush=True)
    try:
        wandb.init(**init_args, mode="offline")
        print(f"W&B offline run saved in {wandb.run.dir}; upload it later with `wandb sync`.", flush=True)
    except Exception as error:  # noqa: BLE001
        print(f"W&B could not start offline either, training without it: {error!r}", flush=True)
        args.report_to = "none"


def make_wandb_non_fatal(trainer):
    """Turn the W&B callback off, instead of crashing the run, if it raises mid-training."""
    try:
        from transformers.integrations import WandbCallback
    except Exception:  # noqa: BLE001
        return
    handler = trainer.callback_handler
    for callback in list(handler.callbacks):
        if not isinstance(callback, WandbCallback):
            continue
        for name in dir(callback):
            if not name.startswith("on_"):
                continue

            def guarded(*a, _method=getattr(callback, name), _name=name, _callback=callback, **kw):
                if getattr(_callback, "_turned_off", False):
                    return None
                try:
                    return _method(*a, **kw)
                except Exception as error:  # noqa: BLE001 - logging must never stop training
                    print(f"W&B failed in {_name}, turning it off for this job: {error!r}", flush=True)
                    _callback._turned_off = True
                    return None

            setattr(callback, name, guarded)


def main():
    args = parse_args()
    start_wandb(args)
    started = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU is visible. Submit this script as a GPU job.")

    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    print(f"PyTorch: {torch.__version__}; CUDA: {torch.version.cuda}", flush=True)

    train_rows = load_jsonl(args.train)
    validation_rows = load_jsonl(args.validation)
    test_rows = load_jsonl(args.test)

    output_dir = Path(args.output).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    model_kwargs = {
        "decision_head": "clef",
        "max_seq_length": args.max_seq_length,
        "load_in_4bit": True,
        "random_state": args.seed,
    }
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        model_kwargs["token"] = hf_token

    print(f"Loading base model: {args.model}", flush=True)
    model, tokenizer = FastDecisionModel.from_pretrained(args.model, **model_kwargs)

    train_items = build_items(train_rows, tokenizer, model, "train")
    validation_items = build_items(validation_rows, tokenizer, model, "validation")
    test_items = build_items(test_rows, tokenizer, model, "test")

    print("Evaluating untrained decision head on test set...", flush=True)
    baseline_metrics = metrics_for(model, tokenizer, test_items)
    print(f"Baseline test metrics: {baseline_metrics}", flush=True)

    #unsloth tutorial says this is highly recommended to use 4-bit qlora optimizations
    model = FastDecisionModel.get_peft_model(
        model,
        r=args.lora_r,
        lora_alpha=args.lora_r,
        lora_dropout=0.0,
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
    )

    use_bf16 = torch.cuda.is_bf16_supported()
    training_args = TrainingArguments(
        output_dir=str(output_dir / "trainer_state"),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=0.05,  # transformers 5 removed warmup_ratio; a float < 1 is a ratio
        weight_decay=0.01,
        bf16=use_bf16,
        fp16=not use_bf16,
        logging_steps=10,
        save_strategy="steps",
        save_steps=500,  # about every 40 minutes on an RTX 6000
        save_total_limit=2,
        enable_jit_checkpoint=True,
        report_to=args.report_to,
        run_name=args.run_name,
        seed=args.seed,
        data_seed=args.seed,
        remove_unused_columns=False,
    )

    trainer = DecisionTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_items,
        head_learning_rate=args.head_learning_rate,
        args=training_args,
    )
    make_wandb_non_fatal(trainer)
    if args.eval_every > 0:
        subset = random.Random(args.seed).sample(
            validation_items, min(args.eval_rows, len(validation_items))
        )
        checker = ValidationAccuracy(model, tokenizer, subset, args.eval_every)
        trainer.add_callback(checker)
        checker.trainer = trainer

    print("Starting fine-tuning...", flush=True)
    train_result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    if trainer.state.global_step < trainer.state.max_steps:
        # Stopped by the job's time limit: do not calibrate or export a half-trained model.
        print(
            f"Stopped at step {trainer.state.global_step} of {trainer.state.max_steps}. "
            "Submit the same job again to continue from the last checkpoint.",
            flush=True,
        )
        return

    # Fit the decision probabilities using validation data only. Keep the test
    # set untouched until the final evaluation below.
    print("Calibrating decision probabilities on validation set...", flush=True)
    calibration = FastDecisionModel.calibrate(model, tokenizer, validation_items)

    print("Evaluating trained model on held-out test set...", flush=True)
    final_test_metrics = metrics_for(model, tokenizer, test_items)

    # Save the decision model (LoRA adapter + decision head) and tokenizer.
    # This is smaller than exporting/merging a full 16-bit 7B checkpoint.
    model.save_pretrained(str(output_dir / "decision_model"))
    if hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(str(output_dir / "decision_model"))

    result = {
        "base_model": args.model,
        "train_source_rows": len(train_rows),
        "validation_source_rows": len(validation_rows),
        "test_source_rows": len(test_rows),
        "train_decision_records": len(train_items),
        "validation_decision_records": len(validation_items),
        "test_decision_records": len(test_items),
        "epochs": args.epochs,
        "batch_size_per_gpu": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "effective_batch_size_per_gpu": args.batch_size * args.grad_accum,
        "lora_rank": args.lora_r,
        "learning_rate": args.learning_rate,
        "head_learning_rate": args.head_learning_rate,
        "max_seq_length": args.max_seq_length,
        "baseline_test": baseline_metrics,
        "validation_calibration": {
            key: float(value)
            for key, value in calibration.items()
            if isinstance(value, (int, float))
        },
        "final_test": final_test_metrics,
        "train_runtime_seconds": float(train_result.metrics.get("train_runtime", 0.0)),
        "global_steps": int(trainer.state.global_step),
        "gpu": torch.cuda.get_device_name(0),
        "output_dir": str(output_dir / "decision_model"),
        "wall_time_minutes": round((time.time() - started) / 60.0, 2),
    }

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(json.dumps(result, indent=2), flush=True)

    if "wandb" in args.report_to:
        import wandb

        if wandb.run is not None:
            # Baseline, calibration and test results go in the run summary next to the loss curves.
            for key, value in result.items():
                if isinstance(value, dict):
                    for name, number in value.items():
                        wandb.run.summary[f"{key}/{name}"] = number
                else:
                    wandb.run.summary[key] = value
            wandb.finish()
    print(f"Saved decision model to: {output_dir / 'decision_model'}", flush=True)


if __name__ == "__main__":
    main()

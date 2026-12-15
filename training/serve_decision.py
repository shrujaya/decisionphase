#!/usr/bin/env python3
"""Serve one loaded decision checkpoint to the CompilerGym inference driver."""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "dataset"))

from build_rows import PASSES, STOP, build_questions  # noqa: E402

MAX_BODY_BYTES = 1_000_000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Saved decision_model directory from training")
    parser.add_argument("--host", default="0.0.0.0",
                        help="Bind address inside the container (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--max-seq-length", type=int, default=4096)
    return parser.parse_args()


class DecisionHandler(BaseHTTPRequestHandler):
    model = None
    tokenizer = None
    questions = build_questions()

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path != "/health":
            self._send_json(404, {"error": "not found"})
            return
        self._send_json(200, {"status": "ready"})

    def do_POST(self) -> None:
        if self.path != "/predict":
            self._send_json(404, {"error": "not found"})
            return
        try:
            content_length = int(self.headers.get("Content-Length", ""))
            if content_length < 0 or content_length > MAX_BODY_BYTES:
                raise ValueError(f"request body must be at most {MAX_BODY_BYTES} bytes")
            payload = json.loads(self.rfile.read(content_length))
            state = payload["state"]
            if not isinstance(state, str) or not state:
                raise ValueError("'state' must be a non-empty string")
        except (KeyError, TypeError, ValueError, UnicodeDecodeError) as error:
            self._send_json(400, {"error": str(error)})
            return

        try:
            from unsloth import FastDecisionModel

            prediction = FastDecisionModel.predict(
                self.model, self.tokenizer, state, self.questions
            )
            answer = prediction["next_pass"]["answer"]
            if not isinstance(answer, str) or (answer not in PASSES and answer != STOP):
                raise ValueError(f"model returned an unknown next pass: {answer!r}")
        except Exception as error:  # noqa: BLE001 - return a logged inference failure, not a bad action
            traceback.print_exc(file=sys.stderr)
            self._send_json(500, {"error": f"{type(error).__name__}: {error}"})
            return
        self._send_json(200, {"answer": answer})

    def log_message(self, format: str, *args) -> None:
        print(f"inference server: {format % args}", file=sys.stderr, flush=True)


def main() -> int:
    args = parse_args()
    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"Decision checkpoint directory not found: {checkpoint}")
    if args.port < 1 or args.port > 65535:
        raise ValueError("--port must be between 1 and 65535")
    if args.max_seq_length < 1:
        raise ValueError("--max-seq-length must be positive")

    import torch
    from unsloth import FastDecisionModel

    if not torch.cuda.is_available():
        raise RuntimeError("Decision-model inference requires a visible CUDA GPU.")

    token = os.environ.get("HF_TOKEN")
    model_kwargs = {
        "max_seq_length": args.max_seq_length,
        "load_in_4bit": True,
    }
    if token:
        model_kwargs["token"] = token
    print(f"Loading decision checkpoint: {checkpoint}", flush=True)
    model, tokenizer = FastDecisionModel.from_pretrained(str(checkpoint), **model_kwargs)
    DecisionHandler.model = FastDecisionModel.for_inference(model)
    DecisionHandler.tokenizer = tokenizer

    server = HTTPServer((args.host, args.port), DecisionHandler)
    print(f"Decision model ready at http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopping inference server.", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

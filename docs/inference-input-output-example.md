# What the model gets and returns

One step of inference, shortened with `...`. The state is built from the
program's AutoPhase features and the passes applied so far, and the model ranks
every option by probability. With `--no-stop`, `stop` is left out of the options.

## Input

```json
{
  "state": "Task: choose the next LLVM optimization pass to reduce instruction count.\n\n## Current program\nSize: 60 instructions (was 59, +1), 11 basic blocks (was 9, +2), 2 functions.\nMemory: 5 load, 4 getelementptr.\n...\n\n## Optimizations applied so far\n3 passes applied so far. Instruction count 59 -> 60 (+2%).\n1. gvn-hoist: 59 -> 58 (-1)\n...",
  "questions": {
    "next_pass": {
      "type": "choice",
      "instructions": "What should happen next: apply one of these passes, or stop because no further pass is likely to help?",
      "criteria": {
        "adce": "aggressive dead code elimination",
        "gvn": "global value numbering, removes redundant code and loads",
        "...": "...",
        "stop": "stop optimizing, no pass is likely to help"
      }
    }
  }
}
```

## Output

```json
{
  "answer": "jump-threading",
  "ranked": [
    "jump-threading",
    "simplifycfg",
    "instcombine",
    "...",
    "stop",
    "..."
  ],
  "probabilities": {
    "jump-threading": 0.4128,
    "simplifycfg": 0.1943,
    "instcombine": 0.1105,
    "...": "...",
    "stop": 0.0412,
    "...": "..."
  }
}
```

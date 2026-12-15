#!/usr/bin/env python3
"""Build decision model training rows (JSONL) from AutoPhase features and pass history."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_LINE = "Task: choose the next LLVM optimization pass to reduce instruction count."
STOP = "stop"
STATE_FORMATS = ("text", "raw")
RECENT_IN_DETAIL = 8  # newest passes that get their own line in the history
TOP_N = 3  # passes listed as biggest reductions / increases

# The 75 LLVM 17 passes the model can pick, with short descriptions.
PASSES = {
    "adce": "aggressive dead code elimination",
    "aggressive-instcombine": "extra expensive instruction combining",
    "bdce": "bit-tracking dead code elimination",
    "break-crit-edges": "split critical CFG edges",
    "correlated-propagation": "simplify using value ranges",
    "dce": "dead code elimination",
    "deadargelim": "remove unused function arguments",
    "dse": "dead store elimination",
    "early-cse": "fast common subexpression elimination",
    "early-cse<memssa>": "early CSE that also removes redundant loads",
    "elim-avail-extern": "drop available_externally function bodies",
    "flattencfg": "merge nested branches",
    "float2int": "turn float math into int math",
    "function-attrs": "infer function attributes",
    "globaldce": "remove unused globals and functions",
    "globalopt": "optimize global variables",
    "guard-widening": "widen guard conditions in loops",
    "gvn": "global value numbering, removes redundant code and loads",
    "gvn-hoist": "hoist identical code to a common dominator",
    "hotcoldsplit": "move cold code into separate functions",
    "indvars": "simplify loop induction variables",
    "inferattrs": "infer attributes of library functions",
    "inline": "inline function calls",
    "instcombine": "combine and simplify instructions",
    "instsimplify": "remove trivially redundant instructions",
    "ipsccp": "interprocedural constant propagation",
    "irce": "remove range checks inside loops",
    "jump-threading": "thread branches with known outcomes",
    "licm": "hoist loop-invariant code out of loops",
    "load-store-vectorizer": "combine adjacent loads and stores",
    "loop-deletion": "delete loops with no effect",
    "loop-fusion": "fuse adjacent loops",
    "loop-idiom": "turn loops into memset or memcpy",
    "loop-instsimplify": "simplify instructions in loops",
    "loop-interchange": "swap nested loop order",
    "loop-load-elim": "forward stored values to loads across iterations",
    "loop-predication": "move loop guards before the loop",
    "loop-reduce": "strength-reduce loop address math",
    "loop-reroll": "reroll manually unrolled loops",
    "loop-rotate": "rotate loops into do-while form",
    "loop-simplify": "put loops into canonical form",
    "loop-simplifycfg": "simplify the CFG inside loops",
    "loop-sink": "sink code from loop preheaders into cold blocks",
    "loop-unroll": "unroll loops",
    "loop-unroll-and-jam": "unroll outer loop and fuse inner copies",
    "loop-vectorize": "vectorize loops",
    "loop-versioning-licm": "version loops so more code can be hoisted",
    "lower-constant-intrinsics": "fold constant intrinsic calls",
    "lower-expect": "lower expect intrinsics to branch weights",
    "loweratomic": "turn atomics into plain loads and stores",
    "lowerinvoke": "turn invokes into calls",
    "lowerswitch": "turn switches into branches",
    "mem2reg": "promote allocas to registers",
    "memcpyopt": "optimize memcpy and memset calls",
    "mergefunc": "merge identical functions",
    "mergereturn": "merge return blocks into one",
    "mldst-motion": "merge loads and stores across diamonds",
    "nary-reassociate": "reassociate n-ary expressions",
    "newgvn": "newer global value numbering",
    "partially-inline-libcalls": "partially inline library calls",
    "reassociate": "reorder expressions to expose constants",
    "reg2mem": "demote registers to stack slots",
    "scalarizer": "split vector ops into scalar ops",
    "sccp": "sparse conditional constant propagation",
    "separate-const-offset-from-gep": "split constant offsets out of GEPs",
    "simple-loop-unswitch": "move loop-invariant conditions out of loops",
    "simplifycfg": "simplify and merge basic blocks",
    "sink": "sink instructions to where they are used",
    "slp-vectorizer": "vectorize straight-line code",
    "slsr": "straight-line strength reduction",
    "speculative-execution": "hoist code from branches speculatively",
    "sroa": "split aggregates and promote to registers",
    "strip": "strip symbol names and debug info",
    "strip-nondebug": "strip symbols except debug info",
    "tailcallelim": "turn tail recursion into loops",
}

# Same order as CompilerGym's feature list and the "raw" state format.
FEATURE_NAMES = [
    "BBNumArgsHi", "BBNumArgsLo", "onePred", "onePredOneSuc", "onePredTwoSuc",
    "oneSuccessor", "twoPred", "twoPredOneSuc", "twoEach", "twoSuccessor",
    "morePreds", "BB03Phi", "BBHiPhi", "BBNoPhi", "BeginPhi", "BranchCount",
    "returnInt", "CriticalCount", "NumEdges", "const32Bit", "const64Bit",
    "numConstZeroes", "numConstOnes", "UncondBranches", "binaryConstArg",
    "NumAShrInst", "NumAddInst", "NumAllocaInst", "NumAndInst", "BlockMid",
    "BlockLow", "NumBitCastInst", "NumBrInst", "NumCallInst",
    "NumGetElementPtrInst", "NumICmpInst", "NumLShrInst", "NumLoadInst",
    "NumMulInst", "NumOrInst", "NumPHIInst", "NumRetInst", "NumSExtInst",
    "NumSelectInst", "NumShlInst", "NumStoreInst", "NumSubInst", "NumTruncInst",
    "NumXorInst", "NumZExtInst", "TotalBlocks", "TotalInsts", "TotalMemInst",
    "TotalFuncs", "ArgsPhi", "testUnary",
]

# (group label, [(opcode shown to the model, feature name), ...])
OPCODE_GROUPS = [
    ("Memory", [("alloca", "NumAllocaInst"), ("load", "NumLoadInst"),
                ("store", "NumStoreInst"), ("getelementptr", "NumGetElementPtrInst")]),
    ("Arithmetic", [("add", "NumAddInst"), ("sub", "NumSubInst"), ("mul", "NumMulInst")]),
    ("Bitwise/shift", [("and", "NumAndInst"), ("or", "NumOrInst"), ("xor", "NumXorInst"),
                       ("shl", "NumShlInst"), ("lshr", "NumLShrInst"), ("ashr", "NumAShrInst")]),
    ("Casts", [("bitcast", "NumBitCastInst"), ("sext", "NumSExtInst"),
               ("zext", "NumZExtInst"), ("trunc", "NumTruncInst")]),
    ("Control", [("br", "NumBrInst"), ("icmp", "NumICmpInst"), ("select", "NumSelectInst"),
                 ("phi", "NumPHIInst"), ("call", "NumCallInst"), ("ret", "NumRetInst")]),
]


def build_questions(allow_stop: bool = True) -> dict:
    """The one question every row asks: next_pass, with 75 passes plus optional stop."""
    criteria = dict(PASSES)
    if allow_stop:
        criteria[STOP] = "stop optimizing, no pass is likely to help"
        instructions = (
            "What should happen next: apply one of these passes, "
            "or stop because no further pass is likely to help?"
        )
    else:
        instructions = "What should happen next: apply one of these passes?"
    return {
        "next_pass": {
            "type": "choice",
            "instructions": instructions,
            "criteria": criteria,
        }
    }


def to_feature_dict(raw) -> dict:
    """Turn extractor output (dict, list of 56, or JSON string of either) into {name: int}."""
    if isinstance(raw, str):
        raw = json.loads(raw)
    if isinstance(raw, dict):
        missing = [name for name in FEATURE_NAMES if name not in raw]
        unknown = [key for key in raw if key not in FEATURE_NAMES]
        if missing or unknown:
            raise ValueError(f"bad feature keys: missing {missing}, unknown {unknown}")
        values = [raw[name] for name in FEATURE_NAMES]
    elif isinstance(raw, (list, tuple)) and len(raw) == len(FEATURE_NAMES):
        values = list(raw)
    else:
        raise ValueError(f"expected a dict or a list of {len(FEATURE_NAMES)} features")

    for name, value in zip(FEATURE_NAMES, values):
        if isinstance(value, bool) or int(value) != value or value < 0:
            raise ValueError(f"feature {name} must be a non-negative whole number, got {value!r}")
    return {name: int(value) for name, value in zip(FEATURE_NAMES, values)}


def signed(n: int) -> str:
    return f"+{n}" if n > 0 else str(n)


def plural(n: int, singular: str, plural_form: str) -> str:
    return f"{n} {singular if n == 1 else plural_form}"


def describe_program(f: dict, start: dict | None = None) -> str:
    """The "Current program" text. Shows the change from `start` (original IR) where sizes changed."""

    def size(key, singular, plural_form):
        text = plural(f[key], singular, plural_form)
        if start is not None and start[key] != f[key]:
            text += f" (was {start[key]}, {signed(f[key] - start[key])})"
        return text

    sizes = [size("TotalInsts", "instruction", "instructions"),
             size("TotalBlocks", "basic block", "basic blocks"),
             size("TotalFuncs", "function", "functions")]
    lines = ["Size: " + ", ".join(sizes) + "."]

    for label, opcodes in OPCODE_GROUPS:
        present = [f"{f[key]} {name}" for name, key in opcodes if f[key] > 0]
        if present:
            lines.append(f"{label}: " + ", ".join(present) + ".")

    listed = sum(f[key] for _, opcodes in OPCODE_GROUPS for _, key in opcodes)
    if f["TotalInsts"] > listed:
        lines.append(f"Other instructions (not listed above): {f['TotalInsts'] - listed}.")
    if f["TotalInsts"] > 0:
        percent = round(100 * f["TotalMemInst"] / f["TotalInsts"])
        lines.append(f"Memory instructions are {percent}% of all instructions.")
    missing = [name for _, opcodes in OPCODE_GROUPS for name, key in opcodes if f[key] == 0]
    if missing:
        lines.append("Not present: " + ", ".join(missing) + ".")

    lines.append(
        f"Control flow: {plural(f['NumEdges'], 'edge', 'edges')}, "
        f"{plural(f['CriticalCount'], 'critical edge', 'critical edges')}, "
        f"{plural(f['BranchCount'], 'branch', 'branches')} ({f['UncondBranches']} unconditional)."
    )
    lines.append(
        f"Blocks by predecessors: {f['onePred']} with one, {f['twoPred']} with two, "
        f"{f['morePreds']} with more. By successors: {f['oneSuccessor']} with one, "
        f"{f['twoSuccessor']} with two. Shapes: {f['onePredOneSuc']} one-in one-out, "
        f"{f['onePredTwoSuc']} one-in two-out, {f['twoPredOneSuc']} two-in one-out, "
        f"{f['twoEach']} two-in two-out. Sizes: {f['BlockLow']} small (under 15 instructions), "
        f"{f['BlockMid']} medium (15 to 500)."
    )
    lines.append(
        f"Phi nodes: {f['NumPHIInst']} total, {f['ArgsPhi']} phi args, "
        f"{f['BeginPhi']} at block starts. Blocks with no phis {f['BBNoPhi']}, "
        f"with 1 to 3 phis {f['BB03Phi']}, with more than 3 phis {f['BBHiPhi']}. "
        f"Blocks whose phis have 1 to 5 args {f['BBNumArgsLo']}, "
        f"more than 5 args {f['BBNumArgsHi']}."
    )
    lines.append(
        f"Constants: {f['const32Bit']} 32-bit, {f['const64Bit']} 64-bit, "
        f"{f['numConstZeroes']} zeros, {f['numConstOnes']} ones. "
        f"Binary ops with a constant operand: {f['binaryConstArg']}. "
        f"Calls returning int: {f['returnInt']}. Unary ops: {f['testUnary']}."
    )
    return "\n".join(lines)


def describe_history(history: list) -> str:
    """The "Optimizations applied so far" text. history is [(pass, before, after), ...], oldest first."""
    if not history:
        return "No optimization passes have been applied yet."

    start, now = history[0][1], history[-1][2]
    totals = f"{plural(len(history), 'pass', 'passes')} applied so far. Instruction count {start} -> {now}"
    if start > 0:
        totals += f" ({signed(round(100 * (now - start) / start))}%)"
    lines = [totals + "."]

    # (step number, pass, change in instruction count)
    steps = [(i, name, after - before) for i, (name, before, after) in enumerate(history, start=1)]
    for label, sign in (("Biggest reductions", -1), ("Biggest increases", 1)):
        chosen = sorted((s for s in steps if s[2] * sign > 0), key=lambda s: (-abs(s[2]), s[0]))
        if chosen:
            shown = [f"{name} {signed(change)} (step {i})" for i, name, change in chosen[:TOP_N]]
            lines.append(f"{label}: " + ", ".join(shown) + ".")
    no_effect = list(dict.fromkeys(name for _, name, change in steps if change == 0))
    if no_effect:
        lines.append("No change in instruction count: " + ", ".join(no_effect) + ".")

    lines.append("Most recent passes (oldest first):")
    for i, (name, before, after) in list(enumerate(history, start=1))[-RECENT_IN_DETAIL:]:
        lines.append(f"{i}. {name}: {before} -> {after} ({signed(after - before)})")
    older = history[:-RECENT_IN_DETAIL]
    if older:
        lines.append("Earlier passes: " + ", ".join(f"{n} {signed(a - b)}" for n, b, a in older) + ".")
    return "\n".join(lines)


def build_state(features: dict, start: dict, history: list, state_format: str = "text") -> str:
    """The state for one decision: current features, original features, passes so far."""
    if state_format == "text":
        return (
            f"{TASK_LINE}\n\n"
            f"## Current program\n{describe_program(features, start)}\n\n"
            f"## Optimizations applied so far\n{describe_history(history)}"
        )
    if state_format == "raw":
        payload = {  # history newest first, so truncation drops the oldest passes
            "features": {name: features[name] for name in FEATURE_NAMES},
            "start_total_insts": start["TotalInsts"],
            "history": [list(h) for h in reversed(history)],
        }
        return f"{TASK_LINE}\n{json.dumps(payload)}"
    raise ValueError(f"state_format must be one of {STATE_FORMATS}, got {state_format!r}")


def build_rows(program: str, passes: list, features: list, state_format: str = "text") -> list:
    """All rows for one program: one per pass, then the stop row."""
    features = [to_feature_dict(f) for f in features]
    if len(features) != len(passes) + 1:
        raise ValueError(
            f"{program}: need one more features entry than passes, "
            f"got {len(features)} features and {len(passes)} passes"
        )
    unknown = [p for p in passes if p not in PASSES]
    if unknown:
        raise ValueError(f"{program}: unknown passes {unknown}")

    history = [(p, features[i]["TotalInsts"], features[i + 1]["TotalInsts"])
               for i, p in enumerate(passes)]
    questions = build_questions()
    return [
        {
            "program": program,
            "state": build_state(features[i], features[0], history[:i], state_format),
            "questions": questions,
            "gold": {"next_pass": gold},
        }
        for i, gold in enumerate(passes + [STOP])
    ]


def read_programs(path: Path) -> list:
    """Each entry: {"program": ..., "passes": [...], "features": [...]}, one more features than passes."""
    text = path.read_text()
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectories", type=Path, help=".json or .jsonl file of programs")
    parser.add_argument("--out", type=Path, required=True, help="output .jsonl path")
    parser.add_argument("--state-format", choices=STATE_FORMATS, default="text",
                        help="write the state as sentences (text) or JSON (raw)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        programs = read_programs(args.trajectories)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        with args.out.open("w") as out:
            for p in programs:
                for row in build_rows(p["program"], p["passes"], p["features"], args.state_format):
                    out.write(json.dumps(row) + "\n")
                    count += 1
    except (OSError, ValueError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"Wrote {count} rows for {len(programs)} programs to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Command line: python3 -m wgsl2edsl [options] file.wgsl [more.wgsl ...]

Several inputs are concatenated in order, the way main.js appends
speaker.wgsl to pc_cpu.wgsl and fast_exec.wgsl.
"""

import argparse
import os
import re
import sys

from .parser import WgslError
from .support import SUPPORT_HEADER
from .translate import SlotLimitError, translate


def intern_emit(source):
    """translate.wgsl's emit("...") calls, replaced as translator.js does."""
    literals = []

    def put(m):
        s = m.group(1)
        if s not in literals:
            literals.append(s)
        return f"put({literals.index(s)}u);"

    return re.sub(r'emit\("([^"]*)"\);', put, source)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="wgsl2edsl")
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--module", help="C++ name of the module (default: first input's stem)")
    ap.add_argument("--out", help="write the C++ header here (default: stdout)")
    ap.add_argument("--support", help="also write Wgsl2EdslSupport.h into this directory")
    ap.add_argument("--intern-emit", action="store_true",
                    help="replace emit(\"...\"); with put(Nu); first, as translator.js does")
    ap.add_argument("--keep-going", action="store_true",
                    help="translate what can be, stubbing the functions that fail")
    ap.add_argument("--report", action="store_true", help="print per-function coverage")
    ap.add_argument("--robust", action="store_true",
                    help="clamp dynamic indices into fixed-size stored arrays (Tint's robustness)")
    ap.add_argument("--switch-tree-floor", type=int, default=1, metavar="N",
                    help="also emit a balanced if-tree for switches with more than N case "
                         "values, chosen at run time by PcShader::Wgsl::switchTree "
                         "(default 1; 0 emits plain switches only)")
    args = ap.parse_args(argv)

    sources = []
    for path in args.inputs:
        with open(path) as f:
            text = f.read()
        if args.intern_emit:
            text = intern_emit(text)
        sources.append((os.path.relpath(path), text))
    module = args.module or os.path.splitext(os.path.basename(args.inputs[0]))[0]
    try:
        result = translate(sources, module, keep_going=args.keep_going, robust=args.robust,
                           switch_tree_floor=args.switch_tree_floor)
    except SlotLimitError as err:
        # Exit status 3, which generate.sh does not let --keep-going hide.
        print(f"error: {err}", file=sys.stderr)
        return 3
    except WgslError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    if args.out:
        with open(args.out, "w") as f:
            f.write(result.cpp)
    else:
        sys.stdout.write(result.cpp)
    if args.support:
        with open(os.path.join(args.support, "Wgsl2EdslSupport.h"), "w") as f:
            f.write(SUPPORT_HEADER)
    if args.report or result.errors:
        total = sum(n for _, n, _, _ in result.coverage)
        ok = sum(n for _, n, good, _ in result.coverage if good)
        fns = len(result.coverage)
        good_fns = sum(1 for c in result.coverage if c[2])
        print(f"{module}: {good_fns}/{fns} functions, {ok}/{total} lines "
              f"({100.0 * ok / max(total, 1):.1f}%) translated", file=sys.stderr)
        for err in result.errors:
            print(f"  {err}", file=sys.stderr)
    return 1 if result.errors else 0


if __name__ == "__main__":
    sys.exit(main())

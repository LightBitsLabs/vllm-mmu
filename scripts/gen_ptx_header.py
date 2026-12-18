#!/usr/bin/env python3
"""Generate a C header embedding a PTX text file as a NUL-terminated string."""
import sys


def escape_line(line: str) -> str:
    out = []
    for ch in line:
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\t":
            out.append("\\t")
        elif 32 <= ord(ch) < 127:
            out.append(ch)
        else:
            out.append("\\x%02x" % ord(ch))
    return "".join(out)


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: gen_ptx_header.py <in.ptx> <out.h>", file=sys.stderr)
        return 2
    src, dst = sys.argv[1], sys.argv[2]
    with open(src, "r", encoding="utf-8") as f:
        lines = f.readlines()
    parts = ['/* auto-generated from %s - do not edit */\n' % src,
             "#ifndef _VLLM_FORT_PTX_H_\n#define _VLLM_FORT_PTX_H_\n",
             "static const char VLLM_FORT_PTX_SRC[] =\n"]
    for line in lines:
        parts.append('  "%s"\n' % escape_line(line))
    parts.append("  ;\n#endif\n")
    with open(dst, "w", encoding="utf-8") as f:
        f.write("".join(parts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

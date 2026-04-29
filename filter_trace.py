"""
从 txpu_trace.log 中筛选含有 "_C" 的行并打印。

Usage:
    python filter_trace.py [trace_file]
"""

import sys

trace_file = sys.argv[1] if len(sys.argv) > 1 else "/tmp/txpu_trace.log"

with open(trace_file) as f:
    lines = [l.rstrip() for l in f if "_C" in l and l.startswith("op_trace:")]

print(f"共 {len(lines)} 行\n")
for line in lines:
    print(line)

#!/usr/bin/env python3
"""Marks the SER reorder points of a 6d7fe7745ab9c6d8 compute source in place.

The compute program does not change: LARP_REORDER expands to nothing and the
raygen-only lines sit behind LARP_RAYGEN, so the compute DXIL stays the same
bytes. shaders/ser/6d7fe7745ab9c6d8.raygen.hlsl includes the file with
LARP_RAYGEN set and defines LARP_REORDER.

Edits (each asserted):
- after the view_heap_layout include: the empty default of LARP_REORDER;
- the lane's index in its group (_165): under LARP_RAYGEN the group index the
  raygen wrapper derives from DispatchRaysIndex, since a raygen wave is not a group;
- before each site's `if (rq.CommittedStatus() == COMMITTED_TRIANGLE_HIT)`:
  LARP_REORDER(<site>, rq), the site taken from the `// Site N` comment above it;
- the compute entry point behind #ifndef LARP_RAYGEN.
"""
import re
import sys

path = sys.argv[1]
src = open(path).read()
if "LARP_REORDER" in src:
    sys.exit(f"{path}: already marked")

inc = '#include "view_heap_layout.hlsli"\n'
assert src.count(inc) == 1
src = src.replace(inc, inc + "\n#ifndef LARP_REORDER\n#define LARP_REORDER(site, q)\n#endif\n", 1)

lane = re.compile(r"(    uint _159 = WaveReadLaneFirst\(gl_LocalInvocationIndex\);\n    uint _165 = .*\n)")
m = lane.findall(src)
assert len(m) == 1, m
assert len(re.findall(r"\b_159\b", src)) == 2, "_159 has a use besides _165"
src = src.replace(m[0], "#ifdef LARP_RAYGEN\n    uint _165 = gl_LocalInvocationIndex;\n#else\n" + m[0] + "#endif\n", 1)

out, site, marked = [], None, []
for line in src.split("\n"):
    s = re.search(r"// Site (\d) \(console", line)
    if s:
        site = int(s.group(1))
    if line.strip() == "if (rq.CommittedStatus() == COMMITTED_TRIANGLE_HIT)":
        assert site is not None and site not in marked, (site, marked)
        indent = line[: len(line) - len(line.lstrip())]
        out.append(f"{indent}LARP_REORDER({site}u, rq);")
        marked.append(site)
    out.append(line)
src = "\n".join(out)
assert sorted(marked) == [1, 2, 3, 4, 5, 6, 7], marked

entry = "[WaveSize(32)]\n[numthreads(32, 1, 1)]\nvoid main(SPIRV_Cross_Input stage_input)\n"
assert src.count(entry) == 1
head, tail = src.split(entry)
close = tail.index("\n}\n") + 3
src = head + "#ifndef LARP_RAYGEN\n" + entry + tail[:close] + "#endif\n" + tail[close:]

open(path, "w").write(src)
print(f"{path}: reorder points at sites {marked}")

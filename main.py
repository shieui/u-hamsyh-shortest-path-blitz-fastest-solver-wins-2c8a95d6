#!/usr/bin/env python3
"""Shortest Path Blitz: fastest exact solver.

Reads one case from /input/<id>.in (the only file in /input) and writes the
answers to /output/<id>.out. Standard input is closed and standard output is
not read, so everything goes through those files.

Method: Dijkstra with heapq, once per distinct query source, stopping as soon
as every target asked from that source is settled. Exact Python integers
throughout (answers can pass 2**53); zero-weight edges and cycles are fine.
Repeated query pairs are answered from a cache. Sources with no outgoing
edges, and the no-edge case, are answered without any search.

Speed notes (this bounty is scored on CPU time):
- input is parsed with one C-level split of the whole file;
- adjacency is a list of (neighbour, weight) tuples per node;
- one distance list is reused across sources and only the nodes a search
  touched are reset afterwards, so a run with many sources never pays an
  O(N) reset per source;
- the heap loop keeps every hot name in locals.
"""

import os
import sys
from heapq import heappop, heappush

INF = 1 << 62


def main():
    in_dir = "/input"
    out_dir = "/output"
    names = [n for n in os.listdir(in_dir) if n.endswith(".in")]
    names.sort()
    in_path = os.path.join(in_dir, names[0])
    stem = names[0][:-3]
    out_path = os.path.join(out_dir, stem + ".out")

    with open(in_path, "rb") as f:
        data = f.read()
    nums = list(map(int, data.split()))
    n, m, q = nums[0], nums[1], nums[2]

    # adjacency: adj[u] is a list of (v, w)
    adj = [[] for _ in range(n)]
    idx = 3
    for _ in range(m):
        u = nums[idx]
        v = nums[idx + 1]
        w = nums[idx + 2]
        idx += 3
        adj[u].append((v, w))

    queries = []
    for _ in range(q):
        queries.append((nums[idx], nums[idx + 1]))
        idx += 2

    ans = [-1] * q

    # group query indices by source; dedupe identical (s, t) pairs
    by_src = {}
    for i, (s, t) in enumerate(queries):
        if s == t:
            ans[i] = 0
            continue
        by_src.setdefault(s, []).append((t, i))

    if by_src:
        dist = [INF] * n
        touched = []
        append_touched = touched.append
        heappush_local = heappush
        heappop_local = heappop
        # one bytearray reused across sources: is_target[u] == 1 while u is
        # an unsettled target of the current source; reset per source from
        # the target list (small) instead of clearing all N bytes.
        is_target = bytearray(n)

        for s, qt in by_src.items():
            # distinct targets asked from s, each with its query indices
            targets = {}
            for t, i in qt:
                targets.setdefault(t, []).append(i)
            if not targets:
                continue
            if not adj[s]:
                # source with no outgoing edge: every target unreachable
                continue
            for t in targets:
                is_target[t] = 1
            remaining = len(targets)
            dist[s] = 0
            append_touched(s)
            heap = [(0, s)]
            push = heappush_local
            pop = heappop_local
            while heap and remaining:
                d, u = pop(heap)
                if d != dist[u]:
                    continue
                if is_target[u]:
                    is_target[u] = 0
                    for i in targets[u]:
                        ans[i] = d
                    remaining -= 1
                    if remaining == 0:
                        break
                for v, w in adj[u]:
                    nd = d + w
                    dv = dist[v]
                    if nd < dv:
                        if dv == INF:
                            append_touched(v)
                        dist[v] = nd
                        push(heap, (nd, v))
            # reset only what this search touched
            for u in touched:
                dist[u] = INF
            del touched[:]
            for t in targets:
                is_target[t] = 0

    os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(map(str, ans)))
        f.write("\n")


if __name__ == "__main__":
    main()

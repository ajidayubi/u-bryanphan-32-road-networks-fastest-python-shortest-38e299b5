"""32 Road Networks: fastest Python shortest paths.

Reads T weighted directed maps from the single file in /input and writes
one "reachable_count distance_sum" line per map to the matching file in
/output (stdin/stdout with the same format when there is no /input file).

Method, in prose: the whole input is a flat list of decimal integers
separated by single spaces and newlines, so the separators are translated
to commas in C and the resulting array literal is parsed by the C JSON
scanner, which is roughly twice as fast as splitting and converting each
token in Python.  Each map's roads are sliced out of the flat list by
stride (starts, ends, lengths) and packed into one integer per road,
(length << 13) | end, since there are at most 5000 nodes; self-loops are
dropped because a settled node's own distance can never improve through
one.  Very dense maps (more than twice as many roads as node pairs) keep
only the shortest road between each ordered pair, found with a dict, so
the relaxation loop never scans parallel roads that cannot matter.

Shortest paths run from all hubs at once.  When every road is short
(max length at most 128) and the map is dense enough that distances fill
in without long empty gaps, a Dial circular-bucket frontier indexed by
distance modulo (max length + 1) settles nodes in order with plain list
append/pop.  Otherwise a binary heap holds one packed integer per entry,
(distance << 13) | node, so a relaxation pushes base + packed_road
directly.  A bytearray marks settled nodes, stale heap or bucket entries
are skipped, and the reachable count and distance sum are accumulated at
settle time, stopping as soon as every node has settled.
"""

from _heapq import heappop, heappush, heapify
from _json import make_scanner
from os import listdir


class _ScanContext:
    """Attributes the C JSON scanner reads from its context object."""

    object_hook = None
    object_pairs_hook = None
    parse_float = float
    parse_int = int
    strict = True
    memo = {}

    @staticmethod
    def parse_constant(text):
        return float(text)


_scan = make_scanner(_ScanContext())
_SEPARATORS = bytes.maketrans(b" \n", b",,")


def parse_ints(data):
    """Parse every integer in the input with the C JSON scanner."""
    if not data:
        return [0]
    if data[-1:] == b"\n":
        data = data[:-1]
    return _scan("[" + data.translate(_SEPARATORS).decode() + "]", 0)[0]


def solve(data):
    """Return the answer bytes for one whole input file."""
    ints = parse_ints(data)
    lines = []
    pos = 1
    for _ in range(ints[0]):
        n, m, s = ints[pos], ints[pos + 1], ints[pos + 2]
        pos += 3
        hubs = ints[pos:pos + s]
        pos += s
        if m == 0:
            lines.append("%d 0" % s)
            continue
        if s == n:
            pos += 3 * m
            lines.append("%d 0" % n)
            continue
        starts = ints[pos:pos + 3 * m:3]
        ends = ints[pos + 1:pos + 3 * m:3]
        lengths = ints[pos + 2:pos + 3 * m:3]
        pos += 3 * m
        adj = [[] for _ in range(n)]
        if m > 2 * n * n:
            best = {}
            for u, v, w in zip(starts, ends, lengths):
                if u == v:
                    continue
                key = (u << 13) | v
                old = best.get(key)
                if old is None or w < old:
                    best[key] = w
            for key, w in best.items():
                adj[key >> 13].append((w << 13) | (key & 8191))
        else:
            for u, v, w in zip(starts, ends, lengths):
                if u != v:
                    adj[u].append((w << 13) | v)
        dist = [1 << 60] * n
        done = bytearray(n)
        count = 0
        total = 0
        max_w = max(lengths)
        if max_w <= 128 and m >= 2 * n:
            # Dial circular buckets: pending distances lie within
            # [cur, cur + max_w], so modulo (max_w + 1) never collides.
            size = max_w + 1
            buckets = [[] for _ in range(size)]
            for hub in hubs:
                dist[hub] = 0
                buckets[0].append(hub)
            pending = s
            cur = 0
            while pending and count < n:
                bucket = buckets[cur % size]
                while bucket:
                    u = bucket.pop()
                    pending -= 1
                    if done[u] or dist[u] != cur:
                        continue
                    done[u] = 1
                    count += 1
                    total += cur
                    if count == n:
                        break
                    for road in adj[u]:
                        v = road & 8191
                        nd = cur + (road >> 13)
                        if nd < dist[v]:
                            dist[v] = nd
                            buckets[nd % size].append(v)
                            pending += 1
                cur += 1
        else:
            heap = list(hubs)
            heapify(heap)
            for hub in hubs:
                dist[hub] = 0
            while heap:
                key = heappop(heap)
                u = key & 8191
                if done[u]:
                    continue
                done[u] = 1
                d = key >> 13
                count += 1
                total += d
                if count == n:
                    break
                base = key & ~8191
                for road in adj[u]:
                    v = road & 8191
                    nd = d + (road >> 13)
                    if nd < dist[v]:
                        dist[v] = nd
                        heappush(heap, base + road)
        lines.append("%d %d" % (count, total))
    return ("\n".join(lines) + "\n").encode() if lines else b""


def main():
    try:
        names = [name for name in listdir("/input") if name.endswith(".in")]
    except OSError:
        names = []
    if names:
        name = names[0]
        with open("/input/" + name, "rb") as fh:
            data = fh.read()
        with open("/output/" + name[:-3] + ".out", "wb") as fh:
            fh.write(solve(data))
    else:
        import sys

        sys.stdout.buffer.write(solve(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()


# Dial bound, restated: with every road at most 128 long and at least as
# many roads as twice the nodes, pending bucket distances stay inside one
# window of size max_w + 1, so the circular buckets never alias two
# different distances onto the same list.

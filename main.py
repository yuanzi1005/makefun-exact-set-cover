"""Exact minimum set cover, least CPU.

Input: T cases; each has U M then M lines of k + k indices.
Output per case: the minimum number of subsets covering all
of {0..U-1}, or -1 when the union is not the full set.

Method: bitmask branch and bound. Root reduction drops empty,
duplicate and strictly dominated subsets. A few greedy passes
with different tie-breaks give the first upper bound. Search
branches on the uncovered element with the fewest covering
subsets (MRV), tries candidates by descending new coverage,
prunes with a top-k gain lower bound, and memoises the best
depth seen for each uncovered mask.
"""

import sys

sys.setrecursionlimit(10000)


def greedy_bound(masks, full, mode):
    """One greedy cover; mode changes how ties are broken."""
    uncovered = full
    used = 0
    while uncovered:
        best_mask = 0
        best_key = None
        for mask in masks:
            gain = (mask & uncovered).bit_count()
            if gain == 0:
                continue
            if mode == 0:
                key = (gain, mask.bit_count())
            elif mode == 1:
                key = (gain, -mask.bit_count())
            else:
                # Prefer sets whose elements are rarely covered
                # elsewhere is costly; approximate with gain
                # squared over total size, kept integral.
                key = (gain * gain * 64 // mask.bit_count(), gain)
            if best_key is None or key > best_key:
                best_key = key
                best_mask = mask
        uncovered &= ~best_mask
        used += 1
    return used


def solve_one(universe, raw_masks):
    full = (1 << universe) - 1
    union = 0
    for mask in raw_masks:
        union |= mask
    if union != full:
        return -1
    if full == 0:
        return 0

    # Root reduction: dedupe, drop empties and true subsets.
    masks = sorted(set(raw_masks) - {0}, key=lambda m: -m.bit_count())
    kept = []
    for mask in masks:
        dominated = False
        for other in kept:
            if mask | other == other:
                dominated = True
                break
        if not dominated:
            kept.append(mask)
    masks = kept

    # Element -> indices of subsets covering it.
    covering = [[] for _ in range(universe)]
    for idx, mask in enumerate(masks):
        rest = mask
        while rest:
            low = rest & -rest
            covering[low.bit_length() - 1].append(idx)
            rest ^= low

    best = min(greedy_bound(masks, full, mode) for mode in range(3))
    memo = {}

    def search(uncovered, depth):
        nonlocal best
        if uncovered == 0:
            if depth < best:
                best = depth
            return
        seen = memo.get(uncovered)
        if seen is not None and seen <= depth:
            return
        memo[uncovered] = depth

        remaining = uncovered.bit_count()
        gains = []
        max_gain = 0
        for mask in masks:
            gain = (mask & uncovered).bit_count()
            if gain:
                gains.append(gain)
                if gain > max_gain:
                    max_gain = gain
        # Cheap bound first, then the stronger top-k bound:
        # the smallest k whose k largest gains reach the
        # number of uncovered elements lower-bounds the rest.
        if depth + (remaining + max_gain - 1) // max_gain >= best:
            return
        gains.sort(reverse=True)
        covered = 0
        lower = 0
        for gain in gains:
            covered += gain
            lower += 1
            if covered >= remaining:
                break
        if depth + lower >= best:
            return

        # Branch on the uncovered element with the fewest
        # covering subsets; a count of one forces that subset.
        branch = None
        rest = uncovered
        while rest:
            low = rest & -rest
            element = low.bit_length() - 1
            options = covering[element]
            if branch is None or len(options) < len(branch):
                branch = options
                if len(options) == 1:
                    break
            rest ^= low

        candidates = []
        tried = set()
        for idx in branch:
            new_part = masks[idx] & uncovered
            if new_part in tried:
                continue
            tried.add(new_part)
            candidates.append((new_part.bit_count(), masks[idx]))
        # Largest new coverage first finds good covers early,
        # which is what makes the bounds above prune hard.
        candidates.sort(reverse=True)
        for _, mask in candidates:
            search(uncovered & ~mask, depth + 1)

    search(full, 0)
    return best


def main():
    data = list(map(int, sys.stdin.buffer.read().split()))
    if not data:
        return
    pos = 0
    cases = data[pos]
    pos += 1
    answers = []
    for _ in range(cases):
        if pos >= len(data):
            break
        universe = data[pos]
        count = data[pos + 1]
        pos += 2
        masks = []
        for _ in range(count):
            size = data[pos]
            pos += 1
            mask = 0
            for element in data[pos:pos + size]:
                mask |= 1 << element
            pos += size
            masks.append(mask)
        answers.append(str(solve_one(universe, masks)))
    sys.stdout.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()

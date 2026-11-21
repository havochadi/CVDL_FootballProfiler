"""Joining tracklets into player segments: Group A's part of full-match analysis stage 3.

In the main repository this file (football_profiler/match_events.py) also holds Group D's
possession and event rules. Only the segment joining is Group A's, and only it is kept here;
its code is the same as there.
"""
from __future__ import annotations

import numpy as np

# Tracklet stitching inside one continuous view.
STITCH_MAX_GAP_S = 1.2
STITCH_BASE_M = 1.8
STITCH_SPEED = 7.5            # m/s a player can plausibly cover while unobserved
# Possession: touches are velocity-change kicks at a player, or sustained close control.


def stitch(people, max_gap_s=STITCH_MAX_GAP_S):
    """Join consecutive tracklets of one person within a view by motion continuity.

    Returns a mapping tracklet -> segment id. Only same-team, same-role,
    non-overlapping tracklets whose end and start positions are reachable are
    joined, greedily by distance.
    """
    q = people[np.isfinite(people.x)]
    if q.empty:
        return {}
    ends = q.sort_values('sample').groupby('tracklet').agg(
        view=('view_shot', 'first'), team=('team', 'first'), role=('role', 'first'),
        t0=('time_s', 'min'), t1=('time_s', 'max'),
        x0=('x', 'first'), y0=('y', 'first'), x1=('x', 'last'), y1=('y', 'last'))
    parent = {k: k for k in ends.index}

    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    candidates = []
    for view, group in ends.groupby('view'):
        g = group.sort_values('t0')
        for a in g.itertuples():
            later = g[(g.t0 > a.t1) & (g.t0 - a.t1 <= max_gap_s) & (g.team.fillna('') == (a.team or '')) &
                      (g.role == a.role)]
            for b in later.itertuples():
                gap = b.t0 - a.t1
                dist = float(np.hypot(b.x0 - a.x1, b.y0 - a.y1))
                if dist <= STITCH_BASE_M + STITCH_SPEED * gap:
                    candidates.append((dist + 2 * gap, a.Index, b.Index))
    used_end, used_start = set(), set()
    for _, a, b in sorted(candidates):
        if a in used_end or b in used_start or root(a) == root(b):
            continue
        used_end.add(a); used_start.add(b)
        parent[root(b)] = root(a)
    return {k: 'seg-' + root(k) for k in ends.index}

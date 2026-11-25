"""Write possession.json for analyses made before it was saved, without re-running detection or changing anything else.

The live "Model estimates" panel in the Studio sums possession spells up to the video's playhead. New analyses save the
spells (match_pipeline.write_possession); this script recomputes them for existing halves and whole matches from the
saved raw evidence (the same CPU stages a post-processing run uses, the GPU is not needed) and writes only
possession.json. It then checks, per recording, that the spells add up to the possession share and the time on the
ball already in match_stats.json, and says so when they do not. Run it with the settings the analysis ran with (for the
matches re-run in November that includes PITCHPROFILE_KIT_REFERENCE, see FULL_MATCH_ANALYSIS.md): otherwise Team A and
Team B can come out swapped (they do for Chelsea v Manchester United) and that recording's check fails.

Usage (from PitchProfile/):
  .\\.venv\\Scripts\\python.exe scripts\\write_possession_timeline.py                 every analysed half and whole match
  .\\.venv\\Scripts\\python.exe scripts\\write_possession_timeline.py --match Chelsea  only ids containing the text
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from football_profiler import match_merge as MM  # noqa: E402
from football_profiler import match_pipeline as MP  # noqa: E402
from football_profiler import storage as S  # noqa: E402


def check(identifier, spells):
    """(ok, text): the spells against the possession saved in match_stats.json."""
    stats = S.read_json(S.dataset_dir(identifier) / 'match_stats.json', {})
    saved = {t['team']: t for t in stats.get('teams', [])}
    problems = []
    for team in ('A', 'B'):
        mine = float(spells[spells.team.eq(team)].duration_s.sum()) if len(spells) else 0.0
        theirs = ((saved.get(team) or {}).get('on_ball') or {}).get('time_on_ball_s')
        if theirs is None or abs(mine - theirs) > 0.5:
            problems.append(f'{team}: spells {mine:.1f} s, match_stats {theirs}')
    total = float(spells.duration_s.sum()) if len(spells) else 0.0
    share_a = float(spells[spells.team.eq('A')].duration_s.sum() / total) if total else None
    saved_a = (saved.get('A') or {}).get('possession_share')
    if share_a is not None and saved_a is not None and abs(share_a - saved_a) > .002:
        problems.append(f'share A {share_a:.3f} against {saved_a:.3f}')
    return not problems, '; '.join(problems) or f'{len(spells)} spells, {total / 60:.1f} min, A {100 * (share_a or 0):.1f}%'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--match', default='', help='only recordings whose id contains this text')
    args = parser.parse_args()
    wholes = {k: v for k, v in MM.halves_by_match().items() if args.match.lower() in k.lower()}
    failed = 0
    for whole_id, (first_id, second_id) in sorted(wholes.items()):
        if not (S.dataset_dir(whole_id) / 'manifest.json').is_file():
            print(f'{whole_id}: no whole match built, skipped')
            continue
        offset = float((S.read_json(S.dataset_dir(whole_id) / 'manifest.json') or {}).get('second_half_offset_s') or 0)
        first, second = MP.half_state(first_id), MP.half_state(second_id)
        for half_id, state in ((first_id, first), (second_id, second)):
            ok, text = check(half_id, state['spells'])
            MP.write_possession(S.dataset_dir(half_id), state['spells'])
            print(f'{half_id}: {"ok" if ok else "DIFFERS"} · {text}', flush=True)
            failed += not ok
        spells = MM.combine(first, second, offset)['spells']
        ok, text = check(whole_id, spells)
        MP.write_possession(S.dataset_dir(whole_id), spells)
        print(f'{whole_id}: {"ok" if ok else "DIFFERS"} · {text}', flush=True)
        failed += not ok
    if failed:
        print(f'{failed} recording(s) differ from match_stats.json: the file was written, but their live possession will not end on the saved total.')
        sys.exit(1)


if __name__ == '__main__':
    main()

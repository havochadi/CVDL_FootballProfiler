"""Compare two analyses of the same matches (for example before and after the detector was retrained).

Reads the saved output of each analysis, never the video, and writes evidence/rerun_comparison.json for the
studio's performance pages: per match, the detector's measurements, how many players were named and how many
events were found, before and after.

    python scripts/evaluation/compare_reruns.py --before D:/backup/data/datasets
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from football_profiler import storage as S  # noqa: E402
from football_profiler import studio_insights as SI  # noqa: E402


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def summary(identifier, directory):
    data = SI.whole_metrics(identifier, directory / identifier)
    halves = [h for h in data['halves'] if h.get('samples')]
    if not halves:
        return None
    return {
        'weights': sorted({h.get('weights') for h in halves if h.get('weights')}),
        'players_per_frame': mean([h['players_per_frame']['mean'] for h in halves]),
        'confidence_mean': mean([h.get('confidence_mean') for h in halves]),
        'tracklets': sum(h['tracklets'] for h in halves),
        'tracklet_mean_s': mean([h.get('tracklet_mean_s') for h in halves]),
        'boxes': sum(h['boxes'] for h in halves),
        'ball_candidate_share': mean([h.get('ball_candidate_share') for h in halves]),
        'profiles': data['identity']['profiles'], 'with_number': data['identity']['with_number'],
        'named_share': data['identity']['named_share'],
        'events': data['events']['total'], 'credited_share': data['events']['credited_share'],
        'pitch_valid_share': mean([h['pitch'].get('valid_share') for h in halves]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--before', required=True, help='datasets folder of the earlier analysis')
    parser.add_argument('--after', default=str(S.DATA / 'datasets'), help='datasets folder of the later analysis')
    parser.add_argument('--out', default=str(S.EVIDENCE / 'rerun_comparison.json'))
    args = parser.parse_args()
    before_dir, after_dir = Path(args.before), Path(args.after)
    matches = []
    for path in sorted(after_dir.glob('sn-*/manifest.json')):
        identifier = path.parent.name
        manifest = json.loads(path.read_text(encoding='utf-8'))
        if not manifest.get('halves') or not (before_dir / identifier / 'manifest.json').is_file():
            continue
        old, new = summary(identifier, before_dir), summary(identifier, after_dir)
        if old and new:
            matches.append({'id': identifier, 'title': manifest.get('title'), 'date': manifest.get('date'),
                            'fixture_teams': manifest.get('fixture_teams'), 'before': old, 'after': new})
            print(identifier, 'players/frame', round(old['players_per_frame'] or 0, 2), '->',
                  round(new['players_per_frame'] or 0, 2))
    report = {'before': str(before_dir), 'after': str(after_dir), 'matches': matches,
              'note': 'Players per frame counts outfield players and goalkeepers at confidence 0.3 or more on '
                      'samples with a usable pitch view. Named share is the share of on-screen player time '
                      'carried by profiles with a shirt number.'}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(S.clean_json(report), indent=1), encoding='utf-8')
    print('wrote', out, len(matches), 'matches')


if __name__ == '__main__':
    main()

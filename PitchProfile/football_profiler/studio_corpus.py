"""Summaries of non-overlapping analysed recordings for the studio."""
from functools import lru_cache

from fastapi import APIRouter

from . import storage as S
from .studio import catalogue_row, run_info

router = APIRouter()


@lru_cache(maxsize=160)
def _row(directory, stamps):
    manifest = S.read_json(directory / 'manifest.json')
    info = run_info(manifest, directory)
    coverage = manifest.get('coverage') or {}
    profiles = manifest.get('players')
    return {**catalogue_row(manifest), 'component_ids': manifest.get('halves') or [], 'samples': info['samples'],
            'pitch_share': coverage.get('pitch_view_share'), 'ball_share': coverage.get('ball_observed_share'),
            'profiles': len(profiles) if profiles is not None else None,
            'identity_share': sum(p.get('jersey') is not None for p in profiles) / len(profiles) if profiles else None,
            'throughput': info['samples_processed'] / info['wall_s']
            if info['wall_s'] and info['samples_processed'] is not None else None}


@router.get('/api/studio/corpus')
def corpus():
    manifests = [m for m in S.datasets() if str(m.get('analysis', '')).startswith('full-match') and m.get('video')]
    covered = {part for m in manifests for part in m.get('halves', [])}
    runs = []
    for m in manifests:
        if m['id'] in covered:
            continue
        directory = S.dataset_dir(m['id'])
        paths = [directory / 'manifest.json', *(directory.parent / h / 'analysis.json' for h in (m.get('halves') or [m['id']]))]
        runs.append(_row(directory, tuple(p.stat().st_mtime_ns if p.is_file() else None for p in paths)))
    return {'runs': runs}

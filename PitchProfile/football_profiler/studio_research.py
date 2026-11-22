"""Compact evidence for the studio's training and evaluation views."""
from __future__ import annotations

import csv
import math

from fastapi import APIRouter

from . import football_models as FM
from . import model_performance as MP
from . import storage as S


router = APIRouter()


def fields(record, *keys):
    return {key: record[key] for key in keys if isinstance(record, dict) and key in record}


def load_report(directory, name):
    try:
        report = S.read_json(directory / (name + '.json'), {})
    except (OSError, ValueError):
        return {}
    return report if isinstance(report, dict) else {}


def epochs(path):
    columns = ('epoch', 'train/box_loss', 'val/box_loss', 'metrics/mAP50(B)', 'metrics/mAP50-95(B)')
    points = []
    try:
        with path.open(encoding='utf-8-sig', newline='') as source:
            for row in csv.DictReader(source, skipinitialspace=True):
                try:
                    point = [float(row[col]) for col in columns]
                except (KeyError, TypeError, ValueError):
                    continue
                if all(map(math.isfinite, point)):
                    points.append(point)
    except (OSError, UnicodeError, csv.Error):
        pass
    return points


def collect(evidence, weights):
    detector, tracking = {}, {}
    for tag, name in [('original', 'detector_footpass_current'), ('trained', 'detector_footpass_yolov8x_football')]:
        r = load_report(evidence, name)
        if r.get('overall'):
            detector[tag] = {**fields(r, 'split', 'every_nth_sample'), 'games': sorted(r.get('games', {})),
                             **fields(r['overall'], 'frames', 'true_player_boxes', 'players_detected',
                                      'players_detected_by_box_height'), 'source': name + '.json'}
    for tag, name in [('original', 'tracking_footpass_roboflow'), ('trained', 'tracking_footpass_retrained')]:
        r = load_report(evidence, name)
        if r.get('scores'):
            tracking[tag] = {**fields(r, 'split', 'halves', 'samples_scored', 'true_boxes', 'shot_sequences'),
                             'per_shot': (r['scores'].get('per_shot') or {}).get('segments', {}),
                             'source': name + '.json'}
    ball = load_report(evidence, 'ball_detection_yolov8x_football_ball_alone')
    search = load_report(evidence, 'ball_path_search')
    # These three strategies used the same two legacy candidate sources in experiment E8.
    picked = next((r for r in search.get('results', []) if r.get('pipeline_costs')
                   and r.get('sources') == 'player_model+ball_model'), {})
    identity = load_report(evidence, 'identity_model_model_legible48')
    appearance = load_report(evidence, 'identity_sn_tracking_mixed_model')
    training = load_report(evidence, 'action_spotter_finetune')
    spotter, _ = MP.spotter(evidence)
    for key, section in spotter['sets'].items():
        report = load_report(evidence, f'action_spotter_{key}_finetuned')
        section.update(videos=len(report.get('videos', [])) or None, tolerance_s=report.get('tolerance_s'))
    rules, _ = MP.rules(evidence)
    evaluation = load_report(evidence, 'event_logic_soccertrack')
    own, own_files = MP.own_labels(evidence)
    detector_logs = {name: epochs(weights / 'detector_v3' / name / 'results.csv')
                     for name in ('yolov8x_football', 'yolo26x')}
    return {
        'detector': detector, 'detector_epochs': detector_logs, 'tracking': tracking,
        'ball': fields(ball, 'frames', 'frames_with_visible_ball', 'visible_frames_by_size',
                       'recall_by_size_at_0.1', 'by_threshold', 'match_px_1080p'),
        'path_search': {**fields(search, 'clips', 'frames', 'frames_with_visible_ball',
                                 'most_confident_candidate_per_frame'),
                        'picked': fields(picked, 'picked_recall', 'picked_precision', 'path_recall', 'path_precision')},
        'identity': {**fields(identity, 'tracklets', 'crops', 'new_reader', 'goalkeeper', 'steps'),
                     'games': len(identity.get('validation_games', []))},
        'appearance': {**fields(appearance, 'clips'),
                       **{k: fields(appearance.get(k), 'pieces', 'accuracy_all')
                          for k in ('appearance_legacy_head', 'appearance_identity_model')}},
        'spotter': spotter['sets'],
        'spotter_training': {'points': [{'step': row['step'], **fields(row.get('validation'), 'class', 'team',
                                            'displacement')} for row in training.get('history', []) if 'step' in row],
                             'training_videos': {k: len(v) for k, v in training.get('train_videos', {}).items()},
                             'validation_clips': (training.get('args') or {}).get('val_clips')},
        'rules': rules or {}, 'match': evaluation.get('match'),
        'counts_by_half': {h: fields(values.get('per_player_pass_counts'), 'pearson', 'spearman', 'players')
                           for h, values in evaluation.get('halves', {}).items()},
        'own_labels': {**fields(own, 'title', 'tolerance_s', 'overall', 'sample'), 'sources': own_files},
    }


@router.get('/api/studio/research')
def research():
    return collect(S.EVIDENCE, FM.weights_dir())

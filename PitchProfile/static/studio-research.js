import { esc, number, pct } from './studio-views.js';
const palette = ['#c2f36b', '#78bfff', '#f4bd81'];
export function reportCard(title, description, visual) {
  return `<article class="report-card"><h3>${esc(title)}</h3><p>${esc(description)}</p>${visual}</article>`;
}
const missing = '<p class="empty">No saved measurements for this plot.</p>';
function legend(labels) {
  return (
    '<div class="plot-legend">' +
    labels.map((s, i) => `<span style="--ink:${palette[i]}">${esc(s)}</span>`).join('') +
    '</div>'
  );
}
export function paired(rows, labels, scale = 100, suffix = '%') {
  if (!rows.some((r) => r.slice(1).some(Number.isFinite))) return missing;
  return (
    legend(labels) +
    '<div class="plot-bars">' +
    rows
      .map(
        ([name, ...v]) =>
          `<div><strong>${esc(name)}</strong>${v.map((n, i) => `<div class="sample-bar"><i style="width:${Number.isFinite(n) ? Math.min(100, (100 * n) / scale) : 0}%;--ink:${palette[i]}"></i><span>${Number.isFinite(n) ? number(n, scale === 1 ? 3 : 1) + suffix : '—'}</span></div>`).join('')}</div>`,
      )
      .join('') +
    '</div>'
  );
}
const percent = (v) => (Number.isFinite(v) ? 100 * v : null);
export function curves(rows, labels, xlabel, unit) {
  rows = rows.filter((r) => r.every(Number.isFinite));
  if (!rows.length) return missing;
  const xmin = rows[0][0],
    xmax = rows.at(-1)[0],
    max = Math.max(0.01, ...rows.flatMap((r) => r.slice(1)));
  const x = (n) => 44 + ((n - xmin) / Math.max(0.0001, xmax - xmin)) * 407,
    y = (n) => 136 - (n / max) * 109;
  const grid = [0, 0.5, 1]
    .map(
      (k) =>
        `<path d="M44 ${y(k * max)}H451"/><text x="36" y="${y(k * max) + 4}" text-anchor="end">${number(k * max, 2)}</text>`,
    )
    .join('');
  const paths = labels
    .map(
      (s, i) =>
        `<polyline stroke="${palette[i]}" points="${rows.map((r) => x(r[0]) + ',' + y(r[i + 1])).join(' ')}"/>${rows.map((r) => `<circle cx="${x(r[0])}" cy="${y(r[i + 1])}" r="2.5" fill="${palette[i]}"><title>${esc(xlabel)} ${r[0]} · ${esc(s)} ${number(r[i + 1], 3)}</title></circle>`).join('')}`,
    )
    .join('');
  return (
    legend(labels) +
    `<svg class="study-line" viewBox="0 0 470 172" role="img" aria-label="${esc(labels.join(' and ') + ' by ' + xlabel)}"><g class="study-grid">${grid}<text x="5" y="14">${esc(unit)}</text><text x="44" y="159">${number(xmin, 2)}</text><text x="250" y="159" text-anchor="middle">${esc(xlabel)}</text><text x="451" y="159" text-anchor="end">${number(xmax, 2)}</text></g>${paths}</svg><details class="plot-values"><summary>Measured values</summary><table><thead><tr>${[xlabel, ...labels].map((s) => '<th>' + esc(s) + '</th>').join('')}</tr></thead><tbody>${rows.map((r) => '<tr>' + r.map((v) => '<td>' + number(v, 3) + '</td>').join('') + '</tr>').join('')}</tbody></table></details>`
  );
}
const comparison = (a, b) =>
  Object.keys({ ...a, ...b }).map((k) => [k, percent(a?.[k]), percent(b?.[k])]);
export function researchView(d, key = 'A') {
  if (key === 'overview') {
    const log = d.detector_epochs.yolov8x_football || [],
      sets = Object.values(d.spotter);
    const items = [
      [
        'FOOTPASS player recall',
        d.detector.trained?.players_detected,
        d.detector.original?.players_detected,
      ],
      [
        'SoccerNet appearance matching accuracy',
        d.appearance.appearance_identity_model?.accuracy_all,
        d.appearance.appearance_legacy_head?.accuracy_all,
      ],
      ...sets.map((s) => [
        s.name.split(',')[0] + ' action spotting mAP',
        s.mean_average_precision.finetuned,
        s.mean_average_precision.published,
      ]),
    ];
    return (
      '<div class="research-grid">' +
      reportCard(
        'What changed after training?',
        'Each row compares two versions on the same task and evaluation set. Recall, matching accuracy and mAP measure different outcomes.',
        paired(
          items.map(([label, now, before]) => [label, percent(now), percent(before)]),
          ['Project model', 'Baseline'],
        ),
      ) +
      reportCard(
        'Inside the detector training run',
        'YOLOv8x football · box-regression loss logged on training and validation examples. Lower values mean a closer box fit.',
        curves(
          log.map((r) => r.slice(0, 3)),
          ['Training', 'Validation'],
          'Epoch',
          'Box loss',
        ),
      ) +
      reportCard(
        'Reading more shirts at a cost',
        'CLIP identity model on FOOTPASS validation games. The acceptance threshold trades the share of tracklets read against correctness among those readings.',
        curves(
          (d.identity.new_reader || []).map((r) => [
            r.min_confidence,
            percent(r.accuracy),
            percent(r.read_share),
          ]),
          ['Read accuracy', 'Tracklets read'],
          'Confidence threshold',
          'Percent',
        ),
      ) +
      reportCard(
        'Which actions improved?',
        'FOOTPASS · class average precision for the fine-tuned and published spotters on held-out footage.',
        paired(
          Object.entries(d.spotter.footpass_val?.average_precision || {}).map(([k, r]) => [
            k,
            percent(r.finetuned),
            percent(r.published),
          ]),
          ['Fine-tuned', 'Published'],
        ),
      ) +
      '</div>'
    );
  }
  let charts = [];
  if (key === 'A') {
    const a = d.detector.original,
      b = d.detector.trained,
      log = d.detector_epochs.yolov8x_football || [];
    charts = [
      reportCard(
        'Detector learning curve',
        'YOLOv8x football fine-tuning · training and validation box regression loss per epoch.',
        curves(
          log.map((r) => r.slice(0, 3)),
          ['Training', 'Validation'],
          'Epoch',
          'Box loss',
        ),
      ),
      reportCard(
        'Player recall by box height',
        `FOOTPASS validation · ${number(b?.frames)} sampled frames and ${number(b?.true_player_boxes)} labelled player boxes.`,
        paired(comparison(b?.players_detected_by_box_height, a?.players_detected_by_box_height), [
          'Retrained detector',
          'Original detector',
        ]),
      ),
      reportCard(
        'Tracking across shots',
        `FOOTPASS · ${number(d.tracking.trained?.shot_sequences)} shot sequences. Scores on the 0–100 scale.`,
        paired(
          ['HOTA', 'DetA', 'AssA', 'IDF1'].map((k) => [
            k,
            d.tracking.trained?.per_shot?.[k],
            d.tracking.original?.per_shot?.[k],
          ]),
          ['Retrained detector', 'Original detector'],
          100,
          '',
        ),
      ),
      reportCard(
        'Detector validation precision',
        'Validation mean average precision at IoU 0.50 and averaged over IoU 0.50–0.95.',
        curves(
          log.map((r) => [r[0], 100 * r[3], 100 * r[4]]),
          ['mAP50', 'mAP50–95'],
          'Epoch',
          'mAP (%)',
        ),
      ),
    ];
  } else if (key === 'B') {
    const b = d.ball,
      p = d.path_search;
    charts = [
      reportCard(
        'Ball confidence sweep',
        `${number(b.frames_with_visible_ball)} annotated visible-ball frames. Raising the reporting threshold changes precision and recall.`,
        curves(
          (b.by_threshold || []).map((r) => [r.min_confidence, percent(r.precision), percent(r.recall)]),
          ['Precision', 'Recall'],
          'Confidence threshold',
          'Percent',
        ),
      ),
      reportCard(
        'Small-ball recall',
        'Recall by annotated ball size at a confidence threshold of 0.1.',
        paired(
          Object.entries(b['recall_by_size_at_0.1'] || {}).map(([k, v]) => [k, percent(v)]),
          ['Ball recall'],
        ),
      ),
      reportCard(
        'Ball path selection',
        `${number(p.clips)} labelled clips · compares two selection strategies using the same candidate sources.`,
        paired(
          ['precision', 'recall'].map((k) => [
            k,
            percent(p.picked?.['picked_' + k]),
            percent(p.most_confident_candidate_per_frame?.[k]),
          ]),
          ['Path-selected detections', 'Highest-confidence candidate'],
        ),
      ),
    ];
  } else if (key === 'C') {
    const i = d.identity,
      a = d.appearance;
    charts = [
      reportCard(
        'Shirt reading at different thresholds',
        `${number(i.tracklets)} tracklets · ${number(i.games)} validation games. Accuracy is measured among accepted readings.`,
        curves(
          (i.new_reader || []).map((r) => [
            r.min_confidence,
            percent(r.accuracy),
            percent(r.read_share),
          ]),
          ['Read accuracy', 'Tracklets read'],
          'Reader threshold',
          'Percent',
        ),
      ),
      reportCard(
        'Appearance matching',
        `SoccerNet · ${number(a.clips)} clips, ${number(a.appearance_identity_model?.pieces)} evaluated pieces.`,
        paired(
          [
            [
              'Correct matches',
              percent(a.appearance_identity_model?.accuracy_all),
              percent(a.appearance_legacy_head?.accuracy_all),
            ],
          ],
          ['Identity model', 'Legacy head'],
        ),
      ),
      reportCard(
        'Goalkeeper recognition',
        `${number(i.goalkeeper?.tracklets)} goalkeeper tracklets in the identity evaluation.`,
        paired(
          ['precision', 'recall'].map((k) => [k, percent(i.goalkeeper?.[k])]),
          ['Goalkeeper classification'],
        ),
      ),
    ];
  } else if (key === 'D') {
    charts = [
      reportCard(
        'Action spotting on held-out games',
        'Mean average precision of the published and fine-tuned T-DEED checkpoints.',
        paired(
          Object.values(d.spotter).map((s) => [
            s.name,
            percent(s.mean_average_precision.finetuned),
            percent(s.mean_average_precision.published),
          ]),
          ['Fine-tuned', 'Published'],
        ),
      ),
      reportCard(
        'Fine-tuning validation loss',
        'Validation losses recorded at successive training steps. Each series measures a different training objective.',
        curves(
          d.spotter_training.points.map((r) => [r.step, r.class, r.team, r.displacement]),
          ['Class', 'Team', 'Displacement'],
          'Training step',
          'Loss',
        ),
      ),
      reportCard(
        'Loss ablation',
        'Held-out mAP for the two retrained T-DEED loss variants, evaluated on the same games within each row.',
        paired(
          Object.values(d.spotter).map((s) => [
            s.name,
            percent(s.mean_average_precision.tdeed_ablation_partial),
            percent(s.mean_average_precision.tdeed_ablation_hard),
          ]),
          ['Partial-label loss', 'Hard-label loss'],
        ),
      ),
      reportCard(
        'Action-by-action results',
        'FOOTPASS held-out games · average precision and annotated examples per action.',
        paired(
          Object.entries(d.spotter.footpass_val?.average_precision || {}).map(([k, v]) => [
            k + ' · ' + number(v.labels),
            percent(v.finetuned),
            percent(v.published),
          ]),
          ['Fine-tuned', 'Published'],
        ),
      ),
    ];
  } else {
    const r = d.rules;
    charts = [
      reportCard(
        'Do the event rules recover labelled actions?',
        (d.match || 'SoccerTrack') +
          ' · evaluated using reference positions. Pass matching uses a one-second tolerance.',
        paired(
          [
            ['Pass · any player', r.passes_any_player_1s],
            ['Pass · same player', r.passes_same_player_1s],
            ['Carry vs drive', r.carries_vs_drive],
          ].map(([k, v]) => [k, percent(v?.precision), percent(v?.recall)]),
          ['Precision', 'Recall'],
        ),
      ),
      reportCard(
        'Agreement on player pass counts',
        'Correlation between predicted and annotated counts for each player, evaluated separately by half.',
        paired(
          Object.entries(d.counts_by_half).map(([k, v]) => [
            'Half ' + k + ' · ' + number(v.players) + ' players',
            v.pearson,
            v.spearman,
          ]),
          ['Pearson r', 'Spearman ρ'],
          1,
          '',
        ),
      ),
    ];
    const clip = d.own_labels.overall;
    if (clip?.labels)
      charts.push(
        reportCard(
          'Manual check on broadcast footage',
          (d.own_labels.title || 'Labelled clip') +
            ' · ' +
            number(clip.labels) +
            ' manually labelled actions, matched within ' +
            number(d.own_labels.tolerance_s, 1) +
            ' s. Each bar uses the denominator in its label.',
          paired(
            [
              ['Events found / labelled actions', percent(clip.found)],
              ['Correct team / found actions', percent(clip.team_right_when_found)],
              ['Credited / found actions', percent(clip.credited_when_found)],
            ],
            ['Observed share'],
          ),
        ),
      );
  }
  const reports = {
    A: [...Object.values(d.detector), ...Object.values(d.tracking)]
      .map((r) => r.source)
      .concat(
        d.detector_epochs.yolov8x_football?.length ? ['detector_v3/yolov8x_football/results.csv'] : [],
      ),
    B: [
      d.ball.frames && 'ball_detection_yolov8x_football_ball_alone.json',
      d.path_search.frames && 'ball_path_search.json',
    ],
    C: [
      d.identity.tracklets && 'identity_model_model_legible48.json',
      d.appearance.clips && 'identity_sn_tracking_mixed_model.json',
    ],
    D: [
      d.spotter_training.points.length && 'action_spotter_finetune.json',
      ...Object.entries(d.spotter).flatMap(([dataset, r]) =>
        Object.keys(r.mean_average_precision).map(
          (tag) => 'action_spotter_' + dataset + '_' + tag + '.json',
        ),
      ),
    ],
    E: [d.match && 'event_logic_soccertrack.json', ...(d.own_labels.sources || [])],
  }[key].filter(Boolean);
  const summaries = {
    A: [
      ['Original player recall', pct(d.detector.original?.players_detected)],
      ['Retrained player recall', pct(d.detector.trained?.players_detected)],
      ['FOOTPASS labelled boxes', number(d.detector.trained?.true_player_boxes)],
    ],
    B: [
      ['Labelled ball-path clips', number(d.path_search.clips)],
      ['Path search frames', number(d.path_search.frames)],
      ['Frames with a visible ball', number(d.path_search.frames_with_visible_ball)],
    ],
    C: [
      ['Validation tracklets', number(d.identity.tracklets)],
      ['Player crops', number(d.identity.crops)],
      ['Training steps', number(d.identity.steps)],
    ],
    D: [
      ['FOOTPASS published mAP', pct(d.spotter.footpass_val?.mean_average_precision.published)],
      ['FOOTPASS fine-tuned mAP', pct(d.spotter.footpass_val?.mean_average_precision.finetuned)],
      ['Held-out sets', number(Object.keys(d.spotter).length)],
    ],
    E: [
      ['Annotated passes', number(d.rules.passes_any_player_1s?.annotated)],
      ['Predicted passes', number(d.rules.passes_any_player_1s?.predicted)],
      ['Correct time and player', number(d.rules.passes_same_player_1s?.matched)],
    ],
  };
  return (
    '<div class="result-band">' +
    summaries[key]
      .map(([s, v]) => '<div><span>' + esc(s) + '</span><strong>' + esc(v) + '</strong></div>')
      .join('') +
    '</div><div class="research-grid">' +
    charts.join('') +
    '</div>' +
    (reports.length
      ? '<details class="plot-values report-sources"><summary>Source reports for these measurements</summary><ul>' +
        reports.map((s) => '<li>' + esc(s) + '</li>').join('') +
        '</ul></details>'
      : '')
  );
}
let pending;
export function loadResearch() {
  return (pending ??= fetch('/api/studio/research')
    .then((r) => {
      if (!r.ok) throw Error('Evaluation reports could not be loaded.');
      return r.json();
    })
    .catch((e) => {
      pending = null;
      throw e;
    }));
}

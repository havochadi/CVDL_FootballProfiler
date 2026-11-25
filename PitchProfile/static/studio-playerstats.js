/* A player's figures as they stood at the playhead, growing through the match.

   Event counts come from the match's events (the same definitions match_stats.on_ball uses, so the last moment of the
   match shows the whole-match figure); time on screen, distance, sprints and peak speed come from the timeline the
   server rebuilds from the tracks (studio_timeline.py), interpolated between its 10-second points. */
import { esc, number } from './studio-views.js';

const cache = new Map();

export function loadTimeline(match) {
  if (!cache.has(match.id)) {
    cache.set(
      match.id,
      fetch('/api/studio/matches/' + encodeURIComponent(match.id) + '/timeline')
        .then((r) => (r.ok ? r.json() : null))
        .catch(() => null),
    );
  }
  return cache.get(match.id);
}
export const forgetTimelines = () => {
  cache.clear();
  owned.clear();
};

function at(series, step, t) {
  if (!series || !series.length) return null;
  const x = Math.max(0, t) / step;
  const i = Math.min(series.length - 1, Math.floor(x));
  const a = series[i], b = series[Math.min(series.length - 1, i + 1)];
  return a == null || b == null ? a : a + (b - a) * Math.min(1, x - i);
}
// Figures that jump (sprints, peak speed) are read from the nearest point rather than the one before.
const stepAt = (series, step, t) => (series ? series[Math.min(series.length - 1, Math.round(Math.max(0, t) / step))] : null);

/* Counts of one player's events up to time t (events sorted by time). `video` says whether tackles are the spotter's
   expected counts (the sum of its scores) or the rules' counts, as in match_stats. */
export function countEvents(events, id, t, video) {
  const c = { passes: 0, rulePasses: 0, completed: 0, carries: 0, shots: 0, tackles: 0, interceptions: 0, recoveries: 0 };
  for (const e of events) {
    if (e.time_s > t) break;
    if (e.identity !== id) continue;
    const rules = e.model !== 'video';
    if (e.type === 'pass') {
      c.passes += 1;
      if (rules) {
        c.rulePasses += 1;
        if (e.outcome === 'complete') c.completed += 1;
      }
    } else if (e.type === 'carry') c.carries += 1;
    else if (e.type === 'shot') c.shots += 1;
    else if (e.type === 'tackle') c.tackles += video ? (e.model === 'video' ? Number(e.score) || 0 : 0) : rules ? 1 : 0;
    else if (e.type === 'interception') c.interceptions += 1;
    else if (e.type === 'recovery') c.recoveries += 1;
  }
  return c;
}

const capped = (value, top) => (value == null || top == null ? value : Math.min(value, top));
const owned = new Map();                          // match id + player -> { own events, whether the spotter ran }
function eventsOf(m, id) {
  const key = m.id + '|' + id;
  if (!owned.has(key)) owned.set(key, { own: m.events.filter((e) => e.identity === id), video: m.events.some((e) => e.model === 'video') });
  return owned.get(key);
}

/* timeline: the server's series, null if it could not be loaded, undefined while it is loading. */
export function playerRunning(m, id, t, timeline) {
  const p = m.players[id];
  if (!p) return null;
  const { own, video } = eventsOf(m, id);
  const now = countEvents(own, id, t, video);
  const all = countEvents(own, id, Infinity, video);
  const series = timeline?.players?.[id];
  const step = timeline?.step_s || 10;
  const finished = t >= (m.duration_seconds || Infinity) - 1;                    // the last second shows the exact whole-match figures
  const movement = series && finished
    ? { visible_s: p.visible_seconds, distance_m: p.physical?.distance_m, sprints: p.physical?.sprints, top_speed_kmh: p.physical?.top_speed_kmh }
    : series
    ? {
        visible_s: at(series.visible_s, step, t),
        distance_m: at(series.distance_m, step, t),
        sprints: stepAt(series.sprints, step, t),
        // The match's peak is a 98th percentile of every step, which can move either way as steps arrive: so far, it never reads above the whole-match peak.
        top_speed_kmh: capped(stepAt(series.top_speed_kmh, step, t), p.physical?.top_speed_kmh),
      }
    : null;
  return {
    t, now, all, movement, loading: timeline === undefined,
    total: {
      visible_s: p.visible_seconds, distance_m: p.physical?.distance_m, sprints: p.physical?.sprints,
      top_speed_kmh: p.physical?.top_speed_kmh,
    },
  };
}

const cell = (label, now, total) =>
  `<div class="run-cell"><b>${now}</b><small>${total == null ? '' : 'of ' + total}</small><span>${esc(label)}</span></div>`;

export function runningHTML(run) {
  const { now, all, movement: mv, total } = run;
  const n0 = (v) => number(v);
  const rate = (a, b) => (b > 0 ? number((100 * a) / b) + '%' : '—');
  const mins = (s) => (s == null ? '—' : number(s / 60, 1));
  const km = (v) => (v == null ? '—' : number(v / 1000, 2));
  const cells = [
    cell('on screen (min)', mins(mv?.visible_s), mins(total.visible_s)),
    cell('distance (km)', km(mv?.distance_m), km(total.distance_m)),
    cell('peak speed (km/h)', mv?.top_speed_kmh == null ? '—' : number(mv.top_speed_kmh, 1), total.top_speed_kmh == null ? null : number(total.top_speed_kmh, 1)),
    cell('sprints', mv ? n0(mv.sprints) : '—', n0(total.sprints)),
    cell('passes', n0(now.passes), n0(all.passes)),
    cell('pass accuracy', rate(now.completed, now.rulePasses), rate(all.completed, all.rulePasses)),
    cell('carries', n0(now.carries), n0(all.carries)),
    cell('shots', n0(now.shots), n0(all.shots)),
    cell('tackles', number(now.tackles, 1), number(all.tackles, 1)),
    cell('interceptions', n0(now.interceptions), n0(all.interceptions)),
  ];
  return `<div class="run-head"><strong>Up to ${esc(clockText(run.t))}</strong><small>${run.loading ? 'loading movement…' : 'grows through the match · “of” = whole match'}</small></div><div class="run-grid">${cells.join('')}</div>`;
}
const clockText = (s) => {
  const t = Math.max(0, Math.floor(s || 0));
  return String(Math.floor(t / 60)).padStart(2, '0') + ':' + String(t % 60).padStart(2, '0');
};

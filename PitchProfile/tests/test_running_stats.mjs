// Standalone: node PitchProfile/tests/test_running_stats.mjs
// The Studio's running figures: possession up to the playhead, a player's event counts and movement up to the playhead,
// and the live team panel. At the end of a match every one of them must equal the whole-match figure.
import assert from 'node:assert/strict';
import { possessionTimeline, possessionAt, statistics } from '../static/studio-views.js';
import { countEvents, playerRunning, runningHTML } from '../static/studio-playerstats.js';

const near = (a, b) => assert.ok(Math.abs(a - b) < 1e-9, `${a} is not ${b}`);

// --- possession: spells as [start, end, team]
const tl = possessionTimeline([[0, 2, 'A'], [3, 5, 'B'], [6, 7, 'A']]);
assert.deepEqual(possessionAt(tl, -1), [0, 0]);
assert.deepEqual(possessionAt(tl, 1), [1, 0]);          // inside the first spell: counts up to now
assert.deepEqual(possessionAt(tl, 2.5), [2, 0]);        // between spells: nothing new
assert.deepEqual(possessionAt(tl, 4), [2, 1]);
assert.deepEqual(possessionAt(tl, 5.5), [2, 2]);
assert.deepEqual(possessionAt(tl, 6.5), [2.5, 2]);
assert.deepEqual(possessionAt(tl, 1000), [3, 2]);       // the last moment is the whole-match total
assert.deepEqual(possessionAt(possessionTimeline([]), 10), [0, 0]);

// --- a player's events
const events = [
  { time_s: 1, type: 'pass', identity: 'A-9', team: 'A', model: 'rules', outcome: 'complete' },
  { time_s: 2, type: 'pass', identity: 'A-9', team: 'A', model: 'rules', outcome: 'incomplete' },
  { time_s: 3, type: 'pass', identity: 'A-9', team: 'A', model: 'video', score: 0.9 },           // seen by the video only: counts, not in accuracy
  { time_s: 4, type: 'pass', identity: 'B-4', team: 'B', model: 'rules', outcome: 'complete' },
  { time_s: 5, type: 'tackle', identity: 'A-9', team: 'A', model: 'video', score: 0.3 },
  { time_s: 6, type: 'tackle', identity: 'A-9', team: 'A', model: 'rules' },
  { time_s: 7, type: 'carry', identity: 'A-9', team: 'A', model: 'rules' },
  { time_s: 8, type: 'shot', identity: 'A-9', team: 'A', model: 'video' },
  { time_s: 9, type: 'interception', identity: 'A-9', team: 'A', model: 'rules' },
];
let c = countEvents(events, 'A-9', 2.5, true);
assert.deepEqual([c.passes, c.rulePasses, c.completed], [2, 2, 1]);
c = countEvents(events, 'A-9', 100, true);
assert.deepEqual([c.passes, c.rulePasses, c.completed, c.carries, c.shots, c.interceptions], [3, 2, 1, 1, 1, 1]);
near(c.tackles, 0.3);                                   // the video model ran: tackles are the sum of its scores
c = countEvents(events, 'A-9', 100, false);
near(c.tackles, 1);                                     // no video model: the rules' count

// --- a player's running figures
const match = {
  id: 'm', duration_seconds: 100, events,
  players: { 'A-9': { name: 'Nine', team_key: 'A', visible_seconds: 80, physical: { distance_m: 1000, sprints: 4, top_speed_kmh: 25 } } },
};
const timeline = { step_s: 10, players: { 'A-9': {
  visible_s: [0, 10, 20, 30, 40, 50, 60, 70, 80, 80, 80],
  distance_m: [0, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000],
  sprints: [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4],
  top_speed_kmh: [null, null, 20, 24, 28, 28, 27, 26, 25, 25, 25],      // a running percentile that overshoots the final one
} } };
let run = playerRunning(match, 'A-9', 25, timeline);
near(run.movement.distance_m, 250);                      // interpolated between 200 and 300
assert.equal(run.movement.sprints, 1);                   // read from the nearest point (30 s: 1)
assert.equal(run.movement.top_speed_kmh, 24);
run = playerRunning(match, 'A-9', 40, timeline);
assert.equal(run.movement.top_speed_kmh, 25, 'the running peak never reads above the whole-match peak (28 would be capped to 25)');
run = playerRunning(match, 'A-9', 99.5, timeline);       // the last second shows the exact whole-match figures
assert.deepEqual([run.movement.visible_s, run.movement.distance_m, run.movement.sprints, run.movement.top_speed_kmh], [80, 1000, 4, 25]);
assert.equal(playerRunning(match, 'A-9', 10, undefined).loading, true);
assert.equal(playerRunning(match, 'A-9', 10, null).loading, false);
assert.equal(playerRunning(match, 'A-9', 10, null).movement, null);
const html = runningHTML(playerRunning(match, 'A-9', 99.5, timeline));
assert.ok(html.includes('Up to 01:39') && html.includes('of 3') && html.includes('passes'));

// --- the live team panel counts what has happened by the playhead, the same four rows as the whole-match panel
const teamMatch = {
  team_stats: [{ team: 'A', on_ball: { passes: 2, shots: 1, carries: 1 }, possession_share: 0.6 }, { team: 'B', on_ball: { passes: 1, shots: 0, carries: 0 }, possession_share: 0.4 }],
  events,
};
const rowsOf = (html) => [...html.matchAll(/<div class="stat-values"><b>([^<]*)<\/b><span>([^<]*)<\/span><b>([^<]*)<\/b>/g)].map((m) => [m[2], m[1], m[3]]);
const at = (t, end, possession) => Object.fromEntries(rowsOf(statistics(teamMatch, { end, t, possession })).map(([k, a, b]) => [k, [a, b]]));
const mid = at(3.5, 3, [2, 1]);                           // three events have happened by 3.5 s
assert.deepEqual(mid['Passes'], ['3', '0']);              // A's three passes; B's one is at 4 s, not yet
assert.deepEqual(mid['Observed possession'], ['66.7%', '33.3%']);
const last = at(100, events.length, [3, 2]);
assert.deepEqual(last['Passes'], ['3', '1']);
assert.deepEqual(last['Shot attempts'], ['1', '0']);
assert.deepEqual(last['Observed possession'], ['60%', '40%']);
assert.ok(statistics(teamMatch, { end: 0, t: 0, possession: null }).includes('Possession is not available'));
console.log('running stats: ok');

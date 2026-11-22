import { esc, number } from './studio-views.js';

/* Chart primitives for the performance pages. Each returns an HTML or SVG string, scales with its
   container, shows its values in native tooltips and keeps text real (never drawn into pixels). */

export const C = {
  lime: '#c2f36b',
  blue: '#65b5ff',
  coral: '#ff977c',
  amber: '#f2b134',
  violet: '#b69cff',
  teal: '#5fd6c4',
  grey: '#7d8a93',
  a: '#ff9a7e',
  b: '#72baff',
};
export const cycle = [C.lime, C.blue, C.coral, C.amber, C.violet, C.teal, C.grey];

const finite = (v) => typeof v === 'number' && Number.isFinite(v);
const plain = (v) => number(v, Math.abs(v) >= 100 ? 0 : Math.abs(v) >= 10 ? 1 : 2);

export function niceMax(value) {
  if (!finite(value) || value <= 0) return 1;
  const power = 10 ** Math.floor(Math.log10(value));
  const unit = value / power;
  return (unit <= 1 ? 1 : unit <= 2 ? 2 : unit <= 2.5 ? 2.5 : unit <= 5 ? 5 : 10) * power;
}
function ticks(max, count = 4) {
  return Array.from({ length: count + 1 }, (_, i) => (max * i) / count);
}
export function legend(items) {
  return `<div class="ch-legend">${items
    .map(([name, colour]) => `<span><i style="background:${colour}"></i>${esc(name)}</span>`)
    .join('')}</div>`;
}
export function empty(message = 'No measurements saved for this recording.') {
  return `<p class="ch-empty">${esc(message)}</p>`;
}

/* Vertical columns, grouped or stacked. series: [{name, values, colour}] */
export function columns({
  labels,
  series,
  stacked = false,
  height = 210,
  format = plain,
  yMax,
  labelEvery,
  title,
}) {
  const n = labels.length;
  if (!n || !series.some((s) => s.values.some(finite))) return empty();
  const W = 600,
    pad = { l: 44, r: 8, t: 10, b: 30 },
    H = height;
  const totals = labels.map((_, i) =>
    stacked
      ? series.reduce((sum, s) => sum + (finite(s.values[i]) ? s.values[i] : 0), 0)
      : Math.max(...series.map((s) => (finite(s.values[i]) ? s.values[i] : 0))),
  );
  const max = yMax || niceMax(Math.max(...totals));
  const y = (v) => H - pad.b - ((H - pad.t - pad.b) * v) / max;
  const slot = (W - pad.l - pad.r) / n;
  const inner = Math.min(slot * 0.78, 44);
  const bar = stacked ? inner : inner / series.length;
  const grid = ticks(max)
    .map(
      (t) =>
        `<path d="M${pad.l} ${y(t)}H${W - pad.r}"/><text x="${pad.l - 6}" y="${y(t) + 3.5}" text-anchor="end">${esc(format(t))}</text>`,
    )
    .join('');
  const every = labelEvery || Math.max(1, Math.ceil(n / 12));
  let marks = '';
  labels.forEach((label, i) => {
    const x0 = pad.l + slot * i + (slot - inner) / 2;
    let base = 0;
    series.forEach((s, k) => {
      const v = s.values[i];
      if (!finite(v)) return;
      const bx = stacked ? x0 : x0 + bar * k;
      const top = stacked ? base + v : v;
      const h = Math.max(0, y(stacked ? base : 0) - y(top));
      marks += `<rect x="${bx.toFixed(1)}" y="${y(top).toFixed(1)}" width="${Math.max(1, bar - 1).toFixed(1)}" height="${h.toFixed(1)}" rx="1.5" fill="${s.colour || cycle[k % cycle.length]}"><title>${esc(label)} · ${esc(s.name)}: ${esc(format(v))}</title></rect>`;
      if (stacked) base += v;
    });
  });
  const xl = labels
    .map((label, i) =>
      i % every === 0
        ? `<text x="${(pad.l + slot * i + slot / 2).toFixed(1)}" y="${H - 10}" text-anchor="middle">${esc(label)}</text>`
        : '',
    )
    .join('');
  return `<svg class="ch" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(title || 'Column chart')}"><g class="ch-grid">${grid}${xl}</g>${marks}</svg>`;
}

/* Lines or areas over a shared axis. x: numbers or labels; null values leave a gap. */
export function lines({
  x,
  series,
  height = 210,
  format = plain,
  yMax,
  yMin = 0,
  area = false,
  marks = [],
  xFormat = (v) => v,
  title,
}) {
  if (!x.length || !series.some((s) => s.values.some(finite))) return empty();
  const W = 600,
    pad = { l: 44, r: 10, t: 12, b: 30 },
    H = height;
  const all = series.flatMap((s) => s.values.filter(finite));
  const max = yMax || niceMax(Math.max(...all));
  const lo = yMin;
  const x0 = finite(x[0]) ? x[0] : 0,
    x1 = finite(x[x.length - 1]) ? x[x.length - 1] : x.length - 1;
  const px = (v, i) => pad.l + ((W - pad.l - pad.r) * ((finite(v) ? v : i) - x0)) / Math.max(1e-9, x1 - x0);
  const py = (v) => H - pad.b - ((H - pad.t - pad.b) * (v - lo)) / Math.max(1e-9, max - lo);
  const grid = ticks(max - lo)
    .map((t) => {
      const v = lo + t;
      return `<path d="M${pad.l} ${py(v)}H${W - pad.r}"/><text x="${pad.l - 6}" y="${py(v) + 3.5}" text-anchor="end">${esc(format(v))}</text>`;
    })
    .join('');
  const labelled = Array.from({ length: 6 }, (_, i) => Math.round(((x.length - 1) * i) / 5));
  const xl = [...new Set(labelled)]
    .map(
      (i) =>
        `<text x="${px(x[i], i).toFixed(1)}" y="${H - 10}" text-anchor="middle">${esc(xFormat(x[i]))}</text>`,
    )
    .join('');
  const drawn = series
    .map((s, k) => {
      const colour = s.colour || cycle[k % cycle.length];
      const runs = [];
      let run = [];
      s.values.forEach((v, i) => {
        if (finite(v)) run.push([px(x[i], i), py(Math.max(lo, Math.min(max, v)))]);
        else if (run.length) (runs.push(run), (run = []));
      });
      if (run.length) runs.push(run);
      return runs
        .map((r) => {
          const pts = r.map(([a, b]) => a.toFixed(1) + ',' + b.toFixed(1)).join(' ');
          const fill = area
            ? `<polygon points="${pts} ${r[r.length - 1][0].toFixed(1)},${py(lo)} ${r[0][0].toFixed(1)},${py(lo)}" fill="${colour}" opacity=".16"/>`
            : '';
          const dots =
            r.length === 1 ? `<circle cx="${r[0][0]}" cy="${r[0][1]}" r="2.5" fill="${colour}"/>` : '';
          return `${fill}<polyline points="${pts}" fill="none" stroke="${colour}" stroke-width="2" stroke-linejoin="round" ${s.dashed ? 'stroke-dasharray="5 4"' : ''}><title>${esc(s.name)}</title></polyline>${dots}`;
        })
        .join('');
    })
    .join('');
  const guides = marks
    .map(
      (m) =>
        `<path class="ch-mark" d="M${px(m.x, 0).toFixed(1)} ${pad.t}V${H - pad.b}"/><text class="ch-mark-label" x="${(px(m.x, 0) + 4).toFixed(1)}" y="${pad.t + 8}">${esc(m.label)}</text>`,
    )
    .join('');
  return `<svg class="ch" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(title || 'Line chart')}"><g class="ch-grid">${grid}${xl}</g>${guides}${drawn}</svg>`;
}

/* Ranked horizontal bars as HTML. rows: [{label, value, note, colour, href, badge}] */
export function hbars({ rows, max, format = plain, empty: none }) {
  if (!rows.length) return empty(none);
  const top = max || Math.max(...rows.map((r) => (finite(r.value) ? r.value : 0)), 1e-9);
  return `<div class="ch-bars">${rows
    .map((r) => {
      const width = finite(r.value) ? Math.max(0, Math.min(100, (100 * r.value) / top)) : 0;
      const inner = `<span class="ch-bar-label">${r.badge ? `<b>${esc(r.badge)}</b>` : ''}<span>${esc(r.label)}</span>${r.note ? `<small>${esc(r.note)}</small>` : ''}</span><i><em style="width:${width.toFixed(1)}%;background:${r.colour || C.lime}"></em></i><strong>${finite(r.value) ? esc(format(r.value)) : '—'}</strong>`;
      return r.href
        ? `<a class="ch-bar" href="${esc(r.href)}">${inner}</a>`
        : `<div class="ch-bar">${inner}</div>`;
    })
    .join('')}</div>`;
}

/* Share of one whole as a ring. */
export function ring({ value, label, colour = C.lime, size = 92, sub }) {
  const r = 38,
    c = 2 * Math.PI * r,
    v = finite(value) ? Math.max(0, Math.min(1, value)) : 0;
  return `<div class="ch-ring" style="width:${size}px"><svg viewBox="0 0 100 100" role="img" aria-label="${esc(label)} ${finite(value) ? Math.round(v * 100) + '%' : 'not measured'}"><circle cx="50" cy="50" r="${r}" fill="none" stroke="#2b3238" stroke-width="10"/><circle cx="50" cy="50" r="${r}" fill="none" stroke="${colour}" stroke-width="10" stroke-linecap="round" stroke-dasharray="${(c * v).toFixed(1)} ${c.toFixed(1)}" transform="rotate(-90 50 50)"/><text x="50" y="56" text-anchor="middle">${finite(value) ? Math.round(v * 100) + '%' : '—'}</text></svg><span>${esc(label)}</span>${sub ? `<small>${esc(sub)}</small>` : ''}</div>`;
}

/* Two or more teams sharing one whole, as a single stacked bar. parts: [{name, value, colour}] */
export function split({ parts, format = (v) => number(v * 100, 0) + '%' }) {
  const total = parts.reduce((s, p) => s + (finite(p.value) ? p.value : 0), 0);
  if (!total) return empty();
  return `<div class="ch-split">${parts
    .map(
      (p) =>
        `<i style="flex:${(p.value / total).toFixed(4)};background:${p.colour}"><b>${esc(p.name)}</b><span>${esc(format(p.value / total))}</span></i>`,
    )
    .join('')}</div>`;
}

/* Before and after for many items on one axis. rows: [{label, before, after, href, note}] */
export function dumbbell({ rows, domain, format = plain, names = ['Before', 'After'], better = 'high' }) {
  const rowsOk = rows.filter((r) => finite(r.before) && finite(r.after));
  if (!rowsOk.length) return empty();
  const values = rowsOk.flatMap((r) => [r.before, r.after]);
  const lo = domain ? domain[0] : 0,
    hi = domain ? domain[1] : niceMax(Math.max(...values));
  const W = 600,
    left = 170,
    right = 56,
    rowH = 25,
    H = 26 + rowsOk.length * rowH;
  const px = (v) => left + ((W - left - right) * (v - lo)) / Math.max(1e-9, hi - lo);
  const grid = ticks(hi - lo)
    .map(
      (t) =>
        `<path d="M${px(lo + t)} 14V${H - 8}"/><text x="${px(lo + t)}" y="9" text-anchor="middle">${esc(format(lo + t))}</text>`,
    )
    .join('');
  const body = rowsOk
    .map((r, i) => {
      const y = 28 + i * rowH,
        up = better === 'high' ? r.after >= r.before : r.after <= r.before;
      const colour = up ? C.lime : C.coral;
      const row = `<text class="ch-row-label" x="${left - 10}" y="${y + 4}" text-anchor="end">${esc(r.label)}</text><path d="M${px(r.before)} ${y}H${px(r.after)}" stroke="${colour}" stroke-width="3" stroke-linecap="round" opacity=".7"/><circle cx="${px(r.before)}" cy="${y}" r="4.5" fill="#8f9aa2"><title>${esc(r.label)} · ${esc(names[0])}: ${esc(format(r.before))}</title></circle><circle cx="${px(r.after)}" cy="${y}" r="5.5" fill="${colour}"><title>${esc(r.label)} · ${esc(names[1])}: ${esc(format(r.after))}${r.note ? ' · ' + esc(r.note) : ''}</title></circle><text class="ch-delta" x="${W - right + 8}" y="${y + 4}" fill="${colour}">${r.after >= r.before ? '+' : '−'}${esc(format(Math.abs(r.after - r.before)))}</text>`;
      return r.href ? `<a href="${esc(r.href)}">${row}</a>` : row;
    })
    .join('');
  return `<svg class="ch ch-dumbbell" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(names[0])} and ${esc(names[1])} for each item"><g class="ch-grid">${grid}</g>${body}</svg>${legend([[names[0], '#8f9aa2'], [names[1] + ' (better)', C.lime], [names[1] + ' (worse)', C.coral]])}`;
}

/* A table whose cells are shaded by how good each value is within its column. */
export function heat({ rows, cols, sort, descending = true }) {
  if (!rows.length) return empty();
  const range = cols.map((col) => {
    const v = rows.map((r) => col.get(r)).filter(finite);
    return [Math.min(...v), Math.max(...v)];
  });
  const key = sort ?? cols[0].key;
  const column = cols.find((c) => c.key === key) || cols[0];
  const ordered = [...rows].sort((a, b) => {
    const x = column.get(a),
      y = column.get(b);
    return (finite(y) ? y : -Infinity) - (finite(x) ? x : -Infinity) || 0;
  });
  if (!descending) ordered.reverse();
  return `<div class="ch-heat-wrap"><table class="ch-heat"><thead><tr><th>Recording</th>${cols
    .map(
      (c) =>
        `<th><button data-heat-sort="${esc(c.key)}" aria-pressed="${c.key === key}" title="${esc(c.hint || c.label)}">${esc(c.label)}${c.key === key ? (descending ? ' ↓' : ' ↑') : ''}</button></th>`,
    )
    .join('')}</tr></thead><tbody>${ordered
    .map(
      (r) =>
        `<tr><th scope="row"><a href="${esc(r.href)}">${esc(r.label)}</a></th>${cols
          .map((c, i) => {
            const v = c.get(r),
              [a, b] = range[i];
            let t = finite(v) && b > a ? (v - a) / (b - a) : finite(v) ? 0.5 : null;
            if (t != null && c.better === 'low') t = 1 - t;
            return `<td style="${t == null ? '' : `background:rgba(194,243,107,${(0.06 + 0.5 * t).toFixed(3)})`}"><span>${finite(v) ? esc(c.format(v)) : '—'}</span></td>`;
          })
          .join('')}</tr>`,
    )
    .join('')}</tbody></table></div><p class="ch-note">Brighter cells are better within each column. Select a column title to sort; select a recording to open it.</p>`;
}

/* Points on two measures, optionally with the straight-line fit. points: [{x, y, label, href, colour}] */
export function scatter({
  points,
  xLabel,
  yLabel,
  xFormat = plain,
  yFormat = plain,
  xDomain,
  yDomain,
  fit = true,
  height = 260,
  unit = 'recordings',
}) {
  const pts = points.filter((p) => finite(p.x) && finite(p.y));
  if (pts.length < 2) return empty();
  const W = 600,
    pad = { l: 50, r: 14, t: 26, b: 40 },
    H = height;
  const xs = pts.map((p) => p.x),
    ys = pts.map((p) => p.y);
  const pad10 = (lo, hi) => [lo - (hi - lo) * 0.08, hi + (hi - lo) * 0.08];
  const [x0, x1] = xDomain || pad10(Math.min(...xs), Math.max(...xs));
  const [y0, y1] = yDomain || pad10(Math.min(...ys), Math.max(...ys));
  const px = (v) => pad.l + ((W - pad.l - pad.r) * (v - x0)) / Math.max(1e-9, x1 - x0);
  const py = (v) => H - pad.b - ((H - pad.t - pad.b) * (v - y0)) / Math.max(1e-9, y1 - y0);
  const grid =
    ticks(1, 4)
      .map((t) => {
        const xv = x0 + (x1 - x0) * t,
          yv = y0 + (y1 - y0) * t;
        return `<path d="M${px(xv)} ${pad.t}V${H - pad.b} M${pad.l} ${py(yv)}H${W - pad.r}"/><text x="${px(xv)}" y="${H - pad.b + 14}" text-anchor="middle">${esc(xFormat(xv))}</text><text x="${pad.l - 6}" y="${py(yv) + 3.5}" text-anchor="end">${esc(yFormat(yv))}</text>`;
      })
      .join('') +
    `<text x="${(pad.l + W - pad.r) / 2}" y="${H - 4}" text-anchor="middle" class="ch-axis-name">${esc(xLabel)}</text><text x="${pad.l - 40}" y="11" class="ch-axis-name">${esc(yLabel)}</text>`;
  const n = pts.length,
    mx = xs.reduce((a, b) => a + b, 0) / n,
    my = ys.reduce((a, b) => a + b, 0) / n;
  const sxx = xs.reduce((s, v) => s + (v - mx) ** 2, 0),
    syy = ys.reduce((s, v) => s + (v - my) ** 2, 0),
    sxy = pts.reduce((s, p) => s + (p.x - mx) * (p.y - my), 0);
  const slope = sxx ? sxy / sxx : 0,
    r = sxx && syy ? sxy / Math.sqrt(sxx * syy) : 0;
  const line =
    fit && sxx
      ? `<path d="M${px(x0)} ${py(my + slope * (x0 - mx))}L${px(x1)} ${py(my + slope * (x1 - mx))}" stroke="${C.amber}" stroke-width="1.6" stroke-dasharray="5 4" opacity=".85"/>`
      : '';
  const dots = pts
    .map((p) => {
      const dot = `<circle cx="${px(p.x).toFixed(1)}" cy="${py(p.y).toFixed(1)}" r="${p.r || 5.5}" fill="${p.colour || C.lime}" fill-opacity=".85" stroke="#101216" stroke-width="1"><title>${esc(p.label)} · ${esc(xLabel)}: ${esc(xFormat(p.x))} · ${esc(yLabel)}: ${esc(yFormat(p.y))}</title></circle>`;
      return p.href ? `<a href="${esc(p.href)}">${dot}</a>` : dot;
    })
    .join('');
  return `<svg class="ch ch-scatter" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(yLabel)} against ${esc(xLabel)}"><g class="ch-grid">${grid}</g>${line}${dots}</svg><p class="ch-note">${n} ${esc(unit)}${fit ? ` · correlation r = ${number(r, 2)} (dashed line is the straight-line fit)` : ''}</p>`;
}

/* A football pitch with either a grid of intensities or nothing but the markings. */
export function pitch({ grid, vmax, title = 'Pitch', mark = [] }) {
  const lines =
    'M0 0h105v68H0z M52.5 0v68 M0 13.84h16.5v40.32H0 M105 13.84H88.5v40.32H105 M0 24.84h5.5v18.32H0 M105 24.84h-5.5v18.32h5.5';
  let cells = '';
  if (grid?.length) {
    const rows = grid.length,
      cols = grid[0].length;
    const top = vmax || Math.max(...grid.flat(), 1e-9);
    grid.forEach((row, i) =>
      row.forEach((v, j) => {
        if (!(v > 0)) return;
        const t = Math.min(1, v / top);
        cells += `<rect x="${((105 * j) / cols).toFixed(2)}" y="${((68 * i) / rows).toFixed(2)}" width="${(105 / cols + 0.05).toFixed(2)}" height="${(68 / rows + 0.05).toFixed(2)}" fill="${t > 0.66 ? C.amber : t > 0.33 ? C.lime : C.teal}" opacity="${(0.12 + 0.78 * Math.sqrt(t)).toFixed(2)}"/>`;
      }),
    );
  }
  const dots = mark
    .map(
      (m) =>
        `<circle cx="${m.x}" cy="${m.y}" r="1.1" fill="${m.colour}"><title>${esc(m.label || '')}</title></circle>`,
    )
    .join('');
  return `<svg class="ch ch-pitch" viewBox="-2 -2 109 72" role="img" aria-label="${esc(title)}"><rect x="-2" y="-2" width="109" height="72" fill="#14302b"/>${cells}${dots}<path d="${lines}" fill="none" stroke="#8bb4a1" stroke-width=".35"/><circle cx="52.5" cy="34" r="9.15" fill="none" stroke="#8bb4a1" stroke-width=".35"/></svg>`;
}

export const card = (title, subtitle, body, extra = '') =>
  `<section class="ch-card ${extra}"><h3>${esc(title)}</h3>${subtitle ? `<p>${esc(subtitle)}</p>` : ''}<div class="ch-body">${body}</div></section>`;

export const stat = (name, value, note = '', tone = '') =>
  `<div class="ch-stat ${tone}"><span>${esc(name)}</span><strong>${esc(value)}</strong>${note ? `<small>${esc(note)}</small>` : ''}</div>`;

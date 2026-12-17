/**
 * @fileoverview Drop-in symmetric logarithmic (symlog) axis wrapper for Plotly.js.
 *
 * Maps raw data into a transformed linear space matching Matplotlib's `symlog`
 * scale, converts error bars to asymmetric display deltas, preserves true values
 * in hover tooltips, and dynamically recalculates axis ticks on zoom/pan.
 */

import * as Plotly from "plotly.js/lib/core";

/**
 * @typedef {Object} SymlogOptions
 * @property {number} [linthresh=1] - Absolute value below which the scale is linear. Must be > 0.
 * @property {number} [linscale=1] - Relative size of the linear region compared to one decade.
 * @property {number} [base=10] - Logarithmic base for the log regions.
 * @property {'x'|'y'} [axis='y'] - Which axis to transform ('x' or 'y').
 * @property {string} [axisKey='yaxis'] - Plotly layout key (e.g., 'yaxis', 'yaxis2', 'xaxis').
 * @property {number} [maxLogTicks=8] - Approximate maximum number of decade ticks per side before thinning.
 */

/**
 * @typedef {Object} SymlogTransform
 * @property {function(number): number} forward - Maps raw data value -> transformed display value.
 * @property {function(number): number} inverse - Maps transformed display value -> raw data value.
 * @property {number} linthresh
 * @property {number} linscale
 * @property {number} base
 */

/**
 * Creates forward and inverse symlog transform functions matching Matplotlib's formula.
 *
 * @param {SymlogOptions} [options]
 * @returns {SymlogTransform}
 */
/**
 * Snaps a threshold value to one significant figure (e.g. 5.8e-5 -> 6e-5).
 *
 * @param {number} value
 * @returns {number}
 */
export function snapSymlogThreshold(value) {
  if (!Number.isFinite(value) || value === 0) return value;
  const e = Math.floor(Math.log10(Math.abs(value)));
  let m = Math.round(value / Math.pow(10, e));
  if (m === 10) {
    m = 1;
    return m * Math.pow(10, e + 1);
  }
  if (m === -10) {
    m = -1;
    return m * Math.pow(10, e + 1);
  }
  return m * Math.pow(10, e);
}
export function createSymlogTransform({
  linthresh = 1,
  linscale = 1,
  base = 10,
} = {}) {
  linthresh = snapSymlogThreshold(linthresh);
  if (linthresh <= 0) {
    throw new RangeError('symlog linthresh must be strictly positive.');
  }

  const lnBase = Math.log(base);
  const linscaleAdj = linscale / (1 - 1 / base);

  /**
   * @param {number|null|undefined} v
   * @returns {number|null}
   */
  const forward = (v) => {
    if (v === null || v === undefined || Number.isNaN(v)) return null;
    const abs = Math.abs(v);
    if (abs <= linthresh) {
      return (v / linthresh) * linscaleAdj;
    }
    return Math.sign(v) * (linscaleAdj + Math.log(abs / linthresh) / lnBase);
  };

  /**
   * @param {number|null|undefined} t
   * @returns {number|null}
   */
  const inverse = (t) => {
    if (t === null || t === undefined || Number.isNaN(t)) return null;
    const abs = Math.abs(t);
    if (abs <= linscaleAdj) {
      return (t / linscaleAdj) * linthresh;
    }
    return Math.sign(t) * linthresh * Math.pow(base, abs - linscaleAdj);
  };

  return { forward, inverse, linthresh, linscale, base, linscaleAdj };
}

/**
 * Formats a raw tick value into a clean label (using Unicode superscripts for base-10 powers).
 *
 * @param {number} val - Raw data value.
 * @param {number} base - Log base.
 * @returns {string}
 */
function formatTickLabel(val, base = 10) {
  if (val === 0) return '0';
  const abs = Math.abs(val);
  const sign = val < 0 ? '−' : '';

  const supMap = {
    '-': '⁻', '0': '⁰', '1': '¹', '2': '²', '3': '³',
    '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹',
  };
  const toSup = (n) => String(n).split('').map((ch) => supMap[ch] || ch).join('');

  if (base === 10) {
    const exp = Math.floor(Math.log10(abs));
    const coeff = abs / Math.pow(10, exp);

    if (exp === 0) {
      return `${sign}${Number(abs.toPrecision(3))}`;
    }

    if (Math.abs(coeff - 1) < 1e-9) {
      return `${sign}10${toSup(exp)}`;
    }

    const coeffStr = Number(coeff.toPrecision(3));
    return `${sign}${coeffStr}×10${toSup(exp)}`;
  }

  return `${sign}${Number(abs.toPrecision(3))}`;
}

/**
 * Computes `tickvals` (in transformed space) and `ticktext` (in raw space)
 * for a given visible transformed range `[tMin, tMax]`.
 *
 * @param {number} tMin - Lower bound in transformed space.
 * @param {number} tMax - Upper bound in transformed space.
 * @param {SymlogTransform} transform
 * @param {{ maxLogTicks?: number }} [options]
 * @returns {{ tickvals: number[], ticktext: string[] }}
 */
export function computeSymlogTicks(tMin, tMax, transform, { maxLogTicks = 8 } = {}) {
  const { forward, inverse, linthresh, base } = transform;
  let dMin = inverse(tMin);
  let dMax = inverse(tMax);
  if (dMin > dMax) [dMin, dMax] = [dMax, dMin];

  const rawTicks = new Set();
  const lnBase = Math.log(base);

  // 1. Linear region ticks [-linthresh, linthresh]
  const zoomedInsideLinear = dMin >= -linthresh && dMax <= linthresh;
  if (zoomedInsideLinear) {
    const span = dMax - dMin;
    if (span > 0) {
      const step = Math.pow(10, Math.floor(Math.log10(span / 5)));
      const start = Math.ceil(dMin / step) * step;
      for (let v = start; v <= dMax + step * 1e-9; v += step) {
        rawTicks.add(Math.abs(v) < step * 1e-9 ? 0 : v);
      }
    }
  } else {
    rawTicks.add(0);
    rawTicks.add(-linthresh);
    rawTicks.add(linthresh);
    // Intermediate linear ticks inside the linear region, at the lowest order
    // of magnitude, only if the linear region is large enough to be legible.
    const visibleSpan = dMax - dMin;
    const linearSpan = 2 * linthresh;
    if (visibleSpan > 0 && linearSpan / visibleSpan >= 0.05) {
      const step = Math.pow(10, Math.floor(Math.log10(linthresh)));
      const start = Math.ceil(-linthresh / step) * step;
      for (let v = start; v <= linthresh + step * 1e-9; v += step) {
        const vv = Math.abs(v) < step * 1e-9 ? 0 : v;
        if (vv >= dMin && vv <= dMax) rawTicks.add(vv);
      }
    }
  }

  // Helper to collect decade ticks for either the positive or negative log region
  const addLogSide = (sideMax, sign) => {
    if (sideMax <= linthresh) return;
    const minExp = Math.floor(Math.log(linthresh) / lnBase) + 1;
    const maxExp = Math.floor(Math.log(sideMax) / lnBase);
    const totalDecades = maxExp - minExp + 1;
    const stride = Math.max(1, Math.ceil(totalDecades / maxLogTicks));

    // Always include the lowest decade so a bottom tick is present.
    rawTicks.add(sign * Math.pow(base, minExp));

    for (let k = minExp; k <= maxExp; k += stride) {
      const val = sign * Math.pow(base, k);
      if (val >= dMin && val <= dMax) {
        rawTicks.add(val);
      }
    }
  };

  // 2. Positive & negative log regions
  if (dMax > linthresh) addLogSide(dMax, 1);
  // Always generate negative decades (even without data below -linthresh).
  addLogSide(Math.max(Math.abs(dMin), linthresh * 10), -1);

  const sortedRaw = Array.from(rawTicks).sort((a, b) => a - b);

  return {
    tickvals: sortedRaw.map(forward),
    ticktext: sortedRaw.map((v) => formatTickLabel(v, base)),
  };
}

/**
 * Non-destructively transforms a single Plotly trace for a symlog axis.
 * Converts symmetric/asymmetric error bars and preserves raw values in `customdata`.
 *
 * @param {Object} trace - Original Plotly trace object.
 * @param {SymlogTransform} transform
 * @param {'x'|'y'} [axis='y']
 * @returns {Object} Transformed copy of the trace.
 */
export function transformTraceForSymlog(trace, transform, axis = 'y') {
  const rawArr = trace[axis];
  if (!Array.isArray(rawArr)) return { ...trace };

  const { forward } = transform;
  const transformedArr = rawArr.map(forward);
  const errKey = `error_${axis}`;
  const out = {
    ...trace,
    [axis]: transformedArr,
    // Store raw values so hovertemplate can display untransformed numbers
    customdata: rawArr,
  };

  // Transform error bars (symmetric raw errors become asymmetric in symlog space)
  if (trace[errKey] && Array.isArray(trace[errKey].array)) {
    const err = trace[errKey];
    const upper = err.array;
    const lower = err.symmetric === false && Array.isArray(err.arrayminus)
      ? err.arrayminus
      : upper;

    out[errKey] = {
      ...err,
      type: 'data',
      symmetric: false,
      array: rawArr.map((v, i) => {
        if (v == null || upper[i] == null) return null;
        return forward(v + upper[i]) - transformedArr[i];
      }),
      arrayminus: rawArr.map((v, i) => {
        if (v == null || lower[i] == null) return null;
        return transformedArr[i] - forward(v - lower[i]);
      }),
    };
  }

  // Provide a sensible default hovertemplate if the trace doesn't already specify one
  if (!trace.hovertemplate) {
    const otherAxis = axis === 'y' ? 'x' : 'y';
    out.hovertemplate = `${otherAxis}: %{${otherAxis}:.4g}<br>${axis}: %{customdata:.4g}<extra>%{fullData.name}</extra>`;
  }

  return out;
}

/**
 * Prepares a full set of Plotly traces and layout for symlog rendering.
 *
 * @param {Object[]} traces - Array of raw Plotly trace objects.
 * @param {Object} layout - Original Plotly layout object.
 * @param {SymlogOptions} [options]
 * @returns {{ data: Object[], layout: Object, transform: SymlogTransform }}
 */
export function prepareSymlogPlot(traces, layout = {}, options = {}) {
  const { axis = 'y', axisKey = `${axis}axis`, maxLogTicks = 8 } = options;
  const transform = createSymlogTransform(options);

  // Transform traces bound to this axis
  const targetAxisRef = axisKey === `${axis}axis` ? axis : axisKey.replace('axis', '');
  const data = traces.map((trace) => {
    const traceAxisRef = trace[`${axis}axis`] || axis;
    return traceAxisRef === targetAxisRef
      ? transformTraceForSymlog(trace, transform, axis)
      : { ...trace };
  });

  // Determine initial data bounds in transformed space to seed initial ticks
  let tMin = Infinity;
  let tMax = -Infinity;
  for (const t of data) {
    const traceAxisRef = t[`${axis}axis`] || axis;
    if (traceAxisRef !== targetAxisRef) continue;
    const arr = t[axis];
    if (!Array.isArray(arr)) continue;
    const err = t[`error_${axis}`];
    const upper = err && Array.isArray(err.array) ? err.array : null;
    const lower = err && (err.symmetric === false && Array.isArray(err.arrayminus)) ? err.arrayminus : upper;
    for (let i = 0; i < arr.length; i++) {
      const v = arr[i];
      if (v === null || !Number.isFinite(v)) continue;
      let lo = v;
      let hi = v;
      if (upper && Number.isFinite(upper[i])) hi = v + upper[i];
      if (lower && Number.isFinite(lower[i])) lo = v - lower[i];
      if (lo < tMin) tMin = lo;
      if (hi > tMax) tMax = hi;
    }
  }
  if (!Number.isFinite(tMin) || !Number.isFinite(tMax)) {
    tMin = -1;
    tMax = 1;
  }

  const { tickvals, ticktext } = computeSymlogTicks(tMin, tMax, transform, { maxLogTicks });

  const linscaleAdj = transform.linscaleAdj;
  const refKey = axisKey.replace('axis', ''); // 'yaxis' -> 'y', 'xaxis2' -> 'x2'
  const paperKey = axis === 'y' ? 'x' : 'y';
  const dataKey = axis === 'y' ? 'y' : 'x';

  const bandShape = axis === 'y'
    ? {
        name: 'symlog-band',
        type: 'rect',
        xref: 'paper',
        yref: refKey,
        x0: 0,
        x1: 1,
        y0: -linscaleAdj,
        y1: linscaleAdj,
        fillcolor: 'rgba(128,128,128,0.08)',
        line: { width: 0 },
        layer: 'below',
      }
    : {
        name: 'symlog-band',
        type: 'rect',
        xref: refKey,
        yref: 'paper',
        x0: -linscaleAdj,
        x1: linscaleAdj,
        y0: 0,
        y1: 1,
        fillcolor: 'rgba(128,128,128,0.08)',
        line: { width: 0 },
        layer: 'below',
      };

  const existingShapes = Array.isArray(layout.shapes) ? layout.shapes : (layout.shapes ? [layout.shapes] : []);
  const filteredShapes = existingShapes.filter((s) => !(s && s.name === 'symlog-band'));
  const nextShapes = [...filteredShapes, bandShape];

  const existingAxisLayout = layout[axisKey] || {};
  const minExp = Math.floor(Math.log(transform.linthresh) / Math.log(transform.base)) + 1;
  const lowestDecade = Math.pow(transform.base, minExp);
  let nextRange = existingAxisLayout.range;
  if (Array.isArray(nextRange)) {
    nextRange = nextRange.map((v) => (typeof v === 'number' ? transform.forward(v) : v));
    // Ensure the lowest decades on both sides are visible.
    const low = transform.forward(-lowestDecade);
    const high = transform.forward(lowestDecade);
    if (typeof nextRange[0] === 'number') nextRange[0] = Math.min(nextRange[0], low);
    if (typeof nextRange[1] === 'number') nextRange[1] = Math.max(nextRange[1], high);
  }

  const nextLayout = {
    ...layout,
    [axisKey]: {
      ...existingAxisLayout,
      type: 'linear',
      tickmode: 'array',
      tickvals,
      ticktext,
      range: nextRange,
    },
    shapes: nextShapes,
  };

  return { data, layout: nextLayout, transform };
}

/**
 * Attaches a `plotly_relayout` listener to dynamically recompute symlog ticks
 * whenever the user zooms, pans, or resets the axis range.
 *
 * @param {HTMLElement} gd - The Plotly graph DOM element.
 * @param {SymlogTransform} transform
 * @param {SymlogOptions} [options]
 * @returns {function(): void} Cleanup function to remove the event listener.
 */
/**
 * Convenience wrapper: transforms traces/layout for symlog, renders with Plotly,
 * attaches the dynamic tick-recompute relayout listener, and returns a cleanup
 * function. Lets callers treat a symlog plot like a regular Plotly.react call.
 *
 * @param {HTMLElement} gd
 * @param {Object[]} traces
 * @param {Object} layout
 * @param {Object} [config]
 * @param {SymlogOptions & { axisKey?: string, maxLogTicks?: number }} [options]
 * @returns {Promise<function(): void>} Cleanup function for the relayout listener.
 */
export async function renderSymlogPlot(gd, traces, layout, config = {}, options = {}) {
  const prepared = prepareSymlogPlot(traces, layout, options);
  await Plotly.react(gd, prepared.data, prepared.layout, config);
  await Plotly.Plots.resize(gd);
  return attachSymlogRelayout(gd, prepared.transform, {
    axisKey: options.axisKey || `${options.axis || 'y'}axis`,
    maxLogTicks: options.maxLogTicks,
  });
}
export function attachSymlogRelayout(gd, transform, options = {}) {
  const { axisKey = 'yaxis', maxLogTicks = 8 } = options;
  let isUpdating = false;

  const handler = (eventData) => {
    if (isUpdating || !eventData) return;

    const isRangeChange =
      `${axisKey}.range[0]` in eventData ||
      `${axisKey}.range[1]` in eventData ||
      `${axisKey}.range` in eventData ||
      eventData[`${axisKey}.autorange`] === true;

    if (!isRangeChange) return;

    const fullAxis = gd._fullLayout?.[axisKey];
    if (!fullAxis?.range) return;

    const [tMin, tMax] = fullAxis.range;
    const { tickvals, ticktext } = computeSymlogTicks(tMin, tMax, transform, { maxLogTicks });

    isUpdating = true;
    Plotly.relayout(gd, {
      [`${axisKey}.tickvals`]: tickvals,
      [`${axisKey}.ticktext`]: ticktext,
    }).finally(() => {
      isUpdating = false;
    });
  };

  // Guard against duplicate listeners even if cleanup missed.
  if (typeof gd._symlogHandler === 'function' && gd._symlogHandler !== handler) {
    const prev = gd._symlogHandler;
    try { if (typeof Plotly.removeListener === 'function') Plotly.removeListener(gd, 'plotly_relayout', prev); } catch (e) {}
    try { if (typeof gd.off === 'function') gd.off('plotly_relayout', prev); else if (typeof gd.removeListener === 'function') gd.removeListener('plotly_relayout', prev); } catch (e) {}
  }
  gd._symlogHandler = handler;

  gd.on('plotly_relayout', handler);

  return () => {
    try {
      if (typeof Plotly.removeListener === 'function') Plotly.removeListener(gd, 'plotly_relayout', handler);
    } catch (e) {}
    try {
      if (typeof gd.off === 'function') gd.off('plotly_relayout', handler);
      else if (typeof gd.removeListener === 'function') gd.removeListener('plotly_relayout', handler);
    } catch (e) {}
    if (gd._symlogHandler === handler) gd._symlogHandler = null;
  };
}
// Charts for every Lab page, drawn with Chart.js 4 (/vendor/chart.umd.min.js, MIT licence beside it). Load it before
// this file. python bootstrap.py downloads it (pinned and hash-checked) into pacman_gym/web/vendor, which the Lab serves at
// /vendor/; it is not committed because it is over the repo's 200 KB file limit (tests/test_bundled_evaluation.py).
// Without it every chart says how to fix that, and the rest of the page works. Re-renders when its container resizes.
//   drawChart(container, {title, sub, help, series: [{name, color, points: [{x, y, label}]}], format, xFormat, min, max, xMax,
//                         height, small, legend, fill, headline, bands, refs})
//   fill: false turns off the gradient under the lines (on by default).
//   headline: {value, text}: a large number above the plot (the chart's message), with a line of text beside it.
//   bands: [{name, color, points: [{x, lo, hi}]}]: a shaded range (e.g. the typical spread of recent games).
//   refs: [{name, y, color}]: a dashed horizontal reference line across the chart, labelled at its right end.
// min/max/xMax are "at least" bounds: the axes still grow to fit the data. A point labelled "final" (the final model) is drawn
// as a hollow ring. Uses common.js (el, fmt).

const CHART_MISSING = "Charts need Chart.js: run python bootstrap.py (it downloads it), then reload this page.";
function chartsAvailable() { return typeof Chart !== "undefined"; }

// "#2f6fdf" (or "#26f") -> "rgba(47,111,223,a)"; other colour strings are returned as they are
function chartRgba(hex, a) {
    const m = /^#([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(String(hex).trim());
    if (!m) return hex;
    const h = m[1].length === 3 ? [...m[1]].map((c) => c + c).join("") : m[1];
    return `rgba(${parseInt(h.slice(0, 2), 16)},${parseInt(h.slice(2, 4), 16)},${parseInt(h.slice(4, 6), 16)},${a})`;
}

// a fill that fades from the line's colour at the top of the plot to transparent at the bottom
function chartGradient(color, alpha) {
    return (ctx) => {
        const { ctx: c, chartArea } = ctx.chart;
        if (!chartArea) return chartRgba(color, alpha / 2);
        const g = c.createLinearGradient(0, chartArea.top, 0, chartArea.bottom);
        g.addColorStop(0, chartRgba(color, alpha));
        g.addColorStop(1, chartRgba(color, 0));
        return g;
    };
}

// writes each reference line's name above its right end
const chartRefLabels = {
    id: "refLabels",
    afterDatasetsDraw(chart) {
        const { ctx, chartArea } = chart;
        chart.data.datasets.forEach((d, i) => {
            if (!d._ref || !chart.isDatasetVisible(i)) return;
            const y = chart.scales.y.getPixelForValue(d.data[0].y);
            ctx.save();
            ctx.font = `600 11px ${getComputedStyle(document.body).fontFamily}`;
            ctx.fillStyle = d.borderColor; ctx.textAlign = "right"; ctx.textBaseline = "bottom";
            ctx.fillText(d.label, chartArea.right - 2, y - 3);
            ctx.restore();
        });
    },
};

// the Lab's colours and font, read from style.css so the charts follow light and dark mode
function chartTheme(small) {
    const css = getComputedStyle(document.documentElement), color = (name) => css.getPropertyValue(name).trim();
    const font = { size: small ? 10 : 11, family: getComputedStyle(document.body).fontFamily };
    return {
        color, font,
        tooltip: {
            backgroundColor: color("--panel"), borderColor: color("--line-strong"), borderWidth: 1, padding: 8,
            titleColor: color("--ink"), bodyColor: color("--ink"), titleFont: { ...font, weight: "bold" }, bodyFont: font,
            boxWidth: 8, boxHeight: 8,
        },
    };
}

function drawChart(container, opts) {
    if (container._chart) { container._chart.destroy(); container._chart = null; }    // drawn again: free the old chart
    const { color, font, tooltip } = chartTheme(opts.small);
    const format = opts.format || ((v) => String(v));
    const xFormat = opts.xFormat || fmt.steps;
    const has = (p) => p.y !== null && p.y !== undefined;
    const series = opts.series.filter((se) => se.points.some(has));

    container.innerHTML = "";
    container.classList.add("chart");
    if (opts.small) container.classList.add("small");
    if (opts.title) container.append(el("h4", opts.help ? { title: opts.help } : {}, opts.title));   // help: hover text
    if (opts.sub) container.append(el("div", { class: "sub" }, opts.sub));
    if (opts.headline && opts.headline.value !== null && opts.headline.value !== undefined) {
        container.append(el("div", { class: "chart-headline" }, el("b", {}, opts.headline.value), opts.headline.text ? el("span", {}, opts.headline.text) : null));
    }
    const bands = (opts.bands || []).filter((b) => b.points.length), refs = (opts.refs || []).filter((r) => typeof r.y === "number");
    if (opts.legend !== false && opts.series.length + bands.length + refs.length > 1) {
        container.append(el("div", { class: "legend" },
            opts.series.map((se) => el("span", {}, el("i", { class: "swatch", style: `background:${se.color}` }), se.name)),
            bands.filter((b) => b.name).map((b) => el("span", {}, el("i", { class: "swatch", style: `background:${chartRgba(b.color, 0.3)}` }), b.name)),
            refs.map((r) => el("span", {}, el("i", { class: "swatch dashed", style: `border-color:${r.color || "var(--muted)"}` }), r.name))));
    }
    const height = opts.height || 240;
    if (!series.length || !chartsAvailable()) {
        container.append(el("div", { class: "plot empty-plot", style: `height:${height}px` }, series.length ? CHART_MISSING : "no evaluations yet"));
        return;
    }
    const plot = el("div", { class: "plot", style: `height:${height}px` });
    const canvas = document.createElement("canvas");
    plot.append(canvas);
    container.append(plot);

    const final = (p) => p.label === "final";
    const xEnd = Math.max(opts.xMax || 0, ...series.flatMap((se) => se.points.filter(has).map((p) => p.x)));
    const muted = color("--muted");
    const fill = opts.fill !== false && series.length === 1, alpha = 0.28;   // one line: gradient under it; several: lines only (fills would muddy each other)
    // animate the first drawing of this box only: live pages redraw every few seconds and should not replay it
    const animate = !container._drawn;
    container._drawn = true;
    const bandSets = bands.flatMap((b) => [
        { label: b.name || "range", data: b.points.map((p) => ({ x: p.x, y: p.hi })), parsing: false, _aux: true, borderWidth: 0, pointRadius: 0,
          pointHoverRadius: 0, fill: "+1", backgroundColor: chartRgba(b.color, 0.22), cubicInterpolationMode: "monotone", order: 3 },
        { label: "", data: b.points.map((p) => ({ x: p.x, y: p.lo })), parsing: false, _aux: true, borderWidth: 0, pointRadius: 0,
          pointHoverRadius: 0, fill: false, cubicInterpolationMode: "monotone", order: 3 }]);
    const refSets = refs.map((r) => ({
        label: r.name, data: [{ x: 0, y: r.y }, { x: xEnd, y: r.y }], parsing: false, _ref: true, borderColor: r.color || muted,
        backgroundColor: r.color || muted, borderWidth: 1.5, borderDash: [6, 4], pointRadius: 0, pointHoverRadius: 0, fill: false, order: 2 }));

    container._chart = new Chart(canvas, {
        type: "line",
        data: {
            datasets: series.map((se) => {
                const pts = se.points.filter(has);
                return {
                    label: se.name, data: pts, parsing: false, borderColor: se.color,
                    backgroundColor: fill && se.fill !== false ? chartGradient(se.color, alpha) : se.color, fill: fill && se.fill !== false ? "start" : false,
                    borderWidth: se.width || 2.25, cubicInterpolationMode: "monotone", spanGaps: true, clip: 8, order: 1,  // monotone: smooth, never overshoots a value
                    pointRadius: pts.map((p) => (final(p) ? 4.5 : opts.small || pts.length > 60 ? 0 : 2.6)),   // dense lines: no dots
                    pointHoverRadius: pts.map((p) => (final(p) ? 5.5 : 4)),
                    pointBackgroundColor: pts.map((p) => (final(p) ? color("--panel") : se.color)), pointBorderColor: se.color,
                    pointBorderWidth: pts.map((p) => (final(p) ? 2 : 0)),
                };
            }).concat(bandSets, refSets),
        },
        plugins: refSets.length ? [chartRefLabels] : [],
        options: {
            responsive: true, maintainAspectRatio: false, animation: animate ? { duration: 700, easing: "easeOutQuart" } : false, layout: { padding: { right: 8 } },
            interaction: { mode: "nearest", axis: "x", intersect: false },     // hover anywhere: the nearest timestep
            scales: {
                x: {
                    type: "linear", min: 0, max: xEnd,             // the axis ends where training ends
                    ticks: { color: muted, font, maxTicksLimit: opts.small ? 4 : 6, callback: (v) => xFormat(v) },
                    grid: { drawOnChartArea: false, drawTicks: false }, border: { color: color("--line-strong") },
                },
                y: {
                    suggestedMin: opts.min, suggestedMax: opts.max,
                    ticks: { color: muted, font, maxTicksLimit: opts.small ? 3 : 5, callback: (v) => format(v) },
                    grid: { color: color("--line"), drawTicks: false }, border: { display: false },
                },
            },
            plugins: {
                legend: { display: false },                // the HTML legend above matches the rest of the Lab
                tooltip: {
                    ...tooltip,
                    filter: (item) => !item.dataset._aux,           // the band's edges are not values of their own
                    callbacks: {
                        title: (items) => (items.length ? `${fmt.int(items[0].parsed.x)} steps` : ""),
                        label: (item) => `${series.length + refSets.length > 1 ? item.dataset.label + ": " : ""}${format(item.parsed.y)}`
                            + (final(item.raw) ? " (final)" : ""),
                        labelColor: (item) => ({ borderColor: item.dataset.borderColor, backgroundColor: item.dataset.borderColor }),
                    },
                },
            },
        },
    });
}

// eval_history rows -> chart points for one column
function historyPoints(history, column) {
    return (history?.rows || []).map((r) => ({ x: r.timesteps, y: typeof r[column] === "number" ? r[column] : null, label: r.label }));
}

// Horizontal bars, one per item, with a dot for every value behind it (e.g. a setup's mean, with one dot per seed).
//   drawBars(container, {title, sub, help, headline, bars: [{name, color, value, points: [{y, label}]}], format, min, max})
// Bars keep the given order. The value is written at the end of each bar; hovering a dot names it.
function drawBars(container, opts) {
    if (container._chart) { container._chart.destroy(); container._chart = null; }
    const { color, font, tooltip } = chartTheme(false);
    const format = opts.format || ((v) => String(v));
    const bars = opts.bars.filter((b) => typeof b.value === "number");
    container.innerHTML = "";
    container.classList.add("chart");
    if (opts.title) container.append(el("h4", opts.help ? { title: opts.help } : {}, opts.title));
    if (opts.sub) container.append(el("div", { class: "sub" }, opts.sub));
    if (opts.headline && opts.headline.value !== null && opts.headline.value !== undefined) {
        container.append(el("div", { class: "chart-headline" }, el("b", {}, opts.headline.value), opts.headline.text ? el("span", {}, opts.headline.text) : null));
    }
    const height = opts.height || Math.max(120, 46 * bars.length + 40);
    if (!bars.length || !chartsAvailable()) {
        container.append(el("div", { class: "plot empty-plot", style: `height:${height}px` }, bars.length ? CHART_MISSING : "nothing recorded"));
        return;
    }
    const plot = el("div", { class: "plot", style: `height:${height}px` }), canvas = document.createElement("canvas");
    plot.append(canvas);
    container.append(plot);
    const muted = color("--muted"), ink = color("--ink"), panel = color("--panel");
    const animate = !container._drawn;
    container._drawn = true;
    // each bar fades in from its left end: the colour gets stronger towards the value
    const barFill = (ctx) => {
        const b = bars[ctx.dataIndex], { ctx: c, chartArea } = ctx.chart;
        if (!b || !chartArea) return chartRgba(b?.color || muted, 0.6);
        const g = c.createLinearGradient(chartArea.left, 0, chartArea.right, 0);
        g.addColorStop(0, chartRgba(b.color, 0.25));
        g.addColorStop(1, chartRgba(b.color, 0.85));
        return g;
    };
    const dots = bars.flatMap((b) => (b.points || []).filter((p) => typeof p.y === "number").map((p) => ({ x: p.y, y: b.name, label: p.label, color: b.color })));
    const valueLabels = {
        id: "barValues",
        afterDatasetsDraw(chart) {
            const meta = chart.getDatasetMeta(0), c = chart.ctx;
            c.save();
            c.font = `600 12px ${getComputedStyle(document.body).fontFamily}`;
            c.fillStyle = ink; c.textBaseline = "middle"; c.textAlign = "left";
            meta.data.forEach((bar, i) => {
                const top = Math.max(bar.x, ...dots.filter((d) => d.y === bars[i].name).map((d) => chart.scales.x.getPixelForValue(d.x)));
                c.fillText(format(bars[i].value), top + 8, bar.y);
            });
            c.restore();
        },
    };
    container._chart = new Chart(canvas, {
        type: "bar",
        data: {
            labels: bars.map((b) => b.name),
            datasets: [
                { type: "bar", label: "mean", data: bars.map((b) => b.value), backgroundColor: barFill, borderRadius: 5, borderSkipped: false,
                  barPercentage: 0.72, categoryPercentage: 0.9, order: 2 },
                { type: "scatter", label: "runs", data: dots, pointRadius: 4.5, pointHoverRadius: 6, pointBackgroundColor: dots.map((d) => d.color),
                  pointBorderColor: panel, pointBorderWidth: 1.5, order: 1 },
            ],
        },
        options: {
            indexAxis: "y", responsive: true, maintainAspectRatio: false,
            animation: animate ? { duration: 700, easing: "easeOutQuart" } : false,
            layout: { padding: { right: 56 } },                 // room for the value written after the longest bar
            scales: {
                x: { suggestedMin: opts.min ?? 0, suggestedMax: opts.max, ticks: { color: muted, font, maxTicksLimit: 6, callback: (v) => format(v) },
                     grid: { color: color("--line"), drawTicks: false }, border: { display: false } },
                y: { type: "category", ticks: { color: ink, font: { ...font, size: 12 } }, grid: { display: false }, border: { color: color("--line-strong") } },
            },
            plugins: {
                legend: { display: false },
                tooltip: { ...tooltip, callbacks: {
                    title: (items) => (items[0]?.dataset.type === "scatter" ? items[0].raw.label || "" : items[0]?.label || ""),
                    label: (item) => item.dataset.type === "scatter" ? format(item.raw.x) : `mean ${format(item.parsed.x)}`,
                } },
            },
        },
        plugins: [valueLabels],
    });
}

// A doughnut of shares, e.g. how often each skill was picked. Each slice is {name, value, color}; the legend beside it lists every
// slice with its percentage, so long skill names stay readable. center: {value, text}: written in the hole (the chart's message).
//   drawPie(container, {title, sub, help, slices, center, empty, height})
function drawPie(container, opts) {
    if (container._chart) { container._chart.destroy(); container._chart = null; }
    const { color, tooltip } = chartTheme(false);
    const slices = (opts.slices || []).filter((s) => s.value > 0), total = slices.reduce((a, s) => a + s.value, 0);
    const pct = (v) => (total ? `${(100 * v / total).toFixed(1)}%` : "—");

    container.innerHTML = "";
    container.classList.add("chart", "pie-chart");
    if (opts.title) container.append(el("h4", opts.help ? { title: opts.help } : {}, opts.title));
    if (opts.sub) container.append(el("div", { class: "sub" }, opts.sub));
    const height = opts.height || 200;
    if (!total || !chartsAvailable()) {
        container.append(el("div", { class: "plot empty-plot", style: `height:${height}px` }, total ? CHART_MISSING : (opts.empty || "nothing to show yet")));
        return;
    }
    const plot = el("div", { class: "plot pie-plot", style: `height:${height}px;width:${height}px` }), canvas = document.createElement("canvas");
    plot.append(canvas);
    if (opts.center) plot.append(el("div", { class: "pie-center" }, el("b", {}, opts.center.value), opts.center.text ? el("span", {}, opts.center.text) : null));
    const legend = el("div", { class: "pie-legend" }, slices.map((s) =>
        el("div", { class: "pie-row", title: `${s.name}: ${fmt.int(s.value)} picks` },
            el("i", { class: "swatch", style: `background:${s.color}` }), el("span", { class: "name" }, s.name), el("b", {}, pct(s.value)))));
    container.append(el("div", { class: "pie-body" }, plot, legend));

    const animate = !container._drawn;
    container._drawn = true;
    container._chart = new Chart(canvas, {
        type: "doughnut",
        data: { labels: slices.map((s) => s.name),
                datasets: [{ data: slices.map((s) => s.value), backgroundColor: slices.map((s) => s.color), borderColor: color("--panel"), borderWidth: 2, hoverOffset: 6 }] },
        options: {
            responsive: true, maintainAspectRatio: false, cutout: "62%",
            animation: animate ? { duration: 700, easing: "easeOutQuart" } : false,
            layout: { padding: 6 },
            plugins: {
                legend: { display: false },
                tooltip: { ...tooltip, callbacks: { label: (item) => ` ${pct(item.raw)} · ${fmt.int(item.raw)} picks` } },
            },
        },
    });
}

// one colour per skill, in manifest order (the Runs page's skill doughnuts and the Compare page's skill-use chart)
const SKILL_COLORS = ["#6f93f5", "#5bc98a", "#e9a23b", "#f2786c", "#b48cf2", "#4fc3d0", "#e07ab8", "#a8b84a"];

// the shared top of a chart box: title, sub line, optional legend. Returns the plot div, or null (with a message) when there is nothing to draw.
function chartFrame(container, opts, has, legend, height) {
    if (container._chart) { container._chart.destroy(); container._chart = null; }
    container.innerHTML = "";
    container.classList.add("chart");
    if (opts.title) container.append(el("h4", opts.help ? { title: opts.help } : {}, opts.title));
    if (opts.sub) container.append(el("div", { class: "sub" }, opts.sub));
    if (legend && legend.length) container.append(el("div", { class: "legend" }, legend.map((l) => el("span", {}, el("i", { class: "swatch", style: `background:${l.color}` }), l.name))));
    if (!has || !chartsAvailable()) {
        container.append(el("div", { class: "plot empty-plot", style: `height:${height}px` }, has ? CHART_MISSING : (opts.empty || "nothing recorded")));
        return null;
    }
    const plot = el("div", { class: "plot", style: `height:${height}px` }), canvas = document.createElement("canvas");
    plot.append(canvas);
    container.append(plot);
    const animate = !container._drawn;
    container._drawn = true;
    return { canvas, animate };
}

// Box plots, one row per group: the box is the middle half of the values (25th to 75th percentile), the line in it the median,
// the whiskers the lowest and highest value, and every value is a dot (so a box of 1 game is just a dot).
//   drawBoxes(container, {title, sub, help, format, min, max, groups: [{name, color, values: [number], labels: [text]}]})
function boxStats(values) {
    const v = [...values].sort((a, b) => a - b), q = (f) => { const i = (v.length - 1) * f, lo = Math.floor(i); return v[lo] + (v[Math.ceil(i)] - v[lo]) * (i - lo); };
    return { min: v[0], q1: q(0.25), median: q(0.5), q3: q(0.75), max: v[v.length - 1], mean: v.reduce((a, b) => a + b, 0) / v.length, n: v.length };
}
function drawBoxes(container, opts) {
    const { color, font, tooltip } = chartTheme(false);
    const format = opts.format || ((v) => String(v));
    const groups = opts.groups.filter((g) => g.values.length).map((g) => ({ ...g, stats: boxStats(g.values) }));
    const f = chartFrame(container, opts, groups.length, null, opts.height || Math.max(130, 58 * groups.length + 44));
    if (!f) return;
    const muted = color("--muted"), ink = color("--ink"), panel = color("--panel");
    // the dots spread up and down a little inside their row (a fixed pattern, so a redraw does not move them)
    const dots = groups.flatMap((g, gi) => g.values.map((x, k) => ({ x, y: gi + (((k * 7) % 11) / 10 - 0.5) * 0.36, label: g.labels?.[k], color: g.color, group: g.name })));
    const whiskers = {
        id: "boxWhiskers",
        beforeDatasetsDraw(chart) {
            const c = chart.ctx, xs = chart.scales.x, ys = chart.scales.y;
            c.save();
            groups.forEach((g, gi) => {
                const y = ys.getPixelForValue(gi), h = 14, s = g.stats;
                c.strokeStyle = chartRgba(g.color, 0.9); c.lineWidth = 1.5;
                c.beginPath();
                c.moveTo(xs.getPixelForValue(s.min), y); c.lineTo(xs.getPixelForValue(s.q1), y);
                c.moveTo(xs.getPixelForValue(s.q3), y); c.lineTo(xs.getPixelForValue(s.max), y);
                for (const v of [s.min, s.max]) { c.moveTo(xs.getPixelForValue(v), y - h / 2); c.lineTo(xs.getPixelForValue(v), y + h / 2); }
                c.stroke();
            });
            c.restore();
        },
        afterDatasetsDraw(chart) {
            const c = chart.ctx, xs = chart.scales.x, ys = chart.scales.y, area = chart.chartArea;
            c.save();
            groups.forEach((g, gi) => {
                const y = ys.getPixelForValue(gi), h = 30, x = xs.getPixelForValue(g.stats.median);
                c.strokeStyle = ink; c.lineWidth = 2.5;
                c.beginPath(); c.moveTo(x, y - h / 2); c.lineTo(x, y + h / 2); c.stroke();
                c.font = `600 12px ${getComputedStyle(document.body).fontFamily}`; c.fillStyle = ink; c.textBaseline = "middle"; c.textAlign = "left";
                c.fillText(`median ${format(g.stats.median)}`, Math.min(xs.getPixelForValue(g.stats.max) + 10, area.right - 4), y);
            });
            c.restore();
        },
    };
    container._chart = new Chart(f.canvas, {
        data: {
            labels: groups.map((g) => g.name),
            datasets: [
                { type: "bar", label: "middle half", data: groups.map((g) => [g.stats.q1, g.stats.q3]), backgroundColor: groups.map((g) => chartRgba(g.color, 0.28)),
                  borderColor: groups.map((g) => g.color), borderWidth: 1.5, borderRadius: 4, borderSkipped: false, barPercentage: 0.62, categoryPercentage: 0.9, order: 2 },
                { type: "scatter", label: "games", data: dots, pointRadius: 3.2, pointHoverRadius: 5, pointBackgroundColor: dots.map((d) => chartRgba(d.color, 0.85)),
                  pointBorderColor: panel, pointBorderWidth: 1, order: 1, yAxisID: "dots" },
            ],
        },
        options: {
            indexAxis: "y", responsive: true, maintainAspectRatio: false,
            animation: f.animate ? { duration: 600, easing: "easeOutQuart" } : false,
            layout: { padding: { right: 110 } },               // room for the median written after the longest whisker
            scales: {
                x: { type: "linear", suggestedMin: opts.min ?? 0, suggestedMax: opts.max, ticks: { color: muted, font, maxTicksLimit: 7, callback: (v) => format(v) },
                     grid: { color: color("--line"), drawTicks: false }, border: { display: false } },
                y: { type: "category", offset: true, ticks: { color: ink, font: { ...font, size: 12 } }, grid: { display: false }, border: { color: color("--line-strong") } },
                // the dots: row i is i on this axis, lined up with the category rows (top row first)
                dots: { type: "linear", axis: "y", min: -0.5, max: groups.length - 0.5, reverse: true, display: false },
            },
            plugins: {
                legend: { display: false },
                tooltip: { ...tooltip, callbacks: {
                    title: (items) => (items[0]?.dataset.type === "scatter" ? items[0].raw.group : items[0]?.label || ""),
                    label: (item) => {
                        if (item.dataset.type === "scatter") return `${item.raw.label ? item.raw.label + ": " : ""}${format(item.raw.x)}`;
                        const s = groups[item.dataIndex].stats;
                        return [`median ${format(s.median)} · mean ${format(s.mean)}`, `middle half ${format(s.q1)} to ${format(s.q3)}`, `lowest ${format(s.min)} · highest ${format(s.max)} · ${s.n} games`];
                    },
                } },
            },
        },
        plugins: [whiskers],
    });
}

// 100% stacked horizontal bars, one per row, each split into the same parts (e.g. the share of games that reached each level).
//   drawStackedBars(container, {title, sub, help, parts: [{name, color}], rows: [{name, color, counts: [n per part]}]})
function drawStackedBars(container, opts) {
    const { color, font, tooltip } = chartTheme(false);
    const rows = opts.rows.filter((r) => r.counts.some((n) => n > 0));
    const f = chartFrame(container, opts, rows.length, opts.parts, opts.height || Math.max(110, 50 * rows.length + 40));
    if (!f) return;
    const muted = color("--muted"), ink = color("--ink"), panel = color("--panel");
    const totals = rows.map((r) => r.counts.reduce((a, b) => a + b, 0));
    const share = (ri, pi) => (totals[ri] ? rows[ri].counts[pi] / totals[ri] : 0);
    // each part's share written inside its piece, when the piece is wide enough
    const labels = {
        id: "stackLabels",
        afterDatasetsDraw(chart) {
            const c = chart.ctx;
            c.save();
            c.font = `600 11.5px ${getComputedStyle(document.body).fontFamily}`; c.textBaseline = "middle"; c.textAlign = "center";
            chart.data.datasets.forEach((d, pi) => chart.getDatasetMeta(pi).data.forEach((bar, ri) => {
                const w = Math.abs(bar.x - bar.base), v = share(ri, pi);
                if (w < 34 || !v) return;
                c.fillStyle = "#10131a";
                c.fillText(`${Math.round(100 * v)}%`, (bar.x + bar.base) / 2, bar.y);
            }));
            c.restore();
        },
    };
    container._chart = new Chart(f.canvas, {
        type: "bar",
        data: {
            labels: rows.map((r) => r.name),
            datasets: opts.parts.map((p, pi) => ({ label: p.name, data: rows.map((_, ri) => share(ri, pi)), backgroundColor: p.color, borderColor: panel, borderWidth: 1,
                                                 barPercentage: 0.66, categoryPercentage: 0.9 })),
        },
        options: {
            indexAxis: "y", responsive: true, maintainAspectRatio: false,
            animation: f.animate ? { duration: 600, easing: "easeOutQuart" } : false,
            scales: {
                x: { stacked: true, min: 0, max: 1, ticks: { color: muted, font, maxTicksLimit: 6, callback: (v) => `${Math.round(100 * v)}%` },
                     grid: { color: color("--line"), drawTicks: false }, border: { display: false } },
                y: { stacked: true, ticks: { color: ink, font: { ...font, size: 12 } }, grid: { display: false }, border: { color: color("--line-strong") } },
            },
            plugins: {
                legend: { display: false },
                tooltip: { ...tooltip, callbacks: { label: (item) => ` ${item.dataset.label}: ${fmt.pct(item.raw, 0)} (${rows[item.dataIndex].counts[item.datasetIndex]} of ${totals[item.dataIndex]} games)` } },
            },
        },
        plugins: [labels],
    });
}

// Stacked areas over training steps: each series' share stacked on the ones before it, so the top edge is their total.
//   drawStackedArea(container, {title, sub, help, format, max, series: [{name, color, points: [{x, y}]}]})
function drawStackedArea(container, opts) {
    const { color, font, tooltip } = chartTheme(false);
    const format = opts.format || ((v) => String(v));
    const series = opts.series.filter((s) => s.points.length);
    const f = chartFrame(container, opts, series.length, series, opts.height || 240);
    if (!f) return;
    const muted = color("--muted");
    const single = series.every((s) => s.points.length === 1);       // one evaluation only: draw dots, not areas
    container._chart = new Chart(f.canvas, {
        type: "line",
        data: { datasets: series.map((s, i) => ({ label: s.name, data: s.points, parsing: false, borderColor: s.color, backgroundColor: chartRgba(s.color, 0.45),
                                                fill: single ? false : i === 0 ? "origin" : "-1", borderWidth: 1.8, pointRadius: single ? 5 : 2.4, pointHoverRadius: 5,
                                                pointBackgroundColor: s.color, cubicInterpolationMode: "monotone" })) },
        options: {
            responsive: true, maintainAspectRatio: false,
            animation: f.animate ? { duration: 600, easing: "easeOutQuart" } : false,
            interaction: { mode: "index", intersect: false },
            scales: {
                x: { type: "linear", min: Math.min(...series.flatMap((s) => s.points.map((p) => p.x))), max: Math.max(...series.flatMap((s) => s.points.map((p) => p.x))),
                     ticks: { color: muted, font, maxTicksLimit: 6, callback: (v) => fmt.steps(v) }, grid: { drawOnChartArea: false, drawTicks: false },
                     border: { color: color("--line-strong") } },
                y: { stacked: true, min: 0, suggestedMax: opts.max, ticks: { color: muted, font, maxTicksLimit: 5, callback: (v) => format(v) },
                     grid: { color: color("--line"), drawTicks: false }, border: { display: false } },
            },
            plugins: {
                legend: { display: false },
                tooltip: { ...tooltip, callbacks: { title: (items) => `${fmt.steps(items[0]?.parsed.x)} steps`, label: (item) => ` ${item.dataset.label}: ${format(item.raw.y)}`,
                    footer: (items) => `skills together: ${format(items.reduce((a, it) => a + it.raw.y, 0))}` } },
            },
        },
    });
}

// A scatter of points, one colour per series (e.g. one dot per game, per model), with named axes.
//   drawScatter(container, {title, sub, help, xLabel, yLabel, format, xFormat, series: [{name, color, points: [{x, y, label}]}]})
function drawScatter(container, opts) {
    const { color, font, tooltip } = chartTheme(false);
    const format = opts.format || ((v) => String(v)), xFormat = opts.xFormat || format;
    const series = opts.series.filter((s) => s.points.length);
    const f = chartFrame(container, opts, series.length, series.length > 1 ? series : null, opts.height || 300);
    if (!f) return;
    const muted = color("--muted"), panel = color("--panel");
    const axisTitle = (text) => (text ? { display: true, text, color: muted, font } : undefined);
    container._chart = new Chart(f.canvas, {
        type: "scatter",
        // sorted by x: with parsing off, Chart.js takes the x range from the first and last point
        data: { datasets: series.map((s) => ({ label: s.name, data: [...s.points].sort((a, b) => a.x - b.x), parsing: false, pointRadius: 4.2, pointHoverRadius: 6.5,
                                               backgroundColor: chartRgba(s.color, 0.7), borderColor: panel, borderWidth: 1 })) },
        options: {
            responsive: true, maintainAspectRatio: false,
            animation: f.animate ? { duration: 600, easing: "easeOutQuart" } : false,
            scales: {
                x: { type: "linear", title: axisTitle(opts.xLabel), ticks: { color: muted, font, maxTicksLimit: 8, callback: (v) => xFormat(v) },
                     grid: { color: color("--line"), drawTicks: false }, border: { color: color("--line-strong") } },
                y: { type: "linear", beginAtZero: true, title: axisTitle(opts.yLabel), ticks: { color: muted, font, maxTicksLimit: 6, callback: (v) => format(v) },
                     grid: { color: color("--line"), drawTicks: false }, border: { display: false } },
            },
            plugins: {
                legend: { display: false },
                tooltip: { ...tooltip, callbacks: {
                    title: (items) => items[0]?.dataset.label || "",
                    label: (item) => [`${format(item.raw.y)} points in ${xFormat(item.raw.x)} steps`, item.raw.label].filter(Boolean),
                } },
            },
        },
    });
}

// Re-apply CSS theme colours to all live Chart.js instances whenever the user toggles light/dark mode.
document.addEventListener("sf:theme", () => {
    if (!chartsAvailable()) return;
    const { color, tooltip } = chartTheme(false);
    const muted = color("--muted"), ink = color("--ink"), panel = color("--panel"), line = color("--line"), strong = color("--line-strong");
    for (const box of document.querySelectorAll(".chart")) {
        const ch = box._chart;
        if (!ch) continue;
        const scales = ch.options?.scales || {};
        for (const sc of Object.values(scales)) {
            if (sc?.ticks) sc.ticks.color = sc.type === "category" ? ink : muted;
            if (sc?.title) sc.title.color = muted;
            if (sc?.grid && sc.grid.color) sc.grid.color = line;
            if (sc?.border && sc.border.color) sc.border.color = strong;
        }
        if (ch.options?.plugins?.tooltip) {
            Object.assign(ch.options.plugins.tooltip, {
                backgroundColor: tooltip.backgroundColor,
                borderColor: tooltip.borderColor,
                titleColor: tooltip.titleColor,
                bodyColor: tooltip.bodyColor,
            });
        }
        for (const ds of ch.data?.datasets || []) {
            if (ds.pointBorderColor && typeof ds.pointBorderColor === "string") ds.pointBorderColor = panel;
            if (ch.config?.type === "scatter" && typeof ds.borderColor === "string") ds.borderColor = panel;
            if (ch.config?.type === "doughnut" && typeof ds.borderColor === "string") ds.borderColor = panel;
        }
        ch.update("none");
    }
});

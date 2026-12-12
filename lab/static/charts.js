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

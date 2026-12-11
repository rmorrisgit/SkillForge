// Charts for every Lab page, drawn with Chart.js 4 (/vendor/chart.umd.min.js, MIT licence beside it). Load it before
// this file. python bootstrap.py downloads it (pinned and hash-checked) into pacman_gym/web/vendor, which the Lab serves at
// /vendor/; it is not committed because it is over the repo's 200 KB file limit (tests/test_bundled_evaluation.py).
// Without it every chart says how to fix that, and the rest of the page works. Re-renders when its container resizes.
//   drawChart(container, {title, sub, help, series: [{name, color, points: [{x, y, label}]}], format, xFormat, min, max, xMax,
//                         height, small, legend})
// min/max/xMax are "at least" bounds: the axes still grow to fit the data. A point labelled "final" (the final model) is drawn
// as a hollow ring. Uses common.js (el, fmt).

const CHART_MISSING = "Charts need Chart.js: run python bootstrap.py (it downloads it), then reload this page.";
function chartsAvailable() { return typeof Chart !== "undefined"; }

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
    if (opts.legend !== false && opts.series.length > 1) {
        container.append(el("div", { class: "legend" }, opts.series.map((se) =>
            el("span", {}, el("i", { class: "swatch", style: `background:${se.color}` }), se.name))));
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

    container._chart = new Chart(canvas, {
        type: "line",
        data: {
            datasets: series.map((se) => {
                const pts = se.points.filter(has);
                return {
                    label: se.name, data: pts, parsing: false, borderColor: se.color, backgroundColor: se.color,
                    borderWidth: 2, tension: 0, spanGaps: true, clip: 8,      // a point on the axis ends is not cut in half
                    pointRadius: pts.map((p) => (final(p) ? 4.5 : opts.small ? 0 : 2.6)),
                    pointHoverRadius: pts.map((p) => (final(p) ? 5.5 : 4)),
                    pointBackgroundColor: pts.map((p) => (final(p) ? color("--panel") : se.color)), pointBorderColor: se.color,
                    pointBorderWidth: pts.map((p) => (final(p) ? 2 : 0)),
                };
            }),
        },
        options: {
            responsive: true, maintainAspectRatio: false, animation: false, layout: { padding: { right: 8 } },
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
                    callbacks: {
                        title: (items) => (items.length ? `${fmt.int(items[0].parsed.x)} steps` : ""),
                        label: (item) => `${series.length > 1 ? item.dataset.label + ": " : ""}${format(item.parsed.y)}`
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

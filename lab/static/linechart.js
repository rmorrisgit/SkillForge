// Minimal SVG line chart (no library): axes, grid, legend, hover tooltip. Re-renders when its container resizes.
//   lineChart(container, {title, sub, help, series: [{name, color, points: [{x, y, label}]}], format, min, max, xMax, height})
// min/max/xMax are "at least" bounds: the axes still grow to fit the data.

function niceTicks(lo, hi, count) {
    if (!(hi > lo)) { hi = lo + 1; }
    const raw = (hi - lo) / Math.max(1, count);
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) || 10 * mag;
    const ticks = [];
    for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-6; v += step) ticks.push(+v.toFixed(10));
    return { ticks, lo: Math.min(lo, ticks[0]), hi: Math.max(hi, ticks[ticks.length - 1]) };
}

function lineChart(container, opts) {
    const SVG = "http://www.w3.org/2000/svg";
    const s = (tag, attrs) => { const n = document.createElementNS(SVG, tag); for (const k in attrs) n.setAttribute(k, attrs[k]); return n; };
    const format = opts.format || ((v) => String(v));
    const xFormat = opts.xFormat || fmt.steps;
    container.classList.add("chart");
    if (opts.small) container.classList.add("small");

    function render() {
        container.innerHTML = "";
        if (opts.title) container.append(el("h4", opts.help ? { title: opts.help } : {}, opts.title));   // help: hover text
        if (opts.sub) container.append(el("div", { class: "sub" }, opts.sub));
        const series = opts.series.filter((se) => se.points.some((p) => p.y !== null && p.y !== undefined));
        if (opts.legend !== false && opts.series.length > 1) {
            container.append(el("div", { class: "legend" }, opts.series.map((se) =>
                el("span", {}, el("i", { class: "swatch", style: `background:${se.color}` }), se.name))));
        }
        const W = Math.max(280, container.clientWidth - (opts.small ? 0 : 24)), H = opts.height || 240;
        const m = { l: 48, r: 14, t: 10, b: 28 };
        const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, height: H });
        container.append(svg);
        const all = series.flatMap((se) => se.points.filter((p) => p.y !== null && p.y !== undefined));
        if (!all.length) {
            const t = s("text", { x: W / 2, y: H / 2, "text-anchor": "middle" }); t.textContent = "no evaluations yet";
            svg.append(t); return;
        }
        const xs = all.map((p) => p.x), ys = all.map((p) => p.y);
        const xt = niceTicks(0, Math.max(opts.xMax || 0, ...xs), 5);
        let ylo = opts.min !== undefined ? Math.min(opts.min, ...ys) : Math.min(...ys);
        let yhi = opts.max !== undefined ? Math.max(opts.max, ...ys) : Math.max(...ys);
        if (yhi === ylo) yhi = ylo + 1;
        const yt = niceTicks(ylo, yhi, 4);
        const X = (x) => m.l + (x - xt.lo) / (xt.hi - xt.lo) * (W - m.l - m.r);
        const Y = (y) => H - m.b - (y - yt.lo) / (yt.hi - yt.lo) * (H - m.t - m.b);

        const grid = s("g", { class: "grid" });
        for (const v of yt.ticks) {
            grid.append(s("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v) }));
            const t = s("text", { x: m.l - 6, y: Y(v) + 4, "text-anchor": "end" }); t.textContent = format(v); grid.append(t);
        }
        for (const v of xt.ticks) {
            const t = s("text", { x: X(v), y: H - 8, "text-anchor": "middle" }); t.textContent = xFormat(v); grid.append(t);
        }
        svg.append(grid);
        const axis = s("g", { class: "axis" });
        axis.append(s("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b }));
        svg.append(axis);

        for (const se of series) {
            const pts = se.points.filter((p) => p.y !== null && p.y !== undefined);
            svg.append(s("path", { d: pts.map((p, i) => `${i ? "L" : "M"}${X(p.x).toFixed(1)},${Y(p.y).toFixed(1)}`).join(""),
                                   fill: "none", stroke: se.color, "stroke-width": 2, "stroke-linejoin": "round" }));
            for (const p of pts) {
                const final = p.label === "final";
                svg.append(s("circle", { cx: X(p.x), cy: Y(p.y), r: final ? 4.5 : 2.6, fill: final ? "var(--panel)" : se.color,
                                         stroke: se.color, "stroke-width": final ? 2 : 0 }));
            }
        }

        // hover: nearest evaluation timestep across all series
        const cursor = s("line", { y1: m.t, y2: H - m.b, stroke: "var(--line-strong)", "stroke-dasharray": "3 3", visibility: "hidden" });
        svg.append(cursor);
        const tip = el("div", { class: "tip", style: "display:none" });
        container.append(tip);
        const overlay = s("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" });
        svg.append(overlay);
        const uniq = [...new Set(xs)].sort((a, b) => a - b);
        overlay.addEventListener("mousemove", (ev) => {
            const r = svg.getBoundingClientRect();
            const px = (ev.clientX - r.left) * (W / r.width);
            let best = uniq[0];
            for (const x of uniq) if (Math.abs(X(x) - px) < Math.abs(X(best) - px)) best = x;
            const tol = (xt.hi - xt.lo) * 0.02;
            const rows = series.map((se) => {
                const p = se.points.filter((q) => q.y !== null && q.y !== undefined)
                                   .reduce((a, q) => (Math.abs(q.x - best) < Math.abs((a ? a.x : Infinity) - best) ? q : a), null);
                return p && Math.abs(p.x - best) <= tol ? { se, p } : null;
            }).filter(Boolean);
            cursor.setAttribute("x1", X(best)); cursor.setAttribute("x2", X(best)); cursor.setAttribute("visibility", "visible");
            tip.innerHTML = "";
            tip.append(el("b", {}, `${fmt.int(best)} steps`));
            for (const { se, p } of rows) {
                tip.append(el("div", {}, el("i", { class: "swatch", style: `background:${se.color}` }),
                              `${series.length > 1 ? se.name + ": " : ""}${format(p.y)}${p.label === "final" ? " (final)" : ""}`));
            }
            tip.style.display = "block";
            const cr = container.getBoundingClientRect();
            let left = ev.clientX - cr.left + 14;
            if (left + tip.offsetWidth > cr.width) left = ev.clientX - cr.left - tip.offsetWidth - 14;
            tip.style.left = left + "px";
            tip.style.top = (ev.clientY - cr.top + 10) + "px";
        });
        overlay.addEventListener("mouseleave", () => { tip.style.display = "none"; cursor.setAttribute("visibility", "hidden"); });
    }

    render();
    if (!container._ro) {
        let lastW = container.clientWidth;
        container._ro = new ResizeObserver(() => {
            if (Math.abs(container.clientWidth - lastW) > 4) { lastW = container.clientWidth; container._render(); }
        });
        container._ro.observe(container);
    }
    container._render = render;
}

// eval_history rows -> chart points for one column
function historyPoints(history, column) {
    return (history?.rows || []).map((r) => ({ x: r.timesteps, y: typeof r[column] === "number" ? r[column] : null, label: r.label }));
}

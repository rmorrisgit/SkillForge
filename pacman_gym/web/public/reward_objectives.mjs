// Reward Objectives comparison modal for the public Models page.
// Rows are reward components, columns are reward objectives. Everything shown (objective names, intent, components, weights, component
// explanations) comes from GET /api/library/reward-objectives, which reads configs/default.toml and skillforge/rewards.py; nothing is hardcoded here.
// The weights are CONFIGURED training weights. They are not rewards a model earned in a game and not game scores.

import { el } from "./ui.mjs";

let cache = null;          // resolved payload
let inflight = null;

function loadObjectives() {
  if (cache) return Promise.resolve(cache);
  if (!inflight) {
    inflight = fetch("/api/library/reward-objectives", { headers: { Accept: "application/json" } })
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then((d) => {
        if (!d || !Array.isArray(d.objectives)) throw new Error("unexpected response");
        cache = d;
        return d;
      })
      .finally(() => { inflight = null; });
  }
  return inflight;
}

const tone = (v) => (v > 0 ? "pos" : v < 0 ? "neg" : "zero");

// One floating tooltip for the whole modal (position: fixed, so the table's horizontal scroll cannot clip it).
function createTooltip(root) {
  const tip = el("div", { class: "sf-ro-tip", role: "tooltip", id: "sf-ro-tip", hidden: true });
  root.append(tip);
  const show = (target, text) => {
    tip.textContent = text;
    tip.hidden = false;
    // measure from the origin so the previous position cannot squeeze the tooltip against the viewport edge
    tip.style.left = "0px";
    tip.style.top = "0px";
    const r = target.getBoundingClientRect();
    const t = tip.getBoundingClientRect();
    const vw = document.documentElement.clientWidth, vh = document.documentElement.clientHeight;
    // centred under the icon, then nudged back inside the viewport if it would stick out
    const left = Math.max(8, Math.min(vw - t.width - 8, r.left + r.width / 2 - t.width / 2));
    const fitsBelow = r.bottom + 6 + t.height <= vh - 8;
    const fitsAbove = r.top - 6 - t.height >= 8;
    const top = fitsBelow || !fitsAbove ? Math.min(r.bottom + 6, Math.max(8, vh - t.height - 8)) : r.top - 6 - t.height;
    tip.style.left = `${left}px`;
    tip.style.top = `${Math.max(8, top)}px`;
  };
  // The tooltip can be hovered and its text selected and copied, so hiding is delayed slightly and cancelled while the pointer is on it.
  let timer = null, over = false;
  const cancel = () => { if (timer) { clearTimeout(timer); timer = null; } };
  const hideNow = () => { cancel(); over = false; tip.hidden = true; };
  const hide = () => { cancel(); timer = setTimeout(() => { if (!over) tip.hidden = true; timer = null; }, 150); };
  tip.addEventListener("mouseenter", () => { over = true; cancel(); });
  tip.addEventListener("mouseleave", () => { over = false; if (!tip.dataset.pinned) hide(); });
  const showCancelling = (target, text) => { cancel(); show(target, text); };
  return { show: showCancelling, hide, hideNow, isOver: () => over, setPinned: (on) => { if (on) tip.dataset.pinned = "1"; else delete tip.dataset.pinned; } };
}

function weightText(v, formatWeight) {
  return v === 0 ? "0" : formatWeight(v);
}

/**
 * Open the modal.
 * @param {object} opts
 *   selected      objective name of the model being viewed (its column is highlighted), or null
 *   modelName     display name of that model
 *   modelWeights  that model's recorded configured weights ({term: weight}) or null
 *   formatLabel   (key) => display label for a reward component
 *   formatWeight  (n) => signed weight text
 *   fallbackHelp  {term: description} used when the API has no description for a component
 */
export function openRewardObjectivesModal({ selected = null, modelName = "", modelWeights = null, formatLabel, formatWeight, fallbackHelp = {} }) {
  if (document.getElementById("sf-ro-modal")) return;
  const opener = document.activeElement;

  const body = el("div", { class: "sf-ro-body" }, el("div", { class: "sf-note" }, "Loading reward objectives…"));
  const closeBtn = el("button", { type: "button", class: "sf-btn sf-ro-close", "aria-label": "Close reward objectives" }, "Close");
  const panel = el(
    "div",
    { class: "sf-ro-panel", role: "dialog", "aria-modal": "true", "aria-labelledby": "sf-ro-title", tabindex: "-1" },
    el(
      "div",
      { class: "sf-ro-head" },
      el(
        "div",
        {},
        el("h2", { id: "sf-ro-title", class: "sf-ro-title" }, "Reward objectives"),
        el(
          "p",
          { class: "sf-ro-lede" },
          "Compare the reward weights each objective trains with. These are configured training weights, not rewards earned in a game and not game scores."
        )
      ),
      closeBtn
    ),
    body
  );
  const overlay = el("div", { class: "sf-ro-overlay", id: "sf-ro-modal" }, panel);
  const tooltip = createTooltip(overlay);

  const close = () => {
    document.removeEventListener("keydown", onKey, true);
    overlay.remove();
    document.body.classList.remove("sf-ro-open");
    if (opener && typeof opener.focus === "function" && document.contains(opener)) opener.focus();
  };
  function onKey(e) {
    if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); close(); return; }
    if (e.key !== "Tab") return;
    // keep keyboard focus inside the dialog
    const items = [...panel.querySelectorAll("button, [href], [tabindex]:not([tabindex='-1'])")].filter((n) => !n.disabled && n.offsetParent !== null);
    if (!items.length) return;
    const first = items[0], last = items[items.length - 1];
    if (e.shiftKey && (document.activeElement === first || document.activeElement === panel)) { e.preventDefault(); last.focus(); }
    else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
  }
  closeBtn.addEventListener("click", close);
  overlay.addEventListener("mousedown", (e) => { if (e.target === overlay) close(); });
  document.addEventListener("keydown", onKey, true);
  document.body.classList.add("sf-ro-open");
  document.body.append(overlay);
  closeBtn.focus();

  loadObjectives()
    .then((data) => {
      if (!document.body.contains(overlay)) return;
      body.replaceChildren(buildContent(data));
    })
    .catch((err) => {
      if (!document.body.contains(overlay)) return;
      body.replaceChildren(el("div", { class: "sf-note" }, `Reward objectives could not be loaded (${err.message || err}).`));
    });

  function buildContent(data) {
    const objectives = data.objectives;
    const help = { ...fallbackHelp, ...(data.term_help || {}) };
    const helpText = (t) => {
      const h = help[t];
      return h ? `${formatLabel(t)}: ${h.charAt(0).toUpperCase()}${h.slice(1)}${/[.)]$/.test(h) ? "" : "."}` : `${formatLabel(t)}: configured weight.`;
    };
    const core = new Set(data.core_terms || []);
    const terms = data.terms || [];

    // hover and keyboard focus show the tooltip; a click pins it open until the next click elsewhere (like the viewer's help icons)
    let pinned = null;
    const attachHelp = (btn, text) => {
      btn.setAttribute("aria-describedby", "sf-ro-tip");
      btn.addEventListener("mouseenter", () => tooltip.show(btn, text));
      btn.addEventListener("focus", () => tooltip.show(btn, text));
      btn.addEventListener("mouseleave", () => { if (pinned !== btn) tooltip.hide(); });
      btn.addEventListener("blur", () => {
        if (tooltip.isOver()) return;            // focus moved because the user pressed inside the tooltip to select its text
        if (pinned === btn) { pinned = null; tooltip.setPinned(false); }
        tooltip.hide();
      });
      btn.addEventListener("click", () => {
        pinned = pinned === btn ? null : btn;
        tooltip.setPinned(!!pinned);
        if (pinned) tooltip.show(btn, text); else tooltip.hide();
      });
      return btn;
    };
    // the tooltip's position is fixed to the viewport, so scrolling the table or modal would leave it behind: hide it instead
    for (const n of [body, overlay]) n.addEventListener("scroll", () => { pinned = null; tooltip.setPinned(false); tooltip.hideNow(); }, true);
    // pressing anywhere outside the icons and the tooltip dismisses a pinned or lingering tooltip
    overlay.addEventListener("mousedown", (e) => {
      if (e.target.closest(".sf-ro-help, .sf-ro-tip")) return;
      pinned = null; tooltip.setPinned(false); tooltip.hideNow();
    });

    const headCells = objectives.map((o) => {
      const isSel = o.name === selected;
      return el(
        "th",
        { class: "sf-ro-objcol" + (isSel ? " sel" : ""), scope: "col", "aria-current": isSel ? "true" : null },
        el("div", { class: "sf-ro-objname mono" }, el("span", { class: "sf-ro-objlabel" }, o.name))
      );
    });

    const rows = terms.map((t) => {
      // plain-text name; the "?" button beside it is the tooltip trigger
      const btn = el("button", { type: "button", class: "sf-ro-help", "aria-label": `About ${formatLabel(t)}` }, "?");
      attachHelp(btn, helpText(t));
      const label = el("span", { class: "sf-ro-termwrap" }, el("span", { class: "sf-ro-term" }, formatLabel(t)), btn);
      const kind = core.has(t) ? "core" : "optional";
      const cells = objectives.map((o) => {
        const v = Number(o.weights?.[t] ?? 0);
        const active = Number.isFinite(v) && v !== 0;
        const cls = "sf-ro-cell" + (o.name === selected ? " sel" : "") + (active ? ` ${tone(v)}` : " zero");
        return el("td", { class: cls }, el("span", { class: "mono" }, active ? weightText(v, formatWeight) : "—"));
      });
      return el("tr", {}, el("th", { class: "sf-ro-rowhead", scope: "row" }, label, el("span", { class: "sf-ro-kind" }, kind)), cells);
    });

    const table = el(
      "table",
      { class: "sf-ro-table" },
      el("caption", { class: "sf-ro-sr" }, "Configured reward weights by component and objective"),
      el("thead", {}, el("tr", {}, el("th", { class: "sf-ro-corner", scope: "col" }, "Component"), headCells)),
      el("tbody", {}, rows)
    );

    const legend = el(
      "div",
      { class: "sf-ro-legend" },
      el("span", {}, el("i", { class: "sf-ro-dot pos" }), "Positive weight rewards it"),
      el("span", {}, el("i", { class: "sf-ro-dot neg" }), "Negative weight penalises it"),
      el("span", {}, el("i", { class: "sf-ro-dot zero" }), "— Inactive (weight 0)"),
      el("span", {}, el("i", { class: "sf-ro-dot sel" }), selected ? `Highlighted: ${modelName || "selected model"}'s objective` : "No objective recorded for this model")
    );

    const notes = [];
    const sel = objectives.find((o) => o.name === selected);
    if (selected && !sel) {
      notes.push(`This model's objective "${selected}" is not one of the objectives currently defined, so no column is highlighted.`);
    } else if (sel && modelWeights && typeof modelWeights === "object") {
      const diff = terms.filter((t) => Number(modelWeights[t] ?? 0) !== Number(sel.weights?.[t] ?? 0));
      if (diff.length) {
        notes.push(`The weights recorded for this model differ from the current "${selected}" definition in ${diff.map(formatLabel).join(", ")}. The Reward Design section shows what it was trained with.`);
      }
    }
    notes.push("Components count per primitive environment step. Earned rewards and game scores are recorded per game and are shown elsewhere.");

    // collapsed by default (no `open` attribute)
    const descriptions = el(
      "details",
      { class: "sf-ro-desc" },
      el("summary", {}, "Objective descriptions"),
      el(
        "dl",
        { class: "sf-ro-desc-list" },
        // el() flattens only one level of children, so the dt/dd pairs must be flattened here or they render as "[object HTMLElement]"
        objectives.map((o) =>
          el(
            "div",
            { class: "sf-ro-desc-row" + (o.name === selected ? " sel" : "") },
            el("dt", { class: "mono" }, o.name),
            el("dd", {}, o.description || "No description.")
          )
        )
      )
    );

    return el(
      "div",
      {},
      descriptions,
      legend,
      el("div", { class: "sf-ro-scroll", tabindex: "0", role: "region", "aria-label": "Reward objectives comparison table, scrolls horizontally" }, table),
      el("div", { class: "sf-ro-notes" }, notes.map((n) => el("p", {}, n)))
    );
  }
}

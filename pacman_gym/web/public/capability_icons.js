// Shared capability icon mappings, official Lucide 24x24 outline SVG paths, and status colours.
// Single source of truth used by both Discoveries (via ability_icons.mjs) and Skill Library (skills.html).
(function (root) {
  const NS = "http://www.w3.org/2000/svg";

  const STATUS_COLOR = {
    registered_production: "var(--sf-status-prod, #1df098)", // emerald green
    predictive_dev: "var(--sf-status-cyan, #00f0ff)",        // cyan
    human_reference: "var(--sf-status-violet, #c4a5ff)",     // violet
    diagnostic: "var(--sf-status-violet, #c4a5ff)",          // violet
    experimental: "var(--sf-status-amber, #ffb84d)",         // amber
    registered_other: "var(--sf-status-blue, #5b9bff)",      // blue
    accepted_unregistered: "var(--sf-status-blue, #5b9bff)", // blue
    screened: "var(--sf-status-blue, #5b9bff)",              // blue
    rejected: "var(--sf-status-red, #e05263)",               // crimson
    invalid: "var(--sf-status-red, #e05263)",                // crimson
    duplicate: "var(--sf-status-slate, #667091)",            // slate
    imported_unverified: "var(--sf-status-amber, #ffb84d)",  // amber
    unclassified: "var(--sf-status-slate, #667091)",         // slate
  };

  // Official Lucide 24x24 outline SVG geometry (stroke-width 2)
  const LUCIDE_ICONS = {
    "shield-check": [
      ["path", { d: "M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z" }],
      ["path", { d: "m9 12 2 2 4-4" }],
    ],
    "refresh-cw": [
      ["path", { d: "M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8" }],
      ["path", { d: "M21 3v5h-5" }],
      ["path", { d: "M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16" }],
      ["path", { d: "M8 16H3v5" }],
    ],
    footprints: [
      ["path", { d: "M4 16v-2.38C4 11.5 2.97 10.5 3 8c.03-2.72 1.49-6 4.5-6C9.37 2 10 3.8 10 5.5c0 3.11-2 5.66-2 8.68V16a2 2 0 1 1-4 0Z" }],
      ["path", { d: "M20 20v-2.38c0-2.12 1.03-3.12 1-5.62-.03-2.72-1.49-6-4.5-6C14.63 6 14 7.8 14 9.5c0 3.11 2 5.66 2 8.68V20a2 2 0 1 0 4 0Z" }],
      ["path", { d: "M16 17h4" }],
      ["path", { d: "M4 13h4" }],
    ],
    magnet: [
      ["path", { d: "m6 15-4-4 6.75-6.77a7.79 7.79 0 0 1 11 11L13 22l-4-4 6.39-6.36a2.14 2.14 0 0 0-3-3L6 15" }],
      ["path", { d: "m5 8 4 4" }],
      ["path", { d: "m12 15 4 4" }],
    ],
    route: [
      ["circle", { cx: "6", cy: "19", r: "3" }],
      ["path", { d: "M9 19h8.5a3.5 3.5 0 0 0 0-7h-11a3.5 3.5 0 0 1 0-7H15" }],
      ["circle", { cx: "18", cy: "5", r: "3" }],
    ],
    shield: [
      ["path", { d: "M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z" }],
    ],
    timer: [
      ["line", { x1: "10", x2: "14", y1: "2", y2: "2" }],
      ["line", { x1: "12", x2: "15", y1: "14", y2: "11" }],
      ["circle", { cx: "12", cy: "14", r: "8" }],
    ],
    ghost: [
      ["path", { d: "M9 10h.01" }],
      ["path", { d: "M15 10h.01" }],
      ["path", { d: "M12 2a8 8 0 0 0-8 8v12l3-3 2.5 2.5L12 19l2.5 2.5L17 19l3 3V10a8 8 0 0 0-8-8z" }],
    ],
  };

  function svgEl(tag, attrs, children) {
    const n = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v !== null && v !== undefined) n.setAttribute(k, String(v));
    }
    for (const c of children || []) n.appendChild(c);
    return n;
  }

  function statusColor(status) {
    return STATUS_COLOR[status] || "#667091";
  }

  function iconNameFor(entry) {
    const hay = [
      entry && entry.name,
      entry && entry.description,
      entry && entry.objective && entry.objective.name,
      entry && entry.objective && entry.objective.situation,
      entry && entry.objective && entry.objective.metric,
    ]
      .filter(Boolean)
      .join(" ")
      .toLowerCase();

    if (/(abstain_escape|abstain escape|abstain)/.test(hay)) return "footprints";
    if (/(safe_loop|safe loop|looping|loop|orbit)/.test(hay)) return "refresh-cw";
    if (/(safe_pellet|safe pellet|pellet_gain|pellet gain|ra_safe_pellet)/.test(hay)) return "shield-check";
    if (/(lure|bait|magnet|power_pellet|power pellet|pill)/.test(hay)) return "magnet";
    if (/(route|planner|corridor|distant_pellet|nav|path|speedrun)/.test(hay)) return "route";
    if (/(margin|escape|evade|flee|safety|surviv)/.test(hay)) return "shield";
    if (/(duration|timer|timing|horizon|commit|countdown)/.test(hay)) return "timer";
    if (/(ghost|fright|avoid_dangerous|hunt|chase|danger)/.test(hay)) return "ghost";
    if (/(pellet|endgame|cleanup|collect)/.test(hay)) return "shield-check";
    return "shield";
  }

  function createAbilityIcon(entry, opts) {
    const size = (opts && opts.size) || 32;
    const key = iconNameFor(entry);
    const shapes = LUCIDE_ICONS[key] || LUCIDE_ICONS.shield;
    const children = shapes.map(([tag, attrs]) => svgEl(tag, attrs));
    return svgEl(
      "svg",
      {
        viewBox: "0 0 24 24",
        width: size,
        height: size,
        fill: "none",
        stroke: "currentColor",
        "stroke-width": "2",
        "stroke-linecap": "round",
        "stroke-linejoin": "round",
        class: "sf-ability-svg",
        "data-capability-kind": entry && entry.capability_kind,
        "aria-hidden": "true",
      },
      children
    );
  }

  function createIconBadge(entry, opts) {
    const cls = (opts && opts.className) || "sk-ico-sm";
    const size = (opts && opts.size) || 15;
    const box = document.createElement("span");
    box.className = cls;
    const col = statusColor(entry && entry.status);
    box.style.setProperty("--status-border", col);
    box.appendChild(createAbilityIcon(entry, { size }));
    return box;
  }

  root.SkillForgeIcons = {
    STATUS_COLOR,
    LUCIDE_ICONS,
    statusColor,
    iconNameFor,
    createAbilityIcon,
    createIconBadge,
  };
})(globalThis);

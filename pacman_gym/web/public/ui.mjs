// Reusable UI primitives and honest metadata formatters for SkillForge's public-facing pages.

export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = String(v);
    else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2).toLowerCase(), v);
    else if (k === "dataset" && typeof v === "object") {
      for (const [dk, dv] of Object.entries(v)) {
        if (dv !== null && dv !== undefined) node.dataset[dk] = String(dv);
      }
    } else if (v === true) node.setAttribute(k, "");
    else node.setAttribute(k, String(v));
  }
  for (const ch of children.flat()) {
    if (ch === null || ch === undefined || ch === false) continue;
    node.append(ch instanceof Node ? ch : document.createTextNode(String(ch)));
  }
  return node;
}

export function badge(label, tone = "muted", title = "") {
  return el("span", { class: `sf-badge sf-badge-${tone}`, title: title || null }, label);
}

export function kv(key, value, { mono = false, title = "" } = {}) {
  return el(
    "div",
    { class: "sf-kv" },
    el("span", { class: "sf-kv-k" }, key),
    el("span", { class: "sf-kv-v" + (mono ? " mono" : ""), title: title || String(value) }, value)
  );
}

export function emptyState(title, message, actionNode = null) {
  return el(
    "div",
    { class: "sf-empty" },
    el("h2", {}, title),
    el("p", {}, message),
    actionNode
  );
}

export function statusTone(status) {
  switch (status) {
    case "registered_production":
      return "green";
    case "predictive_dev":
    case "experimental":
      return "cyan";
    case "human_reference":
    case "diagnostic":
      return "violet";
    case "registered_other":
    case "accepted_unregistered":
    case "screened":
      return "yellow";
    case "rejected":
    case "invalid":
      return "red";
    case "duplicate":
    case "imported_unverified":
      return "amber";
    default:
      return "muted";
  }
}

export function capabilityTypeLabel(kind) {
  if (kind === "predictive") return "Predictive";
  if (kind === "reactive") return "Reactive";
  return null;
}

// Public display name for a capability set: strips the trailing " · <short hash>" suffix from
// auto-generated names while preserving custom names and never mutating underlying identifiers.
export function capsetDisplayName(set) {
  if (!set) return "";
  const raw = String(set.name || "").trim();
  if (!raw) return String(set.id || "");
  if (set.custom_name === true) return raw;
  const hash = typeof set.manifest_hash === "string" ? set.manifest_hash.trim().toLowerCase() : "";
  const sep = raw.lastIndexOf("·");
  if (sep !== -1) {
    const head = raw.slice(0, sep).trim();
    const tail = raw.slice(sep + 1).trim().toLowerCase();
    const isHashSuffix =
      (hash && tail.length >= 6 && hash.startsWith(tail)) ||
      /^[0-9a-f]{6,64}$/.test(tail) ||
      tail === "?";
    if (head && isHashSuffix) return head;
  }
  return raw;
}

export function sourceCategory(entry) {
  const origin = entry?.origin || "";
  const sclass = entry?.skill_class || "";
  if (entry?.kind === "imported" || sclass === "imported") {
    return { key: "imported", label: "Imported", tone: "amber" };
  }
  if (origin === "human_reference" || origin === "diagnostic" || sclass === "human_reference" || sclass === "diagnostic") {
    return { key: "human", label: "Human-authored", tone: "violet" };
  }
  if (origin === "llm" || origin === "llm_predictive" || origin === "llm_experimental" || sclass === "pure_llm" || sclass === "llm_parameter_optimized") {
    return { key: "llm", label: "LLM-generated", tone: "cyan" };
  }
  if (origin) {
    return { key: origin, label: origin.replace(/_/g, " "), tone: "muted" };
  }
  return { key: "unrecorded", label: "Source unrecorded", tone: "muted" };
}

export function formatDate(iso) {
  if (!iso || typeof iso !== "string") return null;
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso.slice(0, 10);
  return d.toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" });
}

export function formatPct(val) {
  if (typeof val !== "number" || !Number.isFinite(val)) return null;
  return `${(val * 100).toFixed(1)}%`;
}

export function evalSummaryText(entry) {
  const req = entry?.requirements;
  if (req && typeof req.total === "number" && req.total > 0) {
    const pct = Math.round((req.met / req.total) * 100);
    return `${req.met}/${req.total} checks (${pct}%)`;
  }
  if (entry?.has?.evaluation) {
    return entry?.protocol?.mode ? `Evaluated (${entry.protocol.mode})` : "Evaluation recorded";
  }
  return null;
}

export function evalPassRate(entry) {
  const req = entry?.requirements;
  if (req && typeof req.total === "number" && req.total > 0) {
    return req.met / req.total;
  }
  return -1;
}

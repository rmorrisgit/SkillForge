// Shared, responsive top navigation bar for SkillForge's public frontend:
//   SkillForge | Replays · Leaderboard · Discoveries | Workspace
// Mounted on index.html (Replays), leaderboard.html (Leaderboard), and discoveries.html (Discoveries).

const LAB_FLAG_KEY = "skillforge.hasLab.v1";

export const PUBLIC_NAV_ITEMS = [
  { key: "replays", label: "Replays", href: "/?mode=replay" },
  { key: "models", label: "Models", href: "/models.html" },
  { key: "discoveries", label: "Discoveries", href: "/discoveries.html" },
];

export const PUBLIC_ENVIRONMENTS = [
  { id: "pacman", label: "Pac-Man" },
];

export const DEFAULT_ENVIRONMENT_ID = "pacman";

const SVG_NS = "http://www.w3.org/2000/svg";

function createGamepadIcon(size = 14) {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("width", String(size));
  svg.setAttribute("height", String(size));
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "2");
  svg.setAttribute("stroke-linecap", "round");
  svg.setAttribute("stroke-linejoin", "round");
  svg.setAttribute("aria-hidden", "true");
  const shapes = [
    ["line", { x1: "6", x2: "10", y1: "11", y2: "11" }],
    ["line", { x1: "8", x2: "8", y1: "9", y2: "13" }],
    ["line", { x1: "15", x2: "15.01", y1: "12", y2: "12" }],
    ["line", { x1: "18", x2: "18.01", y1: "10", y2: "10" }],
    ["path", { d: "M17.32 5H6.68a4 4 0 0 0-3.978 3.59c-.006.052-.01.101-.017.152C2.604 9.416 2 14.456 2 16a3 3 0 0 0 3 3c1 0 1.5-.5 2-1l1.414-1.414A2 2 0 0 1 9.828 16h4.344a2 2 0 0 1 1.414.586L17 18c.5.5 1 1 2 1a3 3 0 0 0 3-3c0-1.545-.604-6.584-.685-7.258-.007-.05-.011-.1-.017-.151A4 4 0 0 0 17.32 5z" }],
  ];
  for (const [tag, attrs] of shapes) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    svg.appendChild(node);
  }
  return svg;
}

export function createEnvIndicator({ env = DEFAULT_ENVIRONMENT_ID, environments = PUBLIC_ENVIRONMENTS } = {}) {
  const current = environments.find((e) => e.id === env) || environments[0] || { id: "pacman", label: "Pac-Man" };
  const el = document.createElement("span");
  el.className = "sf-env-indicator";
  el.dataset.env = current.id;
  el.dataset.envCount = String(environments.length);
  el.setAttribute("aria-label", `Active environment: ${current.label}`);
  el.title = `Active environment: ${current.label}`;

  const ico = document.createElement("span");
  ico.className = "sf-env-icon";
  ico.setAttribute("aria-hidden", "true");
  ico.appendChild(createGamepadIcon(14));

  const label = document.createElement("span");
  label.className = "sf-env-label";
  label.textContent = current.label;

  el.append(ico, label);
  return el;
}

function syncLabLink(ws) {
  if (!ws) return;
  ws.hidden = true;
  try {
    if (localStorage.getItem(LAB_FLAG_KEY) === "1") ws.hidden = false;
  } catch { /* ignore */ }

  const setLab = (on) => {
    ws.hidden = !on;
    try {
      if (on) localStorage.setItem(LAB_FLAG_KEY, "1");
      else localStorage.removeItem(LAB_FLAG_KEY);
    } catch { /* ignore */ }
  };
  fetch(new URL("/api/state", location.href))
    .then((r) => setLab(r.ok))
    .catch(() => setLab(false));
}

export function mountPublicNav(root, { active = "", env = DEFAULT_ENVIRONMENT_ID, environments = PUBLIC_ENVIRONMENTS } = {}) {
  if (!root) return;
  const isPublic = document.documentElement.dataset.sfPublic === "1";

  // Hydrate server-rendered / static navbar in place so navigation never tears down or flickers the header.
  const existing = root.querySelector("header.sf-topnav");
  if (existing) {
    for (const a of existing.querySelectorAll(".sf-nav-link[data-nav-key]")) {
      const isAct = a.dataset.navKey === active;
      a.classList.toggle("active", isAct);
      if (isAct) a.setAttribute("aria-current", "page");
      else a.removeAttribute("aria-current");
    }
    const themeBtn = existing.querySelector("#sf-theme-toggle");
    if (themeBtn && globalThis.SFTheme?.syncButton) {
      globalThis.SFTheme.syncButton(themeBtn, globalThis.SFTheme.get());
    }
    const ws = existing.querySelector("#to-workspace");
    if (isPublic) {
      try { localStorage.removeItem(LAB_FLAG_KEY); } catch { /* ignore */ }
      if (ws) ws.remove();
      return;
    }
    syncLabLink(ws);
    return;
  }

  const nav = document.createElement("header");
  nav.className = "sf-topnav";
  nav.setAttribute("role", "banner");

  const inner = document.createElement("div");
  inner.className = "sf-topnav-inner";

  const left = document.createElement("div");
  left.className = "sf-topnav-left";

  const brandCluster = document.createElement("div");
  brandCluster.className = "sf-brand-cluster";

  const brand = document.createElement("a");
  brand.id = "brand-splash";
  brand.className = "sf-brand sfv-logo";
  brand.href = "/";
  brand.textContent = "SkillForge";
  brandCluster.appendChild(brand);

  const divider = document.createElement("span");
  divider.className = "sf-brand-divider";
  divider.setAttribute("aria-hidden", "true");
  brandCluster.appendChild(divider);

  brandCluster.appendChild(createEnvIndicator({ env, environments }));
  left.appendChild(brandCluster);

  const links = document.createElement("nav");
  links.className = "sf-nav-links";
  links.setAttribute("aria-label", "Primary");
  for (const item of PUBLIC_NAV_ITEMS) {
    const a = document.createElement("a");
    a.className = "sf-nav-link" + (item.key === active ? " active" : "");
    a.href = item.href;
    a.textContent = item.label;
    a.dataset.navKey = item.key;
    if (item.key === active) a.setAttribute("aria-current", "page");
    links.appendChild(a);
  }
  left.appendChild(links);

  const right = document.createElement("div");
  right.className = "sf-topnav-right";

  if (globalThis.SFTheme?.createToggleButton) {
    right.appendChild(globalThis.SFTheme.createToggleButton({ id: "sf-theme-toggle", className: "sf-theme-btn", size: 16 }));
  }

  // the public-only deployment (lab/server.py --public marks its pages <html data-sf-public="1">) has no Lab: no link, and no probe for one
  if (isPublic) {
    try { localStorage.removeItem(LAB_FLAG_KEY); } catch { /* ignore */ }
    inner.append(left, right);
    nav.appendChild(inner);
    root.replaceChildren(nav);
    return;
  }

  const ws = document.createElement("a");
  ws.id = "to-workspace";
  ws.className = "sf-workspace-btn workspace-link";
  ws.href = "/experiments.html";
  ws.textContent = "Lab";
  ws.hidden = true;
  right.appendChild(ws);

  inner.append(left, right);
  nav.appendChild(inner);
  root.replaceChildren(nav);

  syncLabLink(ws);
}

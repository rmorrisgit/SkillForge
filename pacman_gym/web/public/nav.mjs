// Shared, responsive top navigation bar for SkillForge's public frontend:
//   SkillForge | Replays · Leaderboard · Discoveries | Workspace
// Mounted on index.html (Replays), leaderboard.html (Leaderboard), and discoveries.html (Discoveries).

const LAB_FLAG_KEY = "skillforge.hasLab.v1";

export const PUBLIC_NAV_ITEMS = [
  { key: "replays", label: "Replays", href: "/?mode=replay" },
  { key: "models", label: "Models", href: "/models.html" },
  { key: "discoveries", label: "Discoveries", href: "/discoveries.html" },
];

export function mountPublicNav(root, { active = "" } = {}) {
  if (!root) return;
  const nav = document.createElement("header");
  nav.className = "sf-topnav";
  nav.setAttribute("role", "banner");

  const inner = document.createElement("div");
  inner.className = "sf-topnav-inner";

  const left = document.createElement("div");
  left.className = "sf-topnav-left";

  const brand = document.createElement("a");
  brand.id = "brand-splash";
  brand.className = "sf-brand sfv-logo";
  brand.href = "/";
  brand.textContent = "SkillForge";
  left.appendChild(brand);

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

  const ws = document.createElement("a");
  ws.id = "to-workspace";
  ws.className = "sf-workspace-btn workspace-link";
  ws.href = "/experiments.html";
  ws.textContent = "Lab";
  ws.hidden = true;
  try {
    if (localStorage.getItem(LAB_FLAG_KEY) === "1") ws.hidden = false;
  } catch { /* ignore */ }
  right.appendChild(ws);

  inner.append(left, right);
  nav.appendChild(inner);
  root.replaceChildren(nav);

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

// SkillForge Lab: vocabulary shared by the Skill Library's Libraries category (libraries.js) and the Evaluation page (evaluation.js):
// readable library names, origin / eligibility / status badges, and the links between pages. Nothing here changes what a library or capability is.
// Untrusted text is only inserted with el() / textContent.
"use strict";

const CAP = (() => {
    const PRIMITIVE_ACTIONS = 5;                                 // the five primitive moves; every capability in a set adds one policy action
    const isLlm = (o) => /llm/i.test(o || "");                  // discovered by an LLM (llm, llm_predictive, ...): the origin badge
    // production eligibility, as the libraries decide it: only origin "llm" can enter a production manifest (skills.library.make_manifest);
    // every predictive capability, LLM-discovered (llm_predictive) or not, forms a non-production set (predictive.library.snapshot)
    const isProd = (o, kind) => o === "llm" && kind !== "predictive";
    const short = (h) => (h || "").slice(0, 12);
    const fmtNum = (v, d = 2) => (v === null || v === undefined ? "—" : Number(v).toFixed(d));
    const plural = (n, one, many = one + "s") => `${n} ${n === 1 ? one : many}`;
    const keyOf = (library, sid, version) => `${library}|${sid}@v${version}`;

    // page links: the Skill Library holds libraries, capabilities and capability sets; Evaluation has its own page
    const setUrl = (id) => `/skills.html?tab=sets&set=${encodeURIComponent(id)}`;
    const libUrl = (library) => `/skills.html?tab=libraries&lib=${encodeURIComponent(library)}`;
    const createUrl = (library) => `/skills.html?view=create${library ? `&library=${encodeURIComponent(library)}` : ""}`;
    const trainUrl = (m) => `/experiments.html?manifest=${encodeURIComponent(m.id)}${m.production ? "" : "&allow_non_production=1"}`;
    const entryUrl = (library, sid, version) => `/skills.html?id=${encodeURIComponent(`lib:${library}:${sid}:v${version}`)}`;
    const evalUrl = (library, sid, version) => `/evaluation.html?library=${encodeURIComponent(library)}&ref=${encodeURIComponent(`${sid}@v${version}`)}`;

    // a library's readable name ("Predictive library"); its path under runs/ and its identity stay in the tooltip
    function libName(lib) {
        const seg = String(lib.library).split("/").pop();
        if (lib.imported) return `Imported ${seg}`;
        const s = seg.replace(/[_-]+/g, " ").trim();
        return s ? s.charAt(0).toUpperCase() + s.slice(1) : lib.library;
    }
    const libTitle = (lib) => `runs/${lib.library}\nidentity: ${lib.library_id || "no identity yet (given the first time it registers, snapshots or exports)"}\ncapability type: ${lib.kind}`;

    const badge = (cls, text, title) => el("span", { class: `badge ${cls}`.trim(), title: title || "" }, text);
    const kindBadge = (kind) => el("span", { class: `badge ${kind === "predictive" ? "v-hybrid_multi_step" : "v-standard"}`, title: "capability type of every version in this library" }, kind);
    const originBadge = (o) => badge(isLlm(o) ? "v-hybrid_multi_step" : "", o || "not recorded", isLlm(o) ? "LLM-discovered" : "not discovered by an LLM (hand-written, reference or fixture)");
    // A version's expected eligibility for a production set (isProd). Indicative only: the set is checked again when it is created.
    function eligBadge(v, kind) {
        if (!v.usable) return badge("failed", "not usable yet", "imported and not validated on this machine: it cannot be put in a set yet");
        if (isProd(v.origin, kind)) return badge("done", "production", "LLM-discovered reactive capability: can be part of a production set");
        return badge("stopped", "non-production", kind === "predictive" ? `predictive capability (origin ${v.origin || "not recorded"}): predictive capability sets are always non-production`
            : `origin ${v.origin || "not recorded"}: a set with it is non-production`);
    }
    const verStatusBadge = (v) => (v.usable ? badge("done", "usable") : badge("stopped", "not validated", "imported, not validated on this machine"));
    const setKindBadge = (prod) => badge(`set-kind ${prod ? "done" : "stopped"}`, prod ? "Production set" : "Non-production set",
        prod ? "every version is LLM-discovered" : "Training needs the explicit non-production opt-in to use it");

    const versionsOf = (lib) => lib.skills.flatMap((s) => s.versions.map((v) => ({ skill: s, v })));
    // production / non-production / not-validated counts of a library's versions
    function eligibility(lib) {
        const out = { production: 0, nonProduction: 0, notUsable: 0, total: 0 };
        for (const { v } of versionsOf(lib)) { out.total++; if (!v.usable) out.notUsable++; else if (isProd(v.origin, lib.kind)) out.production++; else out.nonProduction++; }
        return out;
    }

    function msg(host, text, bad) { host.replaceChildren(text ? el("div", { class: `msg ${bad ? "bad" : "ok"}` }, text) : ""); }
    const checkItems = (list) => list.map(([cls, text]) => el("li", { class: cls }, text));

    return { PRIMITIVE_ACTIONS, isLlm, isProd, short, fmtNum, plural, keyOf, setUrl, libUrl, createUrl, trainUrl, entryUrl, evalUrl, libName, libTitle, badge, kindBadge, originBadge, eligBadge,
             verStatusBadge, setKindBadge, versionsOf, eligibility, msg, checkItems };
})();

// Lightweight, zero-dependency, safe DOM Python syntax highlighter for SkillForge capability source code.
// Produces token segments once so both instant rendering and incremental typewriter reveals
// avoid repeated regex parsing and full DOM rebuilds.

const KEYWORDS = new Set([
  "and", "as", "assert", "break", "class", "continue", "def", "del", "elif", "else",
  "except", "False", "finally", "for", "from", "global", "if", "import", "in", "is",
  "lambda", "None", "nonlocal", "not", "or", "pass", "raise", "return", "True",
  "try", "while", "with", "yield",
]);

const BUILTINS = new Set([
  "abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "len", "list",
  "max", "min", "range", "round", "set", "sorted", "str", "sum", "tuple", "zip",
]);

const TOKEN_RE = /(#[^\n]*)|("""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')|\b(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\b|\b([A-Za-z_][A-Za-z0-9_]*)\b/g;

export function tokenizePython(source, helpers = []) {
  const tokens = [];
  if (!source) return tokens;
  const helperSet = new Set(Array.isArray(helpers) ? helpers : []);
  const text = String(source);
  let last = 0;
  let prevIdent = "";

  TOKEN_RE.lastIndex = 0;
  let m;
  while ((m = TOKEN_RE.exec(text)) !== null) {
    if (m.index > last) {
      tokens.push({ cls: null, text: text.slice(last, m.index) });
    }
    const [full, comment, str, num, ident] = m;
    if (comment) {
      tokens.push({ cls: "sf-tok-comment", text: comment });
    } else if (str) {
      tokens.push({ cls: "sf-tok-str", text: str });
    } else if (num) {
      tokens.push({ cls: "sf-tok-num", text: num });
    } else if (ident) {
      let cls = null;
      if (KEYWORDS.has(ident)) cls = "sf-tok-kw";
      else if (prevIdent === "def") cls = "sf-tok-fn";
      else if (ident.startsWith("PARAM_")) cls = "sf-tok-param";
      else if (helperSet.has(ident)) cls = "sf-tok-helper";
      else if (BUILTINS.has(ident)) cls = "sf-tok-builtin";
      tokens.push({ cls, text: ident });
      prevIdent = ident;
    } else {
      tokens.push({ cls: null, text: full });
    }
    if (!ident) prevIdent = "";
    last = m.index + full.length;
  }
  if (last < text.length) {
    tokens.push({ cls: null, text: text.slice(last) });
  }
  return tokens;
}

export function highlightPython(source, helpers = []) {
  const frag = document.createDocumentFragment();
  for (const tok of tokenizePython(source, helpers)) {
    if (tok.cls) {
      const s = document.createElement("span");
      s.className = tok.cls;
      s.textContent = tok.text;
      frag.appendChild(s);
    } else {
      frag.appendChild(document.createTextNode(tok.text));
    }
  }
  return frag;
}

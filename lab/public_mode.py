"""Public-only deployment mode of the SkillForge server (environment variable SKILLFORGE_PUBLIC, or `python -m lab.server --public`).

In this mode the server exposes only the three public pages (Replays at /, Models, Discoveries), the static files they load, and the read-only
GET endpoints they call. Everything else (the Lab pages and scripts, every other API route, every non-GET request) is denied: the default for a
path that is not on the allowlists below is "not found". Nothing here starts, queues or manages a training, evaluation, discovery or replay job.

This module is pure (no server state, no heavy imports) so the rules can be unit-tested directly. lab/server.py applies them.
"""
import os
import re

ENV_VAR = "SKILLFORGE_PUBLIC"
DENIED_MESSAGE = "this endpoint is not available in the public deployment"
_TRUE = {"1", "true", "yes", "on"}


def enabled(environ=None):
    """Whether public-only mode is requested by the environment (SKILLFORGE_PUBLIC = 1, true, yes or on)."""
    env = os.environ if environ is None else environ
    return str(env.get(ENV_VAR, "")).strip().lower() in _TRUE


# ---- API allowlist ----------------------------------------------------------------------------------------------------------------

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_FILE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\.json")
_ENTRY_ID = re.compile(r"[a-z]+:[A-Za-z0-9][A-Za-z0-9._-]*")                       # local:<run>, reference:<run>, imported:<folder>, bundled:<run>
_REPLAY_OWNER = re.compile(r"(?:[a-z]+:)?[A-Za-z0-9][A-Za-z0-9._-]*")              # library replay URLs: an entry id, or a bare imported folder name
_SKILL_READS = {"detail", "source", "code", "evaluation"}                           # the Discoveries page's reads; history, prompt, export ... stay in the Lab


def api_allowed(method, parts):
    """Whether GET /api/<parts...> is one of the public pages' read-only endpoints. `parts` are the decoded path segments after /api/."""
    if method not in ("GET", "HEAD"):
        return False
    n, head = len(parts), (parts[0] if parts else "")
    sub = parts[1] if n > 1 else ""
    if head == "library":
        if n == 1:
            return True                                                              # the model catalogue
        if n == 2:
            return sub == "reward-objectives" or bool(_ENTRY_ID.fullmatch(sub))      # the reward comparison, one model's detail
        if n == 4 and sub == "replay":                                               # a model's recorded replay file
            return bool(_REPLAY_OWNER.fullmatch(parts[2]) and _FILE.fullmatch(parts[3]))
        return False
    if head == "skills":
        return n == 1 or (n == 2 and sub in _SKILL_READS)
    if head == "capsets":
        return n == 1 or (n == 2 and sub == "detail")
    if head == "compare":
        return n == 1
    if head == "games":                                                              # recorded games of a run (listing, one replay file)
        return (n == 2 and bool(_NAME.fullmatch(sub))) or (n == 3 and bool(_NAME.fullmatch(sub) and _FILE.fullmatch(parts[2])))
    if head == "heatmaps":                                                           # the replay page's optional heatmap overlay
        return n == 1 or (n == 3 and bool(_NAME.fullmatch(sub) and _NAME.fullmatch(parts[2])))
    if head == "replay":
        return n == 2 and sub == "rewards"
    return False


# ---- static allowlist -------------------------------------------------------------------------------------------------------------

# Files the three public pages load (pacman_gym/web, plus favicon.svg and heatoverlay.js from lab/static). Nothing else is served: no Lab page or
# script, no developer file (package.json, *_check.mjs, parity.mjs), no directory listing.
_STATIC = re.compile(
    r"/(?:"
    r"|index\.html|models(?:\.html)?|discoveries(?:\.html)?"
    r"|favicon\.svg|heatoverlay\.js"
    r"|(?:viewer|models|discoveries|leaderboard|rewards_card|activity|replay)\.mjs|viewer\.css|pacman_wasm\.js"
    r"|pacman_core(?:_strict)?\.wasm"
    r"|public/[A-Za-z0-9_-]+\.(?:mjs|js|css)"
    r"|vendor/(?:chart\.umd\.min\.js|chart\.js-LICENSE\.md)"
    r"|replays/[A-Za-z0-9][A-Za-z0-9._-]*\.json"
    r")")
_REDIRECTS = {"/leaderboard", "/leaderboard.html"}                                  # old links to the leaderboard: sent on to the public Replays page
HEALTH_PATH = "/healthz"


def static_allowed(path):
    """Whether a request path (no query string) is a public page, a file the public pages load, the old leaderboard link or the health check."""
    if path == HEALTH_PATH or path in _REDIRECTS:
        return True
    if "\\" in path or "//" in path or "%" in path or "\x00" in path:               # the server decodes once before this: a leftover % means double encoding
        return False
    return bool(_STATIC.fullmatch(path))

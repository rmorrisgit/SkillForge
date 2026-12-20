"""Source-level capability classification shared by the runtime and read-only catalogues."""
import re


_KIND_RE = re.compile(r'^CAPABILITY_KIND\s*=\s*["\']predictive["\']\s*(#.*)?$', re.M)


def is_predictive(source):
    """Recognize the predictive language marker without compiling or executing the source."""
    return isinstance(source, str) and bool(_KIND_RE.search(source.replace("\r\n", "\n")))


def source_kind(source):
    return "predictive" if is_predictive(source) else "reactive"

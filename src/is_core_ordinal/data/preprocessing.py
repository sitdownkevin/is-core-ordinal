"""Normalize article titles and extracted full texts."""

import html
import re

REFS = re.compile(
    r"(?im)^[ \t]*(?:#{1,6}[ \t]*)?(?:\**)(?:(?:appendix [a-z]|\d+[.]?)[ \t]+)?(?:references?(?: cited)?|bibliography|literature cited|works cited)[. :*\t]*$"
)
RESUME = re.compile(
    r"(?im)^[ \t]*(?:#{1,6}[ \t]*)?(?:appendi[xc]|online supplement|supplementary material|electronic companion|about the authors?)[^\n]{0,160}$"
)


def clean(t):
    t = re.sub(r"!\[[^\]]*\]\([^\n]*?\)|https?://\S+|[\w.-]+@[\w.-]+", " ", t)
    t = re.sub(r"</?(?:[a-zA-Z][\w:.\-]*)(?:\s[^<>\n]*)?/?>", " ", t)
    t = re.sub(
        r"(?im)^(?:This article was downloaded|Downloaded from|This content downloaded|Terms and Conditions|All use subject to|To cite this article|Publisher:|Stable URL:|Author\(s\):|[0-9.]+ On:).*$",
        "",
        t,
    )
    return re.sub(r"\n\s*\n+", "\n\n", re.sub("[ \t]+", " ", html.unescape(t))).strip()


def prepare(title, raw):
    s = raw.replace("\r", "")
    if not s.strip() or s.lstrip().startswith("ABSTRACT ONLY"):
        raise ValueError("Full text required")
    out = []
    pos = 0
    for h in REFS.finditer(s):
        if h.start() < pos or h.start() < 0.2 * len(s):
            continue
        end = RESUME.search(s, h.end())
        out.append(s[pos : h.start()])
        pos = end.start() if end else len(s)
    out.append(s[pos:])
    body = clean("\n".join(out))
    if not body:
        raise ValueError("Missing body after cleaning")
    return "# " + clean(title) + "\n\n" + body

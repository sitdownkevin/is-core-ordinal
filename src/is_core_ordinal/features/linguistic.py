"""Linguistic cues, numbered propositions, and full-text word preprocessing."""

import re

import numpy as np

DIMS = ("te", "ta")
PATTERNS = {
    "replication": r"\b(?:replicat\w*|cross[- ]validat\w*|reexamin\w*|re-examin\w*|previously (?:tested|demonstrated|established)|consistent with prior)\b",
    "prior_theory": r"\b(?:prior theor\w*|not (?:been )?(?:empirically )?(?:tested|examined)|empirical (?:test|evidence|validation)|little empirical)\b",
    "mechanism": r"\b(?:mediat\w*|moderat\w*|intervening|boundary conditions?|indirect effect)\b",
    "relation": r"\b(?:unexplored|underexplored|has yet to|first (?:study|to |empirical)|no (?:prior|previous)|new (?:process|relationship|link)|not been investigated|little is known)\b",
    "construct": r"\b(?:reconceptuali\w*|nomolog\w*|new construct|new concept|we (?:define|conceptualize|introduce|develop|propose)|construct development|theory building)\b",
    "contribution": r"\b(?:contribut\w*|theoretical implications?|extend\w* (?:the|prior|our)|theoretical advancement)\b",
    "method": r"\b(?:novel (?:method|algorithm|approach)|new (?:data|context|algorithm|method)|machine learning|data set|dataset)\b",
    "induction": r"\b(?:inductive|grounded theory|interpretive|qualitative|ethnograph\w*|case stud\w*|exploratory|interviews?)\b",
    "findings": r"\b(?:studies (?:have )?(?:shown|found|demonstrated)|previous findings|past findings|prior (?:evidence|research)|earlier work)\b",
    "rationale": r"\b(?:because|therefore|consequently|hence|reasoning|argue|explain\w*|mechanism\w*|due to|leads? to)\b",
    "model": r"\b(?:existing model|prior model|based on (?:the )?model|framework of|adopt\w* (?:the )?(?:model|framework)|technology acceptance model)\b",
    "theory": r"\b(?:theor(?:y|ies|etical)|perspective|theorize|theorise|theorizing|resource.based view)\b",
    "derivation": r"\b(?:drawing (?:on|from)|grounded in|building on|according to|based on|rooted in|guided by|derived from|following the)\b",
    "hypothesis": r"\b(?:hypothes(?:is|es|iz\w*|is\w*)|proposition\s*\d|h\s?[1-9]\d?[a-d]?\b|we (?:predict|expect|posit))",
    "results": r"\b(?:results show|coefficients?|statistically significant|supported|regression|p\s*[<=>]|robustness)\b",
}
REGEX = {name: re.compile(expr, re.I) for name, expr in PATTERNS.items()}
GROUPS = {
    "te": (
        "replication",
        "prior_theory",
        "mechanism",
        "relation",
        "construct",
        "contribution",
        "method",
    ),
    "ta": ("induction", "findings", "rationale", "model", "theory", "derivation", "hypothesis"),
}


def spans(text):
    # Use source offsets even for PDFs with no paragraph breaks.
    rows = []
    for match in re.finditer(r"[^\n]{1,800}(?:\s|$)|[^\n]{800}", text):
        raw = match.group().rstrip()
        if len(raw) < 60 or re.search(
            r"(?i)ISSN|doi:|downloaded from|copyright|all rights reserved|mis quarterly vol|information systems research vol",
            raw,
        ):
            continue
        counts = {k: len(pattern.findall(raw)) for k, pattern in REGEX.items()}
        rows.append((match.start(), raw, counts))
    return rows


def analyze(text):
    rows = spans(text)
    if not rows:
        rows = [(0, text[:800], {k: 0 for k in REGEX})]
    totals = {k: sum(row[2][k] for row in rows) for k in REGEX}
    stats = [np.log1p(totals[k] * 1e4 / max(len(text), 1)) for k in REGEX]
    # Link each hypothesis to evidence preceding it rather than its test results.
    hypotheses = []
    for i, (start, sentence, counts) in enumerate(rows):
        if not counts["hypothesis"] or counts["results"]:
            continue
        context = rows[max(0, i - 2) : i + 1]
        hypotheses.append([int(any(r[2][k] for r in context)) for k in GROUPS["ta"]])
    stats.extend(np.mean(hypotheses, axis=0).tolist() if hypotheses else [0.0] * len(GROUPS["ta"]))
    stats.append(np.log1p(len(hypotheses)))
    result = {"stats": stats}
    for d in DIMS:
        selected = {}
        for topic in GROUPS[d]:

            def strength(row, topic=topic, d=d):
                start, _, counts = row
                specific = counts[topic] * 3 + sum(min(counts[k], 1) for k in GROUPS[d])
                if d == "ta":
                    specific += 2 * bool(counts["hypothesis"])
                return specific - 2 * counts["results"] - start / len(text)

            choices = sorted((r for r in rows if r[2][topic]), key=strength, reverse=True)
            for start, raw, _ in choices[:2]:
                selected.setdefault(start, dict(start=start, text=raw, cues=[]))["cues"].append(
                    topic
                )
        result[d] = list(selected.values())
    return result


def excerpt(text, evidence, dim, budget=3500):
    header = text[: min(600, budget // 3)]
    blocks = [header]
    remaining = budget - len(header)
    for span in evidence[dim]:
        if remaining < 80:
            break
        size = min(remaining - 1, 500)
        raw = span["text"]
        if raw in header:
            continue
        hit = REGEX[span["cues"][0]].search(raw)
        begin = max(0, min(len(raw) - size, (hit.start() if hit else 0) - size // 3))
        blocks.append(raw[begin : begin + size])
        remaining -= len(blocks[-1]) + 1
    return "\n".join(blocks)


STATEMENT = re.compile(
    r"(?im)^[ \t#>*_-]*(hypothesis|proposition|h|p)[ \t]*(\d{1,2}[a-z]?)\b"
    r"(?:[ \t]*\([hp]\s*\d+[a-z]?\))?[ \t*]*(?:[.:)\-–—]+[ \t]*|\n)"
)
SOURCES = ("speculation", "findings", "rationale", "model", "theory", "unknown")


def hypotheses(text):
    """Preserve verbatim offsets for each identifiable prediction and its preceding argument."""
    seen = set()
    output = []
    for match in STATEMENT.finditer(text):
        name = (match[1][0] + match[2]).upper()
        if name in seen:
            continue
        start = match.start()
        line = text[match.end() : match.end() + 500].lstrip().split("\n", 1)[0]
        if len(line) < 25 or re.match(
            r"(?i)(?:is |was |not )?(?:rejected|supported|confirmed)\b", line
        ):
            continue
        end = text.index(line, match.end()) + len(line)
        before = text[max(0, start - 1500) : start].rstrip()
        previous = max(before.find("\n"), before.find(". ")) if len(before) == 1500 else -1
        if 0 <= previous < 450:
            before = before[previous + 1 :].lstrip()
        before = before[-1200:].strip()
        seen.add(name)
        output.append(
            dict(
                name=name,
                start=start,
                quote=text[start:end],
                basis=before,
                basis_start=text.rfind(before, 0, start) if before else None,
            )
        )
    return output


def clean(text):
    body = re.split(
        r"(?im)^\s*(?:#+\s*)?(?:References|Acknowledgments|Bibliography)\s*$", text, maxsplit=1
    )[0]
    body = re.sub(r"(?i)(information systems research|mis quarterly|[a-z\.-]+@[\w\.-]+)", " ", body)
    return re.sub(r"\d+", " ", body)

"""Extract passages for contextual representations."""

import re

from .linguistic import REGEX, hypotheses

HEADING = re.compile(r"(?im)^#{1,5}[ \t]+([^\n]{1,180})$")
INTRO = re.compile(r"(?im)^(?:#+[ \t]*)?(?:[1i][.)]?[ \t]+)?introduction\b")
END = re.compile(
    r"(?im)^(?:#+[ \t]*)?(?:references|bibliography|about the authors|acknowledg[e]?ments|appendix\b.*)[ \t]*$"
)
SKIP = re.compile(
    r"(?i)jstor|downloaded from|all rights reserved|copyright|doi:|issn|published by:|\bvol\. |accepted for publication|editor was|associate editor"
)
GAP = re.compile(
    r"(?i)\b(?:little|few|lack of|unclear|limited|gap|first|yet to|remains? unknown|has not|have not|no (?:prior|previous)|unexplored|overlooked|unexamined)\b"
)
PRIOR = re.compile(
    r"(?i)\b(?:prior|existing|previous|earlier|past|extant) (?:work|research|studies|literature|theor\w*|models?)\b|\b(?:documented|established|validated|demonstrated|confirmed|revisit\w*)\b"
)
CLAIM = re.compile(
    r"(?i)\b(?:we|this (?:paper|study|research)|our (?:work|study|research|model|findings)) (?:also |further |explicitly )?(?:propos|extend|introduc|argu|develop|examin|explor|investigat|demonstrat|address|show|offer|provid|contribut|test|present)\w*"
)
CITATION = re.compile(r"\b(?:19|20)\d{2}[a-z]?\b|\[\d+")
DISCUSSION = re.compile(
    r"(?i)discussion|implications? for (?:theory|research)|theoretical (?:implications?|contribution)|conclusions?|contributions? to"
)
THEORY = re.compile(
    r"(?i)theor|conceptual|hypothes|proposition|research model|framework|literature|background"
)
METHOD = re.compile(
    r"(?i)^(?:[\d.]+\s*)?(?:research method|method|data |analysis and results|empirical results|results\b|experiment \d|research design)"
)
FRONT_MATTER = re.compile(
    r"(?i)article may be used only|publisher does not warrant|informs is the largest|"
    r"terms and conditions of use|systematic downloading|merchantability|"
    r"publication details, including|please scroll down for article|https?://|dx\.doi\.org|"
    r"^\s*(?:key\s*words?|history|received|funding|supplemental material|editorial history)\s*[:.]|"
    r"@[\w.-]+|(?:college|school|department) of .{0,80}university.{0,65}$"
)


def candidates(text, version):
    """Rank passages within their section, including unheaded PDF abstracts."""
    intro = INTRO.search(text, 0, min(len(text), 16000))
    intro_start = intro.start() if intro else 0
    end = END.search(text, max(len(text) // 3, intro_start))
    stop = end.start() if end else len(text)
    headings = list(HEADING.finditer(text, 0, stop))
    intro_end = next(
        (h.start() for h in headings if h.start() > intro_start + 1000),
        min(stop, intro_start + 7000),
    )
    method = next(
        (h.start() for h in headings if h.start() >= intro_end and METHOD.search(h[1])),
        int(0.60 * stop),
    )
    index = 0
    title = ""
    for match in re.finditer(r"[^\n]+", text[:stop]):
        start, line = match.start(), match[0].rstrip()
        if len(line) < 85 or line.startswith(("#", "|")) or SKIP.search(line):
            continue
        if version == 2 and start < (intro_start or 6000) and FRONT_MATTER.search(line):
            continue
        while index < len(headings) and headings[index].start() <= start:
            title = headings[index][1]
            index += 1
        # Break long, unwrapped PDF paragraphs into sentence-aligned blocks.
        while line:
            length = min(len(line), 1450)
            if len(line) > length:
                cut = line.rfind(". ", 650, length)
                if cut > 0:
                    length = cut + 2
            block = line[:length]
            if len(block) >= 70:
                tags = {name for name, pattern in REGEX.items() if pattern.search(block)}
                intro_body = intro_start <= start < intro_end
                late = start >= method
                discussion = bool(DISCUSSION.search(title))
                prior = bool(PRIOR.search(block))
                cites = bool(CITATION.search(block))
                claim = bool(CLAIM.search(block))
                gap = bool(GAP.search(block))
                scores = {}
                if start < intro_start and len(block) >= 200:
                    scores["abstract"] = (
                        3 * ("abstract" in title.lower()) + 2 * claim + len(block) / 1450
                    )
                if intro_body:
                    scores["intro"] = 3 * claim + 2 * gap + prior + ("contribution" in tags)
                if not late or discussion:
                    if prior or "replication" in tags or "prior_theory" in tags:
                        scores["prior"] = (
                            4 * ("replication" in tags)
                            + 3 * ("prior_theory" in tags)
                            + 2 * prior
                            + cites
                            + gap
                        )
                    if gap or "relation" in tags:
                        scores["gap"] = 3 * ("relation" in tags) + 2 * prior + claim + intro_body
                    if "construct" in tags or "mechanism" in tags:
                        scores["novel"] = 2 * claim + prior + 2 * ("construct" in tags) + discussion
                if discussion or (late and "contribution" in tags):
                    scores["contribution"] = (
                        3 * ("contribution" in tags)
                        + 2 * claim
                        + discussion
                        + prior
                        + ("theory" in tags)
                    )
                if not late and "results" not in tags:
                    theory = "theory" in tags
                    derive = "derivation" in tags
                    prediction = "hypothesis" in tags
                    if theory or derive or "model" in tags or THEORY.search(title):
                        scores["theory"] = (
                            3 * theory + 2 * derive + cites + prediction + ("model" in tags)
                        )
                    if prediction or "induction" in tags or "rationale" in tags:
                        scores["prediction"] = (
                            3 * prediction + 2 * theory + 2 * cites + derive + ("induction" in tags)
                        )
                yield start, len(block), scores
            start += length
            line = line[length:]


def passages(text, dim, budget=12000, *, version=1):
    """Return verbatim offsets. Each topic gets a turn before any is repeated."""
    if version not in (1, 2):
        raise ValueError(f"Unknown passage extraction version {version}")
    groups = {}
    for start, size, scores in candidates(text, version):
        for name, weight in scores.items():
            groups.setdefault(name, []).append((weight, start, size))
    if dim == "te":
        priorities = ["abstract", "contribution", "prior", "gap", "intro", "novel"]
    elif dim == "ta":
        priorities = ["abstract", "basis", "theory", "prediction", "basis", "intro"]
        for item in hypotheses(text):
            start = item["basis_start"]
            if start is None:
                continue
            length = item["start"] + len(item["quote"]) - start
            weight = 2 * bool(REGEX["theory"].search(item["basis"])) + bool(
                CITATION.search(item["basis"])
            )
            groups.setdefault("basis", []).append((weight, start, length))
    else:
        raise ValueError(dim)
    for options in groups.values():
        options.sort(key=lambda r: (r[0], -r[1]))
    passage_rows = []
    remaining = budget
    while remaining > 100:
        count = len(passage_rows)
        for name in priorities:
            options = groups.get(name)
            while options and remaining > 100:
                _, start, size = options.pop()
                size = min(size, remaining - 1)
                if any(
                    start < s["start"] + len(s["text"]) and s["start"] < start + size
                    for s in passage_rows
                ):
                    continue
                passage_rows.append(dict(start=start, text=text[start : start + size], topic=name))
                remaining -= size + 1
                break
        if count == len(passage_rows):
            break
    if not passage_rows:
        return [dict(start=0, text=text[:budget], topic="body")]
    return sorted(passage_rows, key=lambda s: s["start"])

"""Identify antecedents and represent the article's account of prior theory."""

import re

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from .linguistic import REGEX, hypotheses
from .passages import CLAIM, END, FRONT_MATTER, GAP, INTRO, PRIOR, SKIP

SPLIT = re.compile(
    r"(?<!e\.g\.)(?<!i\.e\.)(?<!c\.f\.)(?<!et al\.)(?<=[.?!])\s+(?=[A-Z][a-zA-Z]{1,})"
)
AFFILIATION = re.compile(
    r"(?i)university of|university,|school of (?:management|business)|department of|"
    r"information systems research[ ,]+\d+\(|^\w+,.*\((?:19|20)\d\d\) [A-Z]"
)
SOURCE = re.compile(r"\((?:[^()\n]{0,100})\b(?:19|20)\d\d[a-z]?\b|\[\d+\]|\bet al\.")
REPORT = re.compile(
    r"(?i)\b(?:show(?:s|n|ed)?|provid(?:ed|es)|report(?:ed|s)|studied|concluded|observed|demonstrated|examined|investigated|evidence|tested|found|documented)\b"
)
PAST = re.compile(
    r"(?i)\b(?:found|confirmed|demonstrated|identified|concluded|established|observed|documented|revealed|showed|have shown|have linked|have been shown)\b"
)
IDEA = re.compile(
    r"(?i)\b(?:argued|argue|propose[ds]?|suggest(?:ed|s)|predict(?:ed|s)|expect(?:ed|s)|hypothesi[sz](?:ed|es)|proposition|posited|theori[sz](?:ed|es)|model|framework|predict(?:ion|s))\b"
)
DIFFERENCE = re.compile(
    r"(?i)\b(?:in contrast|unlike|beyond|differ(?:s)? from|extend(?:s)?|expands?|advance(?:s)?|reconcil\w+|build(?:ing|s)? on|first to|first study|contribut(?:e|ion|es|ions)|revisits?|complement(?:s)?)\b"
)
THIS = re.compile(r"(?i)\b(?:we|our|this (?:paper|study|article|work|research))\b")
IGNORE = re.compile(
    r"(?i)\b(?:n\.s\.|control variable|standard error|table \d+|appendix|respondents|coefficient|interviewees|full list|robustness checks|questionnaire|sample size|paper is organized|Cronbach|square root)\b"
)
STOP = sorted(
    ENGLISH_STOP_WORDS
    | set(
        "research study studies contribution article paper effect effects results findings hypothesis hypotheses prior work examined investigate analysis previous approach relationship relationships impact impacts literature data model author authors new earlier test propose proposed".split()
    )
)


def extract(text):
    intro = INTRO.search(text, 0, 16000)
    end = END.search(text, len(text) // 3)
    limit = end.start() if end else len(text)
    title = text.split("\n", 1)[0].lstrip("# ").strip()[:300]
    header = []
    opening = []
    sentences = []
    categories = []
    for m in re.finditer(r"[^\n]+", text[:limit]):
        start = m.start()
        line = m[0].strip()
        if len(line) < 70 or line.startswith(("#", "|")) or SKIP.search(line):
            continue
        if start < (intro.start() if intro else 5000):
            if FRONT_MATTER.search(line) or AFFILIATION.search(line):
                continue
            if len(line) >= 270 or (header and len(line) >= 140):
                header.append(line)
            if intro:
                continue
        if len(opening) < 16 and not AFFILIATION.search(line):
            opening.append(line)
        for phrase in SPLIT.split(line):
            if len(phrase) < 55 or len(phrase) > 740 or IGNORE.search(phrase):
                continue
            cited = bool(SOURCE.search(phrase))
            prior = bool(PRIOR.search(phrase))
            past = bool(PAST.search(phrase))
            idea = bool(IDEA.search(phrase))
            own = bool(THIS.search(phrase))
            claim = bool(CLAIM.search(phrase))
            diff = bool(DIFFERENCE.search(phrase))
            gap = bool(GAP.search(phrase))
            direct = bool(
                REGEX["replication"].search(phrase) or REGEX["prior_theory"].search(phrase)
            )
            concept = bool(REGEX["construct"].search(phrase) or REGEX["relation"].search(phrase))
            if not (cited or prior or claim or diff or gap or direct or concept):
                continue
            reported = bool(REPORT.search(phrase))
            prior_weight = (
                (
                    past
                    + 0.8 * idea
                    + prior
                    + 0.6 * cited
                    + 0.5 * direct
                    + 0.7 * reported
                    - 1.4 * own
                )
                if (prior or cited)
                else 0
            )
            own_weight = (
                (0.9 * diff + 0.7 * own + 0.65 * claim + 0.6 * concept + 0.4 * gap + 0.5 * direct)
                if (diff or own or concept or gap)
                else 0
            )
            if max(prior_weight, own_weight) <= 0:
                continue
            pos = text.index(phrase, start, m.end())
            sentences.append((pos, phrase))
            categories.append(
                [prior_weight, own_weight, past, idea, diff, gap, direct, concept, cited, own]
            )
    abstract = " ".join(header)[:2450]
    claims = [p["quote"] for p in hypotheses(text)[:5]]
    result = dict(
        title=title,
        abstract=abstract,
        opening=" ".join(opening)[:1700],
        hypotheses=claims,
        antecedents=[],
        difference=[],
    )
    if not sentences:
        return result
    queries = [title, abstract or result["opening"], " ".join(claims)]
    vocab = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        stop_words=STOP,
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z-]{1,}\b",
    )
    vectors = vocab.fit_transform(queries + [s for _, s in sentences])
    vectors_q = vectors[:3]
    vectors_s = vectors[3:]
    sim = (vectors_s @ vectors_q.T).toarray()
    topical = sim @ np.array([1.0, 1.2, 0.9])
    table = np.array(categories)
    used = set()
    for j, key in [(0, "antecedents"), (1, "difference")]:
        strength = table[:, j]
        rank = strength * (0.25 + topical) + topical
        duplicate = np.zeros(len(sentences))
        for _ in range(5):
            qualified = (strength > 0) & (duplicate < 0.68)
            for idx in used:
                qualified[idx] = False
            if not qualified.any():
                break
            idx = int(np.where(qualified, rank - 0.65 * duplicate, -np.inf).argmax())
            used.add(idx)
            pos, phrase = sentences[idx]
            result[key].append(
                dict(
                    start=pos,
                    text=phrase,
                    score=rank[idx],
                    sim=sim[idx].tolist(),
                    flags=table[idx].tolist(),
                )
            )
            corr = (vectors_s @ vectors_s[idx : idx + 1].T).toarray().ravel()
            duplicate = np.maximum(duplicate, corr)
    return result


HISTORY = """Compare the focal variables X and Y with the closest predecessor described in
the excerpts. What evidence for X -> Y would have been available to a researcher BEFORE this study?
Use the description of prior work in the text, disregarding the current study's own results.
A. A prior empirical result already established essentially this relationship.
B. The same effect had been tested with mixed results or under different conditions.
C. Prior authors had specified this link but its empirical status was unknown.
D. Established models from another domain already included this specific link.
E. Past work addressed X -> Y. This study adds a new contingency or intervening mechanism.
F. Related phenomena had been studied but this particular link was not previously proposed.
G. The study uncovers a previously unexamined process or explores a new problem.
H. At least one central construct is being created or fundamentally redefined for the first time here.
I. The excerpts do not establish the prior status of the central claim."""


def history_prompt(item):
    parts = [item["title"], item["abstract"] or item["opening"]]
    hypotheses = "\n".join(p[:240] for p in item["hypotheses"][:4])
    if hypotheses:
        parts.append("Propositions in the paper:\n" + hypotheses)
    quotes = "\n".join(s["text"] for s in item["antecedents"][:5])
    parts.append("Passages mentioning prior work:\n" + quotes)
    return "\n\n".join(parts + [HISTORY])


class PriorEncoder:
    def __init__(self, path):
        from .quantized import Scorer

        self.model = Scorer(path)

    def __call__(self, text):
        logits = self.model(history_prompt(extract(text)))
        vectors = self.model.vectors()
        return {"prior_logits": logits, **{f"prior{i}": vectors[i] for i in (1, 3, 4)}}

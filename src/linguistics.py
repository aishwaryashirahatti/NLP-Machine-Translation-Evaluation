"""POS tagging and syntactic parsing of the ENGLISH source sentences.

Primary:  spaCy (en_core_web_sm) -> universal POS tags + dependency parse.
Fallback: NLTK perceptron tagger + a regular-expression chunk parser
          (a *shallow* parse). The result says which one was used, so the
          report never claims a full parse when only chunking ran.

Besides display, we derive complexity features (length, parse depth, number of
clauses) that evaluation.py/analysis.py use to ask: "does translation quality
drop on syntactically harder sentences, and for which system?"
"""
from collections import Counter
from typing import Dict, List

import nltk

from src.preprocessing import tokenize

_CLAUSE_DEPS = {"ccomp", "xcomp", "advcl", "relcl", "acl", "csubj", "conj", "parataxis"}


def _ensure_nltk() -> None:
    for resource, path in [("averaged_perceptron_tagger_eng", "taggers/averaged_perceptron_tagger_eng"),
                           ("universal_tagset", "taggers/universal_tagset")]:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(resource, quiet=True)


class SourceAnalyzer:
    """Analyse English sentences. Create once and reuse (loading spaCy is slow)."""

    def __init__(self, prefer_spacy: bool = True):
        self.nlp = None
        if prefer_spacy:
            try:
                import spacy
                self.nlp = spacy.load("en_core_web_sm")
            except Exception:  # package or model not installed
                self.nlp = None
        if self.nlp is None:
            _ensure_nltk()
            self._chunker = nltk.RegexpParser(r"""
                NP: {<DET>?<ADJ>*<NOUN|PROPN|PRON>+}
                VP: {<VERB|AUX>+<PART|ADV>*}
                PP: {<ADP><NP>}
            """)
        self.parser_name = "spaCy dependency parser" if self.nlp else "NLTK regex chunk parser (shallow)"

    # ------------------------------------------------------------------
    def analyze(self, text: str) -> Dict:
        return self._analyze_spacy(text) if self.nlp else self._analyze_nltk(text)

    def _analyze_spacy(self, text: str) -> Dict:
        doc = self.nlp(text)
        pos = [(t.text, t.pos_) for t in doc]
        deps = [{"token": t.text, "pos": t.pos_, "dep": t.dep_, "head": t.head.text}
                for t in doc]

        def depth(tok) -> int:
            d = 0
            while tok.head.i != tok.i:  # compare indices: spaCy makes new Token objects each time
                tok = tok.head
                d += 1
            return d

        max_depth = max((depth(t) for t in doc), default=0)
        clauses = 1 + sum(1 for t in doc if t.dep_ in _CLAUSE_DEPS)
        return self._pack(pos, deps, max_depth, clauses, [e.text for e in doc.noun_chunks])

    def _analyze_nltk(self, text: str) -> Dict:
        tokens = tokenize(text)
        tagged = nltk.pos_tag(tokens, tagset="universal")
        tree = self._chunker.parse(tagged)
        chunks = [" ".join(w for w, _ in st.leaves()) for st in tree.subtrees()
                  if st.label() == "NP"]
        deps = [{"token": w, "pos": p, "dep": "-", "head": "-"} for w, p in tagged]
        clauses = max(1, sum(1 for _, p in tagged if p == "VERB"))  # rough: one clause per verb
        return self._pack(tagged, deps, tree.height(), clauses, chunks)

    def _pack(self, pos, deps, depth, clauses, noun_phrases) -> Dict:
        return {
            "parser": self.parser_name,
            "tokens": [w for w, _ in pos],
            "pos_tags": pos,
            "parse": deps,
            "noun_phrases": noun_phrases,
            "n_tokens": len(pos),
            "parse_depth": depth,
            "n_clauses": clauses,
        }

    # ------------------------------------------------------------------
    @staticmethod
    def pos_distribution(analyses: List[Dict]) -> Dict[str, int]:
        counts = Counter()
        for a in analyses:
            counts.update(tag for _, tag in a["pos_tags"] if tag != "PUNCT")
        return dict(counts.most_common())

    @staticmethod
    def length_bucket(n_tokens: int) -> str:
        if n_tokens <= 8:
            return "short (<=8)"
        if n_tokens <= 15:
            return "medium (9-15)"
        return "long (>15)"

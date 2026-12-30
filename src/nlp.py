import difflib
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Ensure required NLTK corpora are available
for _corpus in ("wordnet", "stopwords", "omw-1.4"):
    try:
        nltk.data.find(f"corpora/{_corpus}")
    except LookupError:
        nltk.download(_corpus, quiet=True)

_LEMMATIZER = WordNetLemmatizer()
_STOP_WORDS = set(stopwords.words("english"))

HR_SYNONYMS: Dict[str, List[str]] = {
    "pto": ["paid", "time", "off", "vacation", "holiday"],
    "fmla": ["family", "medical", "leave", "act"],
    "hr": ["human", "resources", "personnel"],
    "eoe": ["equal", "employment", "opportunity", "discrimination"],
    "cobra": ["health", "insurance", "continuation", "benefit"],
    "sick": ["illness", "medical", "health", "diagnosis", "preventive"],
    "bereavement": ["funeral", "death", "family", "leave"],
    "pay": ["salary", "wage", "compensation", "review"],
    "attire": ["dress", "code", "grooming", "appearance"],
    "grooming": ["dress", "code", "attire", "appearance"],
}

_TOPIC_PATTERNS: Dict[str, re.Pattern] = {
    "sick_leave": re.compile(r"\b(sick\s+leave|illness|preventive\s+care|medical\s+appointment)\b", re.I),
    "vacation_pto": re.compile(r"\b(vacation|pto|paid\s+time\s+off|holiday|accru(?:e|al))\b", re.I),
    "harassment": re.compile(r"\b(harassment|discrimination|retaliation|reprisal)\b", re.I),
    "jury_duty": re.compile(r"\b(jury\s+duty|witness\s+subpoena|court\s+schedule)\b", re.I),
    "personnel_files": re.compile(r"\b(personnel\s+file|employment\s+record|confidential)\b", re.I),
    "compensation": re.compile(r"\b(salary|wage|compensation|overtime|pay\s+period)\b", re.I),
    "attendance": re.compile(r"\b(attendance|tardiness|absent|absence)\b", re.I),
    "dress_code": re.compile(r"\b(dress\s+code|grooming|attire|appearance)\b", re.I),
}

_DURATION_PATTERN = re.compile(
    r"\b(\d+\s+(?:calendar\s+|business\s+|working\s+)?(?:day|week|month|year|hour)s?)\b",
    re.I,
)
_SECTION_HEADING_PATTERN = re.compile(
    r"(?m)^(?=(?:[A-Z]\.|[IVX]+\.|\d+\.)\s+[A-Z][^\n]{2,80}$)"
)

_GREETING_PATTERN = re.compile(
    r"^\s*(?:hi|hello|hey|good\s+(?:morning|afternoon|evening)|thanks|thank\s+you|bye|goodbye|ok|okay)[!.\s]*$",
    re.I,
)
_COMPARATIVE_PATTERN = re.compile(
    r"\b(compare|comparison|difference|differences|versus|vs\.?|between|both)\b",
    re.I,
)


_COMMON_TYPOS: Dict[str, str] = {
    "adn": "and",
    "teh": "the",
    "reak": "rest",
    "brake": "break",
    "brakes": "breaks",
    "brks": "breaks",
    "brk": "break",
    "meels": "meals",
    "meel": "meal",
    "groming": "grooming",
    "dres": "dress",
    "benifits": "benefits",
    "harrassment": "harassment",
    "vaccation": "vacation",
    "salaray": "salary",
    "employe": "employee",
    "supervisr": "supervisor",
    "polcy": "policy",
    "leav": "leave",
}

_DOMAIN_VOCAB: set[str] = {
    "and", "or", "the", "what", "are", "is", "for", "with", "how", "when", "who",
    "meal", "meals", "rest", "break", "breaks", "period", "periods", "lunch",
    "sick", "leave", "paid", "time", "off", "pto", "vacation", "holiday", "holidays",
    "harassment", "discrimination", "retaliation", "policy", "policies", "handbook",
    "employee", "employees", "supervisor", "supervisors", "manager", "management",
    "salary", "wage", "compensation", "review", "reviews", "overtime", "attendance",
    "tardiness", "personnel", "file", "files", "dress", "code", "grooming", "attire",
    "jury", "duty", "witness", "subpoena", "bereavement", "military", "family",
    "medical", "pregnancy", "disability", "benefits", "insurance", "confidential",
    "disciplinary", "termination", "hours", "work", "workday", "workweek",
}


def correct_query_typos(query: str, extra_vocab: Optional[Iterable[str]] = None) -> str:
    """Apply lightweight domain spell/typo correction to user queries."""
    vocab = _DOMAIN_VOCAB if not extra_vocab else (_DOMAIN_VOCAB | set(extra_vocab))
    parts = re.findall(r"[A-Za-z0-9]+|[^A-Za-z0-9]+", query)
    corrected: List[str] = []
    for part in parts:
        if not part.isalpha():
            corrected.append(part)
            continue
        low = part.lower()
        if low in _COMMON_TYPOS:
            corrected.append(_COMMON_TYPOS[low])
        elif low in vocab or len(low) <= 2:
            corrected.append(part)
        else:
            matches = difflib.get_close_matches(low, vocab, n=1, cutoff=0.78)
            corrected.append(matches[0] if matches else part)
    return "".join(corrected)


def normalize_and_lemmatize(text: str, expand_synonyms: bool = False) -> List[str]:
    """Tokenize, remove stopwords, lemmatize, and optionally expand HR synonyms."""
    cleaned_text = correct_query_typos(text) if expand_synonyms else text
    raw_tokens = re.findall(r"[a-z0-9]+", cleaned_text.lower())
    tokens: List[str] = []
    for tok in raw_tokens:
        if tok in _STOP_WORDS or len(tok) <= 1:
            continue
        lemma = _LEMMATIZER.lemmatize(tok, pos="v")
        lemma = _LEMMATIZER.lemmatize(lemma, pos="n")
        tokens.append(lemma)
        if expand_synonyms and lemma in HR_SYNONYMS:
            tokens.extend(HR_SYNONYMS[lemma])
    return tokens


def expand_query_text(query: str) -> str:
    """Correct typos and append domain synonym terms for richer dense + lexical retrieval."""
    corrected = correct_query_typos(query)
    tokens = re.findall(r"[a-z0-9]+", corrected.lower())
    extras: List[str] = []
    for tok in tokens:
        if tok in HR_SYNONYMS:
            extras.extend(HR_SYNONYMS[tok])
    if not extras:
        return corrected
    deduped = list(dict.fromkeys(extras))
    return f"{corrected} ({' '.join(deduped)})"


def enrich_chunk_metadata(text: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
    """Extract policy topics, durations, and section heading into flat Chroma-safe metadata."""
    enriched = dict(metadata)
    topics = [name for name, pat in _TOPIC_PATTERNS.items() if pat.search(text)]
    durations = list(dict.fromkeys(m.strip() for m in _DURATION_PATTERN.findall(text)))[:5]

    first_line = text.strip().splitlines()[0].strip() if text.strip() else ""
    heading = first_line[:80] if re.match(r"^(?:[A-Z]\.|[IVX]+\.|\d+\.)\s+[A-Z]", first_line) else ""

    if heading:
        enriched["section_heading"] = heading
    enriched["policy_topics"] = ",".join(topics) if topics else "general"
    enriched["durations_mentioned"] = "; ".join(durations) if durations else ""
    return enriched


def merge_pages_for_cross_page_chunking(page_docs: List[Any]) -> List[Any]:
    """Merge per-page documents of a file into a single document with page character spans."""
    if not page_docs:
        return []

    class _MergedDoc:
        def __init__(self, page_content: str, metadata: Dict[str, Any]):
            self.page_content = page_content
            self.metadata = metadata

    parts: List[str] = []
    spans: List[Tuple[int, int, int]] = []
    cursor = 0
    for doc in page_docs:
        text = (doc.page_content or "").strip()
        if not text:
            continue
        page_num = doc.metadata.get("page", 1)
        if not isinstance(page_num, int):
            page_num = 1
        if parts:
            parts.append("\n\n")
            cursor += 2
        start = cursor
        parts.append(text)
        cursor += len(text)
        spans.append((start, cursor, page_num))

    if not parts:
        return []

    base_meta = dict(page_docs[0].metadata)
    base_meta["_page_spans"] = spans
    return [_MergedDoc(page_content="".join(parts), metadata=base_meta)]


def _resolve_page_span(full_text: str, chunk_text: str, search_from: int, spans: List[Tuple[int, int, int]]) -> tuple[int | str, int]:
    """Find which page(s) a chunk covers based on character spans in the merged document."""
    pos = full_text.find(chunk_text[:80], max(0, search_from - 250))
    if pos == -1:
        pos = full_text.find(chunk_text[:80])
    if pos == -1:
        return spans[0][2] if spans else 1, search_from

    end = pos + len(chunk_text)
    covered = sorted({pg for s, e, pg in spans if e > pos and s < end})
    if not covered:
        return spans[0][2] if spans else 1, pos
    page_val: int | str = covered[0] if len(covered) == 1 else f"{covered[0]}-{covered[-1]}"
    return page_val, pos


def structure_aware_split(
    documents: List[Any],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> List[Any]:
    """Split documents on policy section headings and paragraph boundaries, preserving cross-page spans."""
    fallback_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    class _ChunkDoc:
        def __init__(self, page_content: str, metadata: Dict[str, Any]):
            self.page_content = page_content
            self.metadata = metadata

    chunks: List[Any] = []
    for doc in documents:
        spans = doc.metadata.get("_page_spans")
        base_meta = {k: v for k, v in doc.metadata.items() if k != "_page_spans"}
        search_from = 0

        sections = [s.strip() for s in _SECTION_HEADING_PATTERN.split(doc.page_content) if s.strip()]
        if not sections:
            sections = [doc.page_content]

        for sec in sections:
            if len(sec) <= chunk_size:
                sub_texts = [sec]
            else:
                sub_texts = fallback_splitter.split_text(sec)
            for txt in sub_texts:
                if txt.strip():
                    chunk_meta = dict(base_meta)
                    if spans:
                        page_val, search_from = _resolve_page_span(doc.page_content, txt, search_from, spans)
                        chunk_meta["page"] = page_val
                    meta = enrich_chunk_metadata(txt, chunk_meta)
                    chunks.append(_ChunkDoc(page_content=txt, metadata=meta))
    return chunks


def classify_query_intent(query: str) -> str:
    """Classify user query as 'out_of_scope', 'comparative_question', or 'policy_question'."""
    if not query or _GREETING_PATTERN.match(query):
        return "out_of_scope"
    if _COMPARATIVE_PATTERN.search(query):
        return "comparative_question"
    return "policy_question"

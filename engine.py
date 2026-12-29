"""Local, evidence-preserving document retrieval (no generation by default)."""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import os
import re
import threading
import unicodedata
from typing import Iterable

import numpy as np
from pypdf import PdfReader
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

MAX_FILE_BYTES = 6 * 1024 * 1024
MAX_PAGES = 80
MAX_CHARS = 150_000
MAX_FILES = 8
MAX_TOTAL_BYTES = 12 * 1024 * 1024
MAX_TOTAL_CHARS = 250_000
MAX_CHUNKS = 750
WORD_RE = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*", re.UNICODE)
STOP = set("a an the and or to of in at for it is are was were be been with can could should would do does did have had how what when where why who which tell me please about our your my if that this from on as by not any much many is there you we they them their یه یک دو سه این آن از را با به در که است هست بود باشد بشه شده باید می شود میشود های ها برای چه چقدر چند کدام چگونه چطور آیا ایا من ما شما لطفا لطفاً مربوط اطلاعات درباره مورد موردی دارد دارند کردن کنم کند کنند اگه اگر".split())
TRANS = str.maketrans({'ي':'ی','ك':'ک','ى':'ی','ة':'ه','أ':'ا','إ':'ا','ٱ':'ا','ؤ':'و','ئ':'ی','\u200c':' ','\u200d':' ','\u0640':'','۰':'0','۱':'1','۲':'2','۳':'3','۴':'4','۵':'5','۶':'6','۷':'7','۸':'8','۹':'9','٠':'0','١':'1','٢':'2','٣':'3','٤':'4','٥':'5','٦':'6','٧':'7','٨':'8','٩':'9'})


def clean(text: str) -> str:
    text = unicodedata.normalize('NFKC', text).casefold().translate(TRANS)
    text = ''.join(c for c in text if unicodedata.category(c) != 'Mn')
    return ' '.join(text.split())


def tokens(text: str) -> list[str]:
    return [w for w in WORD_RE.findall(clean(text)) if w not in STOP and (len(w) > 1 or w.isdigit())]


@dataclass(frozen=True)
class Chunk:
    source: str
    page: int
    number: int
    text: str

    @property
    def id(self):
        return f'{self.source} / p.{self.page} / #{self.number}'


def segment_pages(name: str, pages: Iterable[str], max_chars=800) -> list[Chunk]:
    chunks = []
    for number, page in enumerate(pages, 1):
        # Offsets are within original extracted text. Every quote is copied verbatim.
        for block in re.split(r'\n\s*\n', page):
            block = block.strip()
            if not block:
                continue
            pos = 0
            while pos < len(block):
                end = min(pos + max_chars, len(block))
                if end < len(block):
                    # Break at a natural boundary when possible; never rewrite source text.
                    boundary = max(block.rfind(s, pos + max_chars // 2, end) for s in ['. ', '؟ ', '؛ ', '\n', ' '])
                    if boundary > pos:
                        end = boundary + 1
                value = block[pos:end].strip()
                if value:
                    chunks.append(Chunk(name, number, len(chunks) + 1, value))
                pos = end
    return chunks


def parse_document(filename: str, blob: bytes) -> list[Chunk]:
    filename = filename.replace('\\', '/').split('/')[-1].strip()
    if not filename or len(filename) > 120 or any(ord(c) < 32 for c in filename):
        raise ValueError('Invalid file name.')
    if not blob or len(blob) > MAX_FILE_BYTES:
        raise ValueError('File must be nonempty and no larger than 6 MB.')
    ext = Path(filename).suffix.lower()
    if ext == '.pdf':
        if not blob.startswith(b'%PDF-'):
            raise ValueError('Not a valid PDF signature.')
        try:
            reader = PdfReader(BytesIO(blob), strict=False)
            if reader.is_encrypted:
                raise ValueError('Encrypted PDF is not supported.')
            if len(reader.pages) > MAX_PAGES:
                raise ValueError(f'PDF has more than {MAX_PAGES} pages.')
            pages, total = [], 0
            for page in reader.pages:
                text = page.extract_text() or ''
                total += len(text)
                if total > MAX_CHARS:
                    raise ValueError('PDF extracted text exceeds 150,000 characters.')
                pages.append(text)
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError('Unable to parse this PDF safely.') from exc
    elif ext in {'.txt', '.md'}:
        try:
            text = blob.decode('utf-8-sig', errors='strict')
        except UnicodeDecodeError as exc:
            raise ValueError('Text files must use UTF-8 encoding.') from exc
        if '\x00' in text or len(text) > MAX_CHARS:
            raise ValueError('Text must be UTF-8 and at most 150,000 characters.')
        pages = [text]
    else:
        raise ValueError('Supported formats: PDF, TXT and MD.')
    result = segment_pages(filename, pages)
    if not result or not any(tokens(c.text) for c in result):
        raise ValueError('No searchable text found. Scanned PDFs require OCR before upload.')
    return result


def _cosine(q, matrix):
    return (matrix @ q.T).toarray().ravel()


_E5 = None
_E5_LOCK = threading.Lock()


def load_e5():
    """Only called by explicit opt-in; no automatic download in default mode."""
    global _E5
    with _E5_LOCK:
        if _E5 is None:
            from sentence_transformers import SentenceTransformer
            _E5 = SentenceTransformer('intfloat/multilingual-e5-small', device='cpu', local_files_only=os.environ.get('EVIDENCELENS_ALLOW_DOWNLOAD') != '1', trust_remote_code=False)
        return _E5


def facet_supported(question: str, quote: str) -> bool:
    """Evidence guards for questions seeking contact details or a price.

    This is not a general entailment checker: it specifically avoids treating a
    nearby policy passage as evidence for a missing phone, email or money value.
    """
    q, source = clean(question), clean(quote)
    if re.search(r'\b(phone|telephone|mobile|hotline)\b|تلفن|شماره تماس|شماره همراه', q):
        if not re.search(r'(?:\+?\d[\d ()-]{6,}\d)', source):
            return False
    if re.search(r'\b(email|e-mail)\b|ایمیل|پست الکترونیک', q):
        if not re.search(r'[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}', source):
            return False
    if re.search(r'\b(cost|costs|price|prices|fee|fees|salary|salaries|charge|charges)\b|قیمت|هزینه|دستمزد|حقوق|کرایه|تومان|ریال', q):
        if not re.search(r'\b(?:usd|eur|gbp|toman|rial|dollars?|euros?|pounds?)\b|[$€£]|تومان|ریال|دلار|یورو', source):
            return False
    return True


class EvidenceIndex:
    def __init__(self, chunks: list[Chunk], mode: str = 'lsa'):
        if not chunks or len(chunks) > MAX_CHUNKS:
            raise ValueError(f'Index must contain 1–{MAX_CHUNKS} searchable chunks.')
        if not any(tokens(c.text) for c in chunks):
            raise ValueError('No searchable vocabulary.')
        self.chunks = chunks
        self.source_count = len(set(c.source for c in chunks))
        normalized = [clean(c.text) for c in chunks]
        self.word = TfidfVectorizer(tokenizer=tokens, token_pattern=None, lowercase=False, ngram_range=(1, 2), sublinear_tf=True, max_features=35_000)
        self.char = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4), sublinear_tf=True, max_features=35_000, lowercase=False)
        self.words = self.word.fit_transform(normalized)
        self.chars = self.char.fit_transform(normalized)
        self.lexical_terms = [set(tokens(c.text)) for c in chunks]
        self.svd = None
        self.semantic = None
        self.encoder = None
        self.mode = 'lexical'
        self.notice = 'Small corpus: sparse lexical retrieval only.'
        components = min(96, len(chunks) - 1, self.words.shape[1] - 1)
        if components >= 2:
            self.svd = TruncatedSVD(n_components=components, random_state=23)
            self.semantic = normalize(self.svd.fit_transform(self.words))
            self.mode = 'lsa'
            self.notice = 'Local corpus-trained latent semantic analysis + lexical retrieval.'
        if mode == 'e5':
            try:
                self.encoder = load_e5()
                self.semantic = self.encoder.encode(['passage: '+c.text for c in chunks], normalize_embeddings=True, show_progress_bar=False)
                self.mode = 'e5'
                self.notice = 'Multilingual E5-small + lexical retrieval; passages stay inside local process.'
            except Exception:
                self.encoder = None
                self.notice = 'E5 not available; fell back to local ' + self.mode.upper() + '. See README setup.'

    def describe(self):
        return {'mode': self.mode, 'notice': self.notice, 'sources': self.source_count, 'chunks': len(self.chunks), 'documents': sorted(set(c.source for c in self.chunks))}

    def search(self, question: str, limit: int = 4) -> dict:
        q = clean(question)
        qterms = set(tokens(q))
        if not qterms:
            return self._abstain('Ask a question containing a specific topic or term.')
        wq = self.word.transform([q])
        cq = self.char.transform([q])
        words = _cosine(wq, self.words)
        chars = _cosine(cq, self.chars)
        if self.mode == 'e5':
            semantic = np.clip(self.semantic @ self.encoder.encode(['query: '+question], normalize_embeddings=True, show_progress_bar=False)[0], 0, 1)
            scores = .35 * words + .20 * chars + .45 * semantic
        elif self.mode == 'lsa':
            vector = normalize(self.svd.transform(wq))[0]
            semantic = np.clip(self.semantic @ vector, 0, 1)
            scores = .50 * words + .32 * chars + .18 * semantic
        else:
            semantic = np.zeros(len(self.chunks))
            scores = .62 * words + .38 * chars
        order = np.argsort(-scores, kind='stable')
        accepted = []
        for i in order:
            overlap = len(qterms & self.lexical_terms[i])
            # Do not advertise confidence as a calibrated probability. Require actual lexical
            # anchors, except stringent dense-semantic evidence in opt-in E5 mode.
            anchored = (overlap >= 2 and words[i] >= .065 and scores[i] >= .115) or (overlap == 1 and (len(qterms) == 1 or chars[i] >= .34) and scores[i] >= .15)
            dense = self.mode == 'e5' and semantic[i] >= .88 and scores[i] >= .40
            if not (anchored or dense):
                continue
            c = self.chunks[i]
            if not facet_supported(question, c.text):
                continue
            accepted.append({'id':c.id, 'source':c.source, 'page':c.page, 'chunk':c.number, 'quote':c.text, 'score':round(float(scores[i]), 4), 'signals':{'word':round(float(words[i]), 4), 'character':round(float(chars[i]), 4), 'semantic':round(float(semantic[i]), 4), 'shared_terms':overlap}})
            if len(accepted) >= limit:
                break
        if not accepted:
            return self._abstain('No sufficiently supported passage was found in the selected documents.')
        return {'status':'supported', 'answer':accepted[0]['quote'], 'evidence':accepted, 'mode':self.mode, 'note':'Potentially relevant source extract, not a verified conclusion. Relevance scores are ranking signals, not probabilities; read the passage before relying on it.'}

    def _abstain(self, reason):
        return {'status':'insufficient_evidence', 'answer':reason, 'evidence':[], 'mode':self.mode, 'note':'No invented answer. Try a more specific query or add relevant documents.'}

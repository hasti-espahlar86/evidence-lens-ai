# EvidenceLens AI

**Local evidence-first document intelligence / English + Persian.**

AI-assisted portfolio project for Hasti Espahlar. Upload a PDF, Markdown or text document, ask a question, and inspect verbatim source passages with precise document/page/chunk citations. The default engine runs offline on an ordinary CPU, using a local learned latent semantic representation rather than a paid API or hallucination-prone text generation. It deliberately abstains when no sufficiently relevant evidence is found. The UI displays ranking signals, not fabricated confidence probabilities.

## Start locally

Python 3.12 (tested), 4 GB RAM recommended. No API key, account or database required.

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. Load the included synthetic collection, then ask `How long are audit records retained?` or `مدت اعتبار کد ورود موقت چقدر است؟`. Try `What is the salary of the CEO?` for abstention. The sample documents are fictional, not actual policies. You can upload your own files instead; new imports replace the selected workspace. **Text stays in the server process**; do not bind this development service to a public interface without authentication, request isolation and resource controls. Workspace expiration is one hour since last access, with bounded in-memory storage and a Clear button. API docs: `/api/docs`.

## Architecture

```text
PDF / TXT / MD → format validation → original page text → passage chunks
                                                   ↓
Query → Persian normalization → word & character TF-IDF + learned LSA
                                                   ↓
                              relevance threshold + evidence guards
                                                   ↓
                       exact source passage(s) or abstention
```

- Language normalization converts common Arabic/Persian script variants, digit styles and half-spaces for retrieval only. Quotes preserve the original extracted text.
- TF-IDF at word/phrase and character n-gram levels covers exact terms/typos. TruncatedSVD learns a distributional semantic space from indexed passages (corpus-trained latent semantic analysis). Rank combines lexical and latent cosine scores; small one-passage indexes use lexical retrieval only. This is a genuine ML retrieval pipeline but **not** a large language model, and English/Persian translation is not guaranteed by the baseline.
- Query-sensitive gates require evidence anchors; price/contact questions also check that the source has the corresponding kind of value. Results are extractive matches, not a proof of entailment; related but incomplete passages may still be returned. Read the source before reliance.
- The first result is presented verbatim, not rewritten. Additional citations expose per-signal ranking scores. PDF page citations refer to the extraction page number (1-based); uploaded TXT/MD files use one logical page. The synthetic collection uses numbered mock pages.
- API: `POST /api/demo`, `POST /api/workspaces` (`files` multipart), `POST /api/query` (workspace ID + question), `DELETE /api/workspaces/{id}`. The browser keeps an opaque session token in memory.

### Optional multilingual dense retrieval (experimental, not verified here)

Install `requirements-semantic.txt`. Set `EVIDENCELENS_EMBEDDING=e5` before running Uvicorn. The multilingual E5-small model must be cached locally. To allow one intentional model download, additionally set `EVIDENCELENS_ALLOW_DOWNLOAD=1` (model weights only; not document text). Default is no download. If load fails, the UI explicitly reports fallback to LSA/lexical mode. E5 pathway is included as an optional extension, not part of the verified benchmark. See the [official model card](https://huggingface.co/intfloat/multilingual-e5-small) and [TruncatedSVD documentation](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.TruncatedSVD.html).

## Evaluation and quality

```bash
python -m unittest -v test_app.py
python evaluate.py
```

The included reproducible smoke benchmark uses six synthetic documents (24 passages) with 12 answerable English/Persian queries and unanswerable probes. It checks correct top-1 evidence, Recall@4, and abstention rather than claiming accuracy on real-world documents. This tiny curated collection is **not** an independent benchmark, production safety certification, nor a claim of general language understanding. Run `evaluate.py` to see per-case results and reproduce the scores. The project is designed to be evaluated on additional representative documents before use.

## Limits and safety

- 1–8 PDF/TXT/MD documents; max 6 MB each / 12 MB combined, max 80 PDF pages, 150k text chars per document, 250k combined and 750 chunks. UTF-8 only for text. Empty, encrypted or scanned/no-text PDFs are rejected. OCR is not provided. Malformed files are rejected when parsing fails; hostile file isolation and OS-level parser resource limits are necessary before public deployment.
- In-memory workspaces, not a hardened multi-tenant SaaS. No login, persistent database, external data collection, analytics or document transcription service.
- Retrieval similarity is not factual verification. Unanswerable detection is heuristic and can fail on novel or ambiguous questions. Source quality determines reliability. Opt-in pretrained E5 has not been performance-tested here. 
- Generated answers are intentionally absent; document text is never treated as executable instructions. The browser escapes source text by assigning text content rather than HTML.

## File map

`engine.py` ingestion and ranking · `app.py` API/session lifecycle · `index.html` responsive UI · `demo.json` synthetic sample corpus · `evaluate.py` retrieval smoke benchmark · `test_app.py` unit/API tests · `requirements*.txt` dependencies.

## Credits

Built through AI-assisted implementation and verification as a learning/portfolio project. No proprietary project code or client data included. Dependencies retain their original licenses. Dataset is authored synthetic text for this demonstration.

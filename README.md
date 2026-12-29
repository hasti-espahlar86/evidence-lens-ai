# EvidenceLens AI

![Python](https://img.shields.io/badge/Python-3.12-3776AB)
![Tests](https://img.shields.io/badge/tests-16%20passing-228B22)
![Languages](https://img.shields.io/badge/languages-FA%20%7C%20EN-7253A3)

**Interactive browser demo:** [Open the audit demo](https://hasti-espahlar86.github.io/evidence-lens-ai/demo.html) (limited structured-text mode). The full Python application supports document ingestion, semantic retrieval, and audit.

> **Portfolio case study:** Reduce the time spent manually comparing payment and contract documents. Evidence-first checks expose discrepancies for a human reviewer; no documents are modified or approved automatically.

| Capability | Method |
|---|---|
| Document question answering | TF-IDF + learned LSA, source citations |
| Invoice and contract checks | Bilingual structured extraction and exact Decimal arithmetic |
| Duplicate detection | Exact identifiers and cross-document rules |
| Safe fallback | Abstention, explicit missing evidence |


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


## Contract & invoice audit

The dashboard's **Contract & invoice audit** section turns the workspace into a read-only evidence ledger. **Load audit demo** loads four fabricated business documents; **Run audit** works on your uploaded files. The API endpoint is `POST /api/audit` with the active workspace token.

- Extracts explicit labelled invoice and contract IDs, seller/buyer, issue/due date, total, contract value and subtotal. Handles Persian/Arabic digits, thousands separators, English/Persian labels and IRR/IRT/USD/EUR/GBP currencies.
- Preserves exact source quotations, page and chunk identifiers for every extracted field and flag.
- Flags duplicate invoice IDs, differing comparable attributes on documents sharing an explicit ID, and multiple conflicting values within a document. Flags are review signals, not proof of fraud or wrongdoing. Documents without common IDs are not assumed related.
- Checks explicit quantity × unit-price versus stated line total using Python Decimal, never binary floats. Does not invent missing amounts, assign a currency, calculate tax, convert currencies, reconcile implicit subtotals, infer legal meaning or process OCR.
- The parser is deliberately conservative, supports one labelled field per line and explicit line formats (see `audit-demo.json`), and can miss unstructured or split PDF fields. Dates are presented as labelled strings, not interpreted across calendars. Different recorded party strings can represent aliases and require human review.
- The search AI remains local corpus-trained LSA + lexical retrieval. Structured financial auditing uses deterministic labelled-field extraction and exact arithmetic, not LLM guesses.

Synthetic scenario: contract CT-204 and invoice INV-804 agree on the contract value; a second invoice with the same ID has a conflicting amount and an inconsistent line calculation. A separate Persian invoice has correct arithmetic. Verified API result: **4 documents, 29 labelled facts, 5 line checks, 4 review flags**. This is a designed synthetic demo, not a financial accuracy benchmark or production audit. Six additional tests cover explicit decimals, missing values, ambiguity, Persian conflicts, unrelated IDs and workspace isolation.

Local test command: `python -m unittest -v test_app.py`.

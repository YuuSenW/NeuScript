"""Search PubMed for clinical EEG studies on MCI and Alzheimer disease.

Run python AgentTool/expand_rag.py --dry-run to preview the results.
Use --max 100 to limit results or --rebuild to refresh the vector index.
Set NCBI_API_KEY in the environment if available.
"""

import json
import os
import time
import urllib.request
import urllib.parse
import urllib.error
import xml.etree.ElementTree as ET
import sys

SEARCH_QUERIES = [
    # Short queries (2-4 words) — broad coverage of 15 benchmark paper domains
    # Target: 1500+ new papers

    # Aperiodic / spectral
    "aperiodic EEG",
    "FOOOF spectral",
    "EEG 1/f",
    "spectral slope",
    "aperiodic exponent",
    "EEG aperiodic cognition",
    "resting aperiodic",
    "neural noise",

    # Temporal / psychophysics
    "temporal integration",
    "two-flash fusion",
    "temporal discrimination",
    "psychometric slope",
    "visual psychophysics",
    "sensory threshold",
    "temporal resolution",

    # Alpha oscillations
    "alpha oscillation",
    "alpha frequency",
    "alpha power",
    "alpha individual",
    "alpha phase",
    "alpha resting",
    "alpha cognition",
    "alpha attention",
    "alpha working memory",

    # Resting EEG + behavior
    "resting EEG cognition",
    "resting EEG individual",
    "resting EEG behavior",
    "resting EEG intelligence",
    "resting EEG personality",
    "resting EEG executive",
    "resting EEG attention",
    "resting EEG memory",
    "resting EEG development",
    "resting EEG aging",

    # ERP / emotion / development
    "LPP emotion",
    "LPP child",
    "LPP development",
    "N400 child",
    "N400 semantic",
    "N400 expectancy",
    "ERP emotion child",
    "ERP face child",
    "ERP development",
    "emotion ERP",
    "emotion LPP",
    "N170 face",
    "N170 emotion",
    "P1 N1 attention",
    "ERP congruency",

    # ADHD / clinical
    "ADHD EEG",
    "ADHD resting",
    "ADHD theta beta",
    "ADHD ERP",
    "ADHD child EEG",
    "ADHD spectral",
    "ADHD development",

    # Clinical EEG
    "resting EEG depression",
    "resting EEG anxiety",
    "EEG schizophrenia resting",
    "EEG autism resting",
    "EEG clinical biomarker",
    "frontal alpha asymmetry",
    "quantitative EEG clinical",

    # EEG methods
    "EEG preprocessing",
    "EEG artifact ICA",
    "EEG reference",
    "EEG electrode",
    "EEG reliability",
    "EEG test-retest",
    "resting EEG methodology",

    # Brain-behavior
    "EEG brain behavior",
    "EEG correlation cognition",
    "EEG predicts performance",
    "resting EEG trait",

    # Individual differences
    "EEG individual differences",
    "EEG gender differences",
    "EEG age differences",
    "EEG temperament",
    "EEG intelligence",

    # Spectral bands
    "delta theta EEG",
    "beta EEG resting",
    "gamma EEG resting",
    "theta beta ratio",
    "EEG power spectrum",
    "EEG frequency band",

    # Neurodevelopment
    "EEG child development",
    "EEG adolescent",
    "EEG maturation",
    "resting EEG child",
    "developmental EEG",
    "pediatric EEG",

    # Cognitive domains
    "EEG working memory",
    "EEG executive function",
    "EEG attention control",
    "EEG inhibitory control",
    "EEG cognitive flexibility",
    "EEG decision making",

    # E/I balance
    "excitation inhibition EEG",
    "E/I balance",
    "GABA EEG",
    "cortical excitability EEG",
]

STOP_TITLES = {
    "Correction", "Corrigendum", "Erratum", "Retraction", "Withdrawal",
    "Reply", "Response to", "Letter to the Editor", "Editorial",
    "Comment on", "Commentary", "Book Review", "News", "Conference Abstract",
}


def _safe_request(url: str, max_retries: int = 3) -> bytes:
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "NeuScript/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(5 * (attempt + 1))
            elif e.code >= 500:
                time.sleep(2)
            else:
                raise
        except urllib.error.URLError:
            time.sleep(2)
    return b""


def _add_api_key(base_url: str) -> str:
    key = os.environ.get("NCBI_API_KEY", "")
    if key:
        sep = "&" if "?" in base_url else "?"
        return f"{base_url}{sep}api_key={key}"
    return base_url


def search_pubmed(query: str, max_results: int = 20) -> list[str]:
    params = urllib.parse.urlencode({
        "db": "pubmed", "term": query, "retmax": str(max_results),
        "retmode": "xml", "sort": "relevance",
    })
    url = _add_api_key(f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?{params}")
    data = _safe_request(url)
    if not data:
        return []
    root = ET.fromstring(data)
    pmids = [e.text for e in root.findall(".//Id") if e.text]
    print(f"      Query '{query[:60]}...' -> {len(pmids)} PMIDs")
    return pmids


def fetch_pubmed_details(pmids: list[str], batch_size: int = 20) -> list[dict]:
    results = []
    for i in range(0, len(pmids), batch_size):
        batch = pmids[i:i + batch_size]
        params = urllib.parse.urlencode({
            "db": "pubmed", "id": ",".join(batch), "retmode": "xml",
        })
        url = _add_api_key(f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?{params}")
        data = _safe_request(url)
        if not data:
            continue

        root = ET.fromstring(data)
        for article in root.findall(".//PubmedArticle"):
            try:
                title_elem = article.find(".//ArticleTitle")
                title = (title_elem.text or "").strip() if title_elem is not None else ""
                if any(title.startswith(t) for t in STOP_TITLES):
                    continue

                authors_raw = []
                for author in article.findall(".//Author"):
                    last = author.findtext("LastName") or ""
                    init = author.findtext("Initials") or ""
                    if last:
                        authors_raw.append((last, init))

                # Nature-style author formatting: "LastName, A. B."
                def _fmt_author(last: str, init: str) -> str:
                    if init:
                        spaced = ". ".join(c for c in init)
                        return f"{last}, {spaced}."
                    return last

                # Nature: list all if ≤6, otherwise first 6 + "et al."
                # Both paths use "&" before the final displayed author.
                MAX_LISTED = 6
                if len(authors_raw) <= MAX_LISTED:
                    formatted = [_fmt_author(l, i) for l, i in authors_raw]
                    if len(formatted) == 1:
                        author_str = formatted[0]
                    else:
                        author_str = ", ".join(formatted[:-1]) + " & " + formatted[-1]
                else:
                    formatted = [_fmt_author(l, i) for l, i in authors_raw[:MAX_LISTED]]
                    author_str = ", ".join(formatted[:-1]) + " & " + formatted[-1] + " et al."

                journal_iso = article.findtext(".//Journal/ISOAbbreviation") or ""
                journal_full = article.findtext(".//Journal/Title") or ""
                journal = journal_iso if journal_iso else journal_full

                year_elem = article.find(".//Journal/JournalIssue/PubDate/Year")
                year = (year_elem.text or "").strip() if year_elem is not None else ""

                volume = article.findtext(".//Journal/JournalIssue/Volume") or ""
                pages = article.findtext(".//Pagination/MedlinePgn") or ""

                doi = ""
                for eid in article.findall(".//ELocationID"):
                    if eid.get("EIdType") == "doi" and eid.text:
                        doi = f"https://doi.org/{eid.text}"
                        break

                abstract_parts = []
                for abs_elem in article.findall(".//AbstractText"):
                    label = abs_elem.get("Label", "")
                    text = abs_elem.text or ""
                    abstract_parts.append(f"{label}: {text}" if label else text)
                abstract = " ".join(abstract_parts)

                citation = f"{author_str} ({year}). {title}. {journal}"
                if volume:
                    citation += f" {volume}"
                    if pages:
                        citation += f", {pages}"
                elif pages:
                    citation += f", {pages}"
                if doi:
                    citation += f". {doi}"

                results.append({
                    "title": citation,
                    "text": f"{title}. {abstract}" if abstract else title,
                })
            except Exception:
                continue

        time.sleep(0.35)
    return results


def load_existing_titles(rag_path: str) -> set:
    if not os.path.exists(rag_path):
        return set()
    with open(rag_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return {item.get("title", "") for item in data}
    elif isinstance(data, dict):
        return {v.get("title", "") if isinstance(v, dict) else ""
                for v in data.values()}
    return set()


def expand_rag(rag_path: str = "RAG.json", max_per_query: int = 15,
               dry_run: bool = False) -> int:
    print("=" * 60)
    print(">>> PubMed RAG Expansion Tool")
    print(f">>> Target: {rag_path}")
    print(f">>> Queries: {len(SEARCH_QUERIES)}, max per query: {max_per_query}")
    if dry_run:
        print(">>> DRY RUN — will not write to disk")
    print("=" * 60)

    existing_titles = load_existing_titles(rag_path)
    print(f">>> Existing papers in RAG: {len(existing_titles)}")

    all_pmids = set()
    for query in SEARCH_QUERIES:
        pmids = search_pubmed(query, max_results=max_per_query)
        all_pmids.update(pmids)
        time.sleep(0.35)

    print(f"\n>>> Total unique PMIDs: {len(all_pmids)}")
    if not all_pmids:
        print(">>> No results found. Check network or API availability.")
        return 0

    pmid_list = sorted(all_pmids)
    print(f">>> Fetching details for {len(pmid_list)} papers ...")
    papers = fetch_pubmed_details(pmid_list)

    new_papers = []
    for paper in papers:
        if paper["title"] not in existing_titles and paper["text"].strip():
            new_papers.append(paper)
            existing_titles.add(paper["title"])

    print(f"\n>>> New papers to add: {len(new_papers)} / {len(papers)} fetched")

    if dry_run:
        print("\n>>> Preview (first 5):")
        for p in new_papers[:5]:
            print(f"  - {p['title'][:120]}...")
        return len(new_papers)

    if not new_papers:
        print(">>> No new papers to add.")
        return 0

    existing = []
    if os.path.exists(rag_path):
        with open(rag_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            existing = data
        elif isinstance(data, dict):
            # Dict may be empty {} or keyed by paper ID → extract values
            existing = list(data.values())

    existing.extend(new_papers)
    with open(rag_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, ensure_ascii=False, indent=2)

    print(f">>> Written {len(existing)} total papers to {rag_path} (+{len(new_papers)})")
    return len(new_papers)


def rebuild_chroma(rag_path: str = "RAG.json"):
    chroma_dir = "PaperReference"
    if os.path.isdir(chroma_dir):
        import shutil
        shutil.rmtree(chroma_dir)
        print(f">>> Removed {chroma_dir}/ — will rebuild from {rag_path} on next run.")
    else:
        print(f">>> {chroma_dir}/ does not exist. Will build from {rag_path} on next run.")


if __name__ == "__main__":
    max_results = 50
    rebuild = False
    dry_run = False

    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == "--max" and i + 1 < len(args):
            max_results = int(args[i + 1])
            i += 2
        elif args[i] == "--rebuild":
            rebuild = True
            i += 1
        elif args[i] == "--dry-run":
            dry_run = True
            i += 1
        elif args[i] == "--help":
            print(__doc__)
            sys.exit(0)
        else:
            i += 1

    rag_path = os.path.normpath(
        os.path.join(os.path.dirname(__file__), "..", "RAG.json"))

    print(f"RAG path: {rag_path}")
    added = expand_rag(rag_path, max_per_query=max_results, dry_run=dry_run)

    if added > 0 and rebuild and not dry_run:
        os.chdir(os.path.dirname(rag_path))
        rebuild_chroma(rag_path)
    elif added > 0 and not rebuild and not dry_run:
        print("\n>>> To rebuild ChromaDB index, delete PaperReference/ or re-run with --rebuild.")

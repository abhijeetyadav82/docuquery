"""Download 5 arXiv papers to data/pdfs/."""
import arxiv
import httpx
import pathlib
import sys

PAPERS = [
    ("1706.03762", "attention_is_all_you_need"),
    ("2005.11401", "rag_retrieval_augmented_generation"),
    ("2205.14135", "flashattention"),
    ("2106.09685", "lora"),
    ("2004.04906", "dpr_dense_passage_retrieval"),
]

def main():
    out_dir = pathlib.Path(__file__).parent.parent / "data" / "pdfs"
    out_dir.mkdir(parents=True, exist_ok=True)

    client = arxiv.Client()
    for arxiv_id, name in PAPERS:
        dest = out_dir / f"{name}.pdf"
        if dest.exists():
            print(f"  already exists: {dest.name}")
            continue
        print(f"  downloading {arxiv_id} → {dest.name} ...", end=" ", flush=True)
        results = list(client.results(arxiv.Search(id_list=[arxiv_id])))
        if not results:
            print("NOT FOUND", file=sys.stderr)
            continue
        pdf_url = results[0].pdf_url
        with httpx.Client(follow_redirects=True, timeout=60) as http:
            resp = http.get(pdf_url)
            resp.raise_for_status()
            dest.write_bytes(resp.content)
        print("done")

if __name__ == "__main__":
    main()

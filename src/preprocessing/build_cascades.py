"""Izgradnja kandidatskih kaskada vijesti (>= min_portals) iz cleaned_news.jsonl.

Skripta radi u low-RAM režimu: najprije indeksira bajt-pozicije zapisa, zatim
paketno računa SentenceTransformer embeddinge i na kraju učitava pune tekstove
isključivo za članke koji uđu u kaskade.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def get_device() -> str:
    """Automatski bira dostupan uređaj (CUDA, Apple MPS ili CPU)."""
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pronalazak kaskada vijesti kroz više portala (faza 1)."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("cleaned_news.jsonl"),
        help="Putanja do ulaznog JSONL fajla (podrazumijevano: cleaned_news.jsonl).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("cascades_5plus.jsonl"),
        help="Putanja do izlaznog JSONL fajla (podrazumijevano: cascades_5plus.jsonl).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"Hugging Face ID modela (podrazumijevano: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--sim-threshold",
        type=float,
        default=0.78,
        help="Prag kosinusne sličnosti (podrazumijevano: 0.78).",
    )
    parser.add_argument(
        "--window-hours",
        type=int,
        default=72,
        help="Vremenski prozor za pretragu u satima (podrazumijevano: 72).",
    )
    parser.add_argument(
        "--min-portals",
        type=int,
        default=5,
        help="Minimalan broj različitih portala u kaskadi (podrazumijevano: 5).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=10000,
        help="Broj članaka po paketu pri čitanju sa diska (podrazumijevano: 10000).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Veličina batch-a za enkodiranje (podrazumijevano: 256 GPU / 64 CPU).",
    )
    parser.add_argument(
        "--text-snippet-len",
        type=int,
        default=500,
        help="Broj prvih znakova teksta koji se spajaju s naslovom (podrazumijevano: 500).",
    )
    return parser.parse_args()


def load_index(input_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Skenira JSONL red po red i vraća hronološki sortirane offsete, vremena i portale."""
    if not input_path.exists():
        raise FileNotFoundError(f"Ulazni fajl nije pronađen: {input_path.resolve()}")

    print(f"1/4 Skeniranje indeksa i vremena objave (low-RAM mod): {input_path}")
    offsets: list[int] = []
    timestamps_list: list[str] = []
    portals_list: list[str] = []

    with input_path.open("rb") as f:
        while True:
            offset = f.tell()
            line = f.readline()
            if not line:
                break
            line_stripped = line.strip()
            if not line_stripped:
                continue
            rec = json.loads(line_stripped.decode("utf-8"))
            offsets.append(offset)
            timestamps_list.append(rec["timestamp_utc"])
            portals_list.append(rec["portal_id"])

    n = len(offsets)
    print(f"    Pronađeno {n} članaka.")

    if n == 0:
        return (
            np.array([], dtype=np.int64),
            np.array([], dtype=np.int64),
            np.array([], dtype=str),
        )

    offsets_arr = np.array(offsets, dtype=np.int64)
    # Konverzija preko razlike od UTC epohe radi stabilnosti kroz sve verzije pandasa
    epoch = pd.Timestamp("1970-01-01T00:00:00Z")
    timestamps_sec = (
        (pd.to_datetime(timestamps_list, utc=True) - epoch)
        .total_seconds()
        .to_numpy(dtype=np.int64)
    )
    portals_arr = np.array(portals_list)

    del timestamps_list, portals_list
    gc.collect()

    # Osiguravamo strogi hronološki redoslijed
    order = np.argsort(timestamps_sec, kind="stable")
    return offsets_arr[order], timestamps_sec[order], portals_arr[order]


def compute_embeddings(
    input_path: Path,
    offsets: np.ndarray,
    model_name: str,
    chunk_size: int,
    batch_size: int | None,
    snippet_len: int,
) -> np.ndarray:
    """Računa L2-normalizovane vektorske reprezentacije u paketima."""
    device = get_device()
    effective_batch_size = batch_size if batch_size is not None else (256 if device != "cpu" else 64)

    print(f"\n2/4 Računanje baznih vektora u paketima (uređaj: {device}, batch_size: {effective_batch_size})...")
    model = SentenceTransformer(model_name, device=device)

    n = len(offsets)
    emb_dim = model.get_sentence_embedding_dimension()
    embeddings = np.zeros((n, emb_dim), dtype=np.float32)

    with input_path.open("rb") as f:
        for start in tqdm(range(0, n, chunk_size), desc="Kodiranje paketa"):
            end = min(start + chunk_size, n)
            batch_texts: list[str] = []
            for idx in range(start, end):
                f.seek(int(offsets[idx]))
                rec = json.loads(f.readline().decode("utf-8"))
                title = rec.get("clean_title") or ""
                text_snip = (rec.get("clean_text") or "")[:snippet_len]
                batch_texts.append(f"{title}. {text_snip}")

            embeddings[start:end] = model.encode(
                batch_texts,
                batch_size=effective_batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            del batch_texts
            gc.collect()

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    return embeddings


def detect_cascades(
    embeddings: np.ndarray,
    timestamps_sec: np.ndarray,
    portals: np.ndarray,
    sim_threshold: float,
    window_hours: int,
    min_portals: int,
) -> list[list[int]]:
    """Pronalazi grupe članaka o istom događaju unutar kliznog vremenskog prozora."""
    print(
        f"\n3/4 Pronalazak lanaca vijesti kroz više portala "
        f"(prozor {window_hours}h, prag sličnosti {sim_threshold}, min {min_portals} portala)..."
    )
    window_seconds = window_hours * 3600
    n = len(timestamps_sec)
    visited = np.zeros(n, dtype=bool)
    cascade_index_groups: list[list[int]] = []
    right_ptr = 0

    for i in tqdm(range(n), desc="Grupisanje kaskada"):
        if visited[i]:
            continue

        while right_ptr < n and (timestamps_sec[right_ptr] - timestamps_sec[i]) <= window_seconds:
            right_ptr += 1

        if right_ptr - i < min_portals:
            continue

        sims = embeddings[i:right_ptr] @ embeddings[i]
        match_offsets = np.where(sims >= sim_threshold)[0]
        if len(match_offsets) < min_portals:
            continue

        matched_indices = i + match_offsets
        portal_first_article: dict[str, int] = {}
        for idx in matched_indices:
            portal = str(portals[idx])
            if portal not in portal_first_article:
                portal_first_article[portal] = int(idx)
            visited[idx] = True

        if len(portal_first_article) >= min_portals:
            cascade_index_groups.append(sorted(portal_first_article.values()))

    return cascade_index_groups


def save_cascades(
    input_path: Path,
    output_path: Path,
    offsets: np.ndarray,
    timestamps_sec: np.ndarray,
    cascade_index_groups: list[list[int]],
    min_portals: int,
) -> None:
    """Učitava pune tekstove samo za pronađene kaskade i snima rezultat u JSONL."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n4/4 Pronađeno {len(cascade_index_groups)} kaskada sa >= {min_portals} portala. Snimanje...")
    origin_counts: dict[str, int] = {}

    with (
        input_path.open("rb") as in_f,
        output_path.open("w", encoding="utf-8") as out_f,
    ):
        for cid, ordered_indices in enumerate(tqdm(cascade_index_groups, desc="Snimanje kaskada")):
            chain = []
            first_ts = timestamps_sec[ordered_indices[0]]
            for step, idx in enumerate(ordered_indices, start=1):
                in_f.seek(int(offsets[idx]))
                row = json.loads(in_f.readline().decode("utf-8"))
                chain.append(
                    {
                        "step": step,
                        "article_id": int(row["article_id"]),
                        "portal_id": row["portal_id"],
                        "timestamp_utc": row["timestamp_utc"],
                        "delay_minutes": round(float(timestamps_sec[idx] - first_ts) / 60.0, 1),
                        "title": row["clean_title"],
                        "text": row["clean_text"],
                        "url": row.get("url"),
                    }
                )

            origin_p = chain[0]["portal_id"]
            origin_counts[origin_p] = origin_counts.get(origin_p, 0) + 1

            record = {
                "cascade_id": cid,
                "num_portals": len(chain),
                "origin_portal": origin_p,
                "origin_time": chain[0]["timestamp_utc"],
                "chain": chain,
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"\nGotovo! Kaskade sačuvane u: {output_path}")
    print("\nBroj kaskada po izvornom (prvom) portalu:")
    for portal, count in sorted(origin_counts.items(), key=lambda item: item[1], reverse=True):
        print(f"  {portal}: {count}")


def main() -> None:
    args = parse_args()

    offsets, timestamps_sec, portals = load_index(args.input)
    if len(offsets) == 0:
        print("Ulazni fajl je prazan. Nema podataka za obradu.")
        return

    embeddings = compute_embeddings(
        input_path=args.input,
        offsets=offsets,
        model_name=args.model,
        chunk_size=args.chunk_size,
        batch_size=args.batch_size,
        snippet_len=args.text_snippet_len,
    )

    cascade_index_groups = detect_cascades(
        embeddings=embeddings,
        timestamps_sec=timestamps_sec,
        portals=portals,
        sim_threshold=args.sim_threshold,
        window_hours=args.window_hours,
        min_portals=args.min_portals,
    )

    del embeddings
    gc.collect()

    save_cascades(
        input_path=args.input,
        output_path=args.output,
        offsets=offsets,
        timestamps_sec=timestamps_sec,
        cascade_index_groups=cascade_index_groups,
        min_portals=args.min_portals,
    )


if __name__ == "__main__":
    main()
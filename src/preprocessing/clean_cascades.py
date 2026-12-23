"""Strogo semantičko-leksičko čišćenje kandidatskih kaskada (faza 2).

Učitava cascades_5plus.jsonl, odbacuje šablonske dnevne vijesti, pronalazi
centralni članak (medoid) svake grupe pomoću modela multilingual-e5-large,
provjerava leksičko preklapanje pojmova/entiteta i vremenski prozor, te
snima verificirane kaskade u cascades_5plus_clean.jsonl.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

DEFAULT_MODEL = "intfloat/multilingual-e5-large"

BOILERPLATE_REGEX = re.compile(
    r"(vremenska prognoza|stanje na putevima|kursna lista|najava događaja|najave događaja|"
    r"servisne informacije|biometeorološka prognoza|horoskop|bez struje|bez vode|cijene goriva)",
    re.IGNORECASE,
)

STOPWORDS_BS = {
    "koji", "koja", "koje", "kojeg", "kojem", "kojim", "kojoj", "kojih",
    "nakon", "prije", "zbog", "kako", "kroz", "prema", "izmedju", "tokom",
    "danas", "juce", "jucer", "sutra", "sinoc", "ovaj", "ovog", "ovom",
    "jedan", "jedna", "jedno", "dva", "tri", "vise", "manje", "samo",
    "nego", "vec", "jos", "sve", "svi", "svih", "svoje", "svojih",
    "biti", "bilo", "bila", "bili", "jesu", "nije", "nisu", "moze", "mogu",
    "rekao", "rekla", "izjavio", "izjavila", "istakao", "kazao", "navodi",
    "godine", "godina", "dana", "sati", "mjesta", "gradu", "zemlji",
    "sarajevo", "sarajevu", "sarajeva", "bosne", "bosni", "hercegovine",
    "hercegovini", "bih", "fbih", "fena", "klix", "avaz", "bljesak", "buka",
    "vijesti", "crna", "hronika", "foto", "video", "clanak", "portal", "objavio",
}

GENERIC_ENTITIES = {
    "bih", "fbih", "sarajev", "banja", "mostar", "tuzl", "zenic", "bosn",
    "hercegov", "fena", "klix", "avaz", "bljesak", "buka", "foto", "video",
    "ponedjelj", "utorak", "srijed", "cetvrt", "petak", "subot", "nedjelj",
}

ENTITY_PATTERN = re.compile(
    r"(?<!^)(?<!\.\s)\b([A-ZČĆŽŠĐ][a-zčćžšđ]{2,}|[A-ZČĆŽŠĐ]{2,})\b"
)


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
        description="Semantičko-leksičko čišćenje kaskada vijesti (faza 2)."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("cascades_5plus.jsonl"),
        help="Putanja do ulaznog JSONL fajla (podrazumijevano: cascades_5plus.jsonl).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("cascades_5plus_clean.jsonl"),
        help="Putanja do izlaznog JSONL fajla (podrazumijevano: cascades_5plus_clean.jsonl).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"Hugging Face ID modela (podrazumijevano: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--sem-threshold-medoid",
        type=float,
        default=0.85,
        help="Minimalna sličnost sa centralnim člankom događaja (podrazumijevano: 0.85).",
    )
    parser.add_argument(
        "--sem-threshold-support",
        type=float,
        default=0.83,
        help="Minimalna sličnost za podršku grupe (podrazumijevano: 0.83).",
    )
    parser.add_argument(
        "--min-support",
        type=int,
        default=3,
        help="Minimalan broj drugih članaka sa sličnošću iznad praga podrške (podrazumijevano: 3).",
    )
    parser.add_argument(
        "--min-shared-stems",
        type=int,
        default=3,
        help="Minimalan broj zajedničkih korijena specifičnih riječi (podrazumijevano: 3).",
    )
    parser.add_argument(
        "--max-window-hours",
        type=int,
        default=48,
        help="Maksimalno trajanje kaskade u satima (podrazumijevano: 48).",
    )
    parser.add_argument(
        "--min-portals",
        type=int,
        default=5,
        help="Minimalan broj različitih portala nakon čišćenja (podrazumijevano: 5).",
    )
    parser.add_argument(
        "--snippet-len",
        type=int,
        default=450,
        help="Broj prvih znakova teksta koji se koriste za provjeru (podrazumijevano: 450).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Veličina batch-a za enkodiranje (podrazumijevano: 64 GPU / 32 CPU).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed za nasumičan izbor primjera u izvještaju (podrazumijevano: 42).",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=5,
        help="Broj nasumičnih čistih kaskada za ispis na kraju (podrazumijevano: 5).",
    )
    parser.add_argument(
        "--num-rejected",
        type=int,
        default=3,
        help="Broj primjera odbačenih kaskada za ispis na kraju (podrazumijevano: 3).",
    )
    return parser.parse_args()


def normalize_bs(text: str) -> str:
    """Normalizuje dijakritike u bosanskom/hrvatskom/srpskom jeziku."""
    return (
        text.lower()
        .replace("č", "c")
        .replace("ć", "c")
        .replace("š", "s")
        .replace("ž", "z")
        .replace("đ", "dj")
    )


def extract_lexical_features(
    title: str, text: str, snippet_len: int = 450
) -> tuple[set[str], set[str]]:
    """Izdvaja korijene informativnih riječi, vlastita imena, akronime i brojeve."""
    snippet = f"{title}. {text[:snippet_len]}"
    norm = normalize_bs(snippet)

    # 1. Korijeni informativnih riječi (dužine >= 5 slova, skraćeno na prvih 6)
    words = re.findall(r"[a-z]{5,}", norm)
    stems = {w[:6] for w in words if w not in STOPWORDS_BS}

    # 2. Vlastita imena (sredina rečenice), akronimi (npr. SIPA, UEFA) i brojevi
    entities: set[str] = set()
    for match in ENTITY_PATTERN.finditer(snippet):
        ent_stem = normalize_bs(match.group(1))[:6]
        if ent_stem not in GENERIC_ENTITIES and ent_stem not in STOPWORDS_BS:
            entities.add(ent_stem)

    for num in re.findall(r"\b\d{2,}\b", snippet):
        entities.add(num)

    return stems, entities


def load_cascades(input_path: Path) -> tuple[list[dict], dict[int, dict[str, str]]]:
    """Učitava kandidatske kaskade i izdvaja mapu jedinstvenih članaka."""
    if not input_path.exists():
        raise FileNotFoundError(f"Ulazni fajl nije pronađen: {input_path.resolve()}")

    print(f"1/4 Učitavanje postojećih kaskada iz: {input_path}")
    raw_cascades: list[dict] = []
    unique_articles: dict[int, dict[str, str]] = {}

    with input_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            cascade = json.loads(line)
            raw_cascades.append(cascade)
            for item in cascade["chain"]:
                aid = item["article_id"]
                if aid not in unique_articles:
                    unique_articles[aid] = {
                        "title": item.get("title") or "",
                        "text": item.get("text") or "",
                    }

    print(
        f"    Učitano {len(raw_cascades)} kaskada "
        f"({len(unique_articles)} jedinstvenih članaka)."
    )
    return raw_cascades, unique_articles


def compute_embeddings(
    unique_articles: dict[int, dict[str, str]],
    model_name: str,
    snippet_len: int,
    batch_size: int | None,
) -> tuple[list[int], dict[int, int], np.ndarray]:
    """Računa L2-normalizovane vektorske reprezentacije samo za članke u kaskadama."""
    device = get_device()
    effective_batch_size = (
        batch_size if batch_size is not None else (64 if device != "cpu" else 32)
    )

    print(
        f"\n2/4 Računanje preciznih vektora ({model_name}) "
        f"(uređaj: {device}, batch_size: {effective_batch_size})..."
    )
    model = SentenceTransformer(model_name, device=device)
    if device == "cuda":
        model.half()

    article_ids = list(unique_articles.keys())
    aid_to_idx = {aid: i for i, aid in enumerate(article_ids)}
    texts_to_encode = [
        f"passage: {unique_articles[aid]['title']}. {unique_articles[aid]['text'][:snippet_len]}"
        for aid in article_ids
    ]

    embeddings = model.encode(
        texts_to_encode,
        batch_size=effective_batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)

    del model, texts_to_encode
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    return article_ids, aid_to_idx, embeddings


def filter_cascades(
    raw_cascades: list[dict],
    aid_to_idx: dict[int, int],
    embeddings: np.ndarray,
    lexical_cache: dict[int, tuple[set[str], set[str]]],
    sem_threshold_medoid: float,
    sem_threshold_support: float,
    min_support: int,
    min_shared_stems: int,
    max_window_hours: int,
    min_portals: int,
    num_rejected: int,
) -> tuple[list[dict], list[dict], dict[str, int]]:
    """Provjerava semantičku koherentnost, entitete i vremenski prozor svake kaskade."""
    print("\n3/4 Provjera semantičke koherentnosti, entiteta i vremenskog prozora...")
    clean_cascades: list[dict] = []
    rejected_examples: list[dict] = []

    stats = {
        "boilerplate": 0,
        "failed_coherence": 0,
        "less_than_min_portals": 0,
        "pruned_outliers": 0,
    }

    max_window_minutes = max_window_hours * 60

    for cascade in tqdm(raw_cascades, desc="Filtriranje kaskada"):
        chain = cascade["chain"]
        if len(chain) < min_portals:
            stats["less_than_min_portals"] += 1
            continue

        # Provjera šablonskih dnevnih vijesti
        if any(BOILERPLATE_REGEX.search(item.get("title") or "") for item in chain):
            stats["boilerplate"] += 1
            continue

        indices = [aid_to_idx[item["article_id"]] for item in chain]
        sub_embs = embeddings[indices]
        sim_matrix = sub_embs @ sub_embs.T

        # Pronalazimo centralni članak (medoid) koji najbolje predstavlja događaj
        mean_sims = sim_matrix.mean(axis=1)
        medoid_pos = int(np.argmax(mean_sims))
        medoid_item = chain[medoid_pos]
        medoid_stems, medoid_entities = lexical_cache[medoid_item["article_id"]]

        surviving: list[tuple[dict, float]] = []
        for pos, item in enumerate(chain):
            # 1. Semantička sličnost sa centralnim člankom
            sim_to_medoid = float(sim_matrix[pos, medoid_pos])
            if sim_to_medoid < sem_threshold_medoid:
                continue

            # 2. Podrška grupe: sličnost >= prag sa barem min_support drugih članaka
            support_count = int(np.sum(sim_matrix[pos] >= sem_threshold_support)) - 1
            if support_count < min_support:
                continue

            # 3. Leksička provjera (zajednički korijeni riječi / imena / brojevi)
            stems, entities = lexical_cache[item["article_id"]]
            shared_stems = len(medoid_stems & stems)
            shared_ents = len(medoid_entities & entities)

            if not (shared_stems >= min_shared_stems or (shared_stems >= 2 and shared_ents >= 1)):
                continue

            surviving.append((item, sim_to_medoid))

        if len(surviving) < len(chain):
            stats["pruned_outliers"] += len(chain) - len(surviving)

        if len(surviving) < min_portals:
            stats["failed_coherence"] += 1
            if len(rejected_examples) < num_rejected:
                rejected_examples.append(cascade)
            continue

        # Sortiramo preživjele članke hronološki (svaki timestamp parsiramo jednom)
        surviving_with_ts = [
            (item, sim_val, pd.to_datetime(item["timestamp_utc"], utc=True))
            for item, sim_val in surviving
        ]
        surviving_with_ts.sort(key=lambda entry: entry[2])
        first_ts = surviving_with_ts[0][2]

        final_chain = []
        seen_portals: set[str] = set()
        for item, sim_val, ts in surviving_with_ts:
            delay_min = (ts - first_ts).total_seconds() / 60.0
            if delay_min > max_window_minutes:
                continue
            portal = item["portal_id"]
            if portal in seen_portals:
                continue
            seen_portals.add(portal)

            final_chain.append(
                {
                    "step": len(final_chain) + 1,
                    "article_id": item["article_id"],
                    "portal_id": portal,
                    "timestamp_utc": item["timestamp_utc"],
                    "delay_minutes": round(delay_min, 1),
                    "coherence_score": round(sim_val, 4),
                    "title": item["title"],
                    "text": item["text"],
                    "url": item.get("url"),
                }
            )

        if len(final_chain) < min_portals:
            stats["less_than_min_portals"] += 1
            continue

        clean_cascades.append(
            {
                "cascade_id": len(clean_cascades),
                "num_portals": len(final_chain),
                "origin_portal": final_chain[0]["portal_id"],
                "origin_time": final_chain[0]["timestamp_utc"],
                "chain": final_chain,
            }
        )

    return clean_cascades, rejected_examples, stats


def save_cascades(clean_cascades: list[dict], output_path: Path) -> None:
    """Snima očišćene kaskade u JSONL format (UTF-8)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n4/4 Snimanje {len(clean_cascades)} čistih kaskada u: {output_path}")
    with output_path.open("w", encoding="utf-8") as out_f:
        for rec in clean_cascades:
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def print_report(
    total_input: int,
    clean_cascades: list[dict],
    rejected_examples: list[dict],
    stats: dict[str, int],
    output_path: Path,
    min_portals: int,
    max_window_hours: int,
    num_samples: int,
    seed: int,
) -> None:
    """Ispisuje sažetak čišćenja, nasumične čiste kaskade i odbačene primjere."""
    print("\n" + "=" * 75)
    print("REZULTAT DETALJNOG ČIŠĆENJA KASKADA:")
    print("=" * 75)
    print(f"Ulaznih kaskada:                              {total_input}")
    print(f"Odbačeno (šablonske dnevne vijesti):          {stats['boilerplate']}")
    print(f"Odbačeno (nepovezane vijesti / nizak skor):   {stats['failed_coherence']}")
    print(
        f"Odbačeno (ispod {min_portals} portala nakon {max_window_hours}h):        "
        f"{stats['less_than_min_portals']}"
    )
    print(f"Pojedinačnih uljeza izbačeno iz lanaca:       {stats['pruned_outliers']}")
    print("-" * 75)
    print(f"KONAČAN BROJ ČISTIH KASKADA (>= {min_portals} portala):   {len(clean_cascades)}")
    print(f"Sačuvano u: {output_path}")
    print("=" * 75)

    if clean_cascades and num_samples > 0:
        rng = random.Random(seed)
        chosen = rng.sample(clean_cascades, min(num_samples, len(clean_cascades)))
        print(f"\nNASUMIČNA PROVJERA {len(chosen)} ČISTIH KASKADA:")
        for sample in chosen:
            print(
                f"\nKaskada #{sample['cascade_id']} "
                f"({sample['num_portals']} portala | {sample['origin_time']}):"
            )
            for item in sample["chain"]:
                print(
                    f"  [{item['step']}] {item['portal_id']} "
                    f"(+{item['delay_minutes']} min | coh={item['coherence_score']}): "
                    f"{item['title']}"
                )

    if rejected_examples:
        print("\n" + "-" * 75)
        print("PRIMJERI ODBAČENIH NETAČNIH KASKADA (za provjeru):")
        for bad in rejected_examples:
            print(f"\nOdbačena kaskada #{bad['cascade_id']}:")
            for item in bad["chain"][:5]:
                print(f"  - {item['portal_id']}: {item['title']}")


def main() -> None:
    args = parse_args()

    raw_cascades, unique_articles = load_cascades(args.input)
    if not raw_cascades:
        print("Ulazni fajl je prazan. Nema kaskada za čišćenje.")
        return

    article_ids, aid_to_idx, embeddings = compute_embeddings(
        unique_articles=unique_articles,
        model_name=args.model,
        snippet_len=args.snippet_len,
        batch_size=args.batch_size,
    )

    lexical_cache = {
        aid: extract_lexical_features(
            unique_articles[aid]["title"],
            unique_articles[aid]["text"],
            snippet_len=args.snippet_len,
        )
        for aid in article_ids
    }

    clean_cascades, rejected_examples, stats = filter_cascades(
        raw_cascades=raw_cascades,
        aid_to_idx=aid_to_idx,
        embeddings=embeddings,
        lexical_cache=lexical_cache,
        sem_threshold_medoid=args.sem_threshold_medoid,
        sem_threshold_support=args.sem_threshold_support,
        min_support=args.min_support,
        min_shared_stems=args.min_shared_stems,
        max_window_hours=args.max_window_hours,
        min_portals=args.min_portals,
        num_rejected=args.num_rejected,
    )

    save_cascades(clean_cascades, args.output)
    print_report(
        total_input=len(raw_cascades),
        clean_cascades=clean_cascades,
        rejected_examples=rejected_examples,
        stats=stats,
        output_path=args.output,
        min_portals=args.min_portals,
        max_window_hours=args.max_window_hours,
        num_samples=args.num_samples,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
"""Evaluacija očuvanja i gubitka informacija za Model 4 (paraphrase-multilingual-mpnet-base-v2).

Učitava verificirane kaskade iz cascades_5plus_clean.jsonl, odvojeno enkodira
pune članke i naslove (uz keširanje embeddinga), kalibriše osnovni šum modela na
nasumičnim parovima članaka, računa metrike propagacije po koracima, portalima i
jeziku te snima rezultate u CSV i JSON formatu u results/ folder. Ako u results/
postoje rezultati bar 2 modela, ispisuje i njihovo poređenje.


"""

from __future__ import annotations

import argparse
import gc
import json
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
DEFAULT_MODEL_KEY = "mpnet"
DEFAULT_MODEL_NUM = 4

EN_WORDS = {
    "the", "and", "of", "to", "in", "is", "for", "on", "with", "that", "was", "said", "by", "at",
    "from", "has", "will",
}
BCMS_WORDS = {
    "je", "i", "u", "na", "da", "se", "za", "od", "su", "sa", "koji", "nije", "kao", "što", "sto",
    "će", "ce", "iz", "bi",
}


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
        description="Evaluacija propagacije i gubitka informacija (Model 4: MPNet)."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("cascades_5plus_clean.jsonl"),
        help="Putanja do ulaznog JSONL fajla (podrazumijevano: cascades_5plus_clean.jsonl).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Folder za snimanje rezultata i keša (podrazumijevano: results).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"Hugging Face ID modela; uz drugi model promijeni i --model-key (podrazumijevano: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--model-key",
        type=str,
        default=DEFAULT_MODEL_KEY,
        help=f"Kratki prefiks za kolone i nazive fajlova (podrazumijevano: {DEFAULT_MODEL_KEY}).",
    )
    parser.add_argument(
        "--model-num",
        type=int,
        default=DEFAULT_MODEL_NUM,
        help=f"Redni broj modela u nazivima izlaznih fajlova (podrazumijevano: {DEFAULT_MODEL_NUM}).",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=512,
        help="Maksimalan broj tokena po tekstu; duži članci se režu (podrazumijevano: 512).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Veličina batch-a za pune tekstove (podrazumijevano: 64 CUDA / 32 MPS / 16 CPU).",
    )
    parser.add_argument(
        "--num-random-pairs",
        type=int,
        default=3000,
        help="Broj nasumičnih parova za kalibraciju šuma modela (podrazumijevano: 3000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed za ponovljiv izbor nasumičnih parova (podrazumijevano: 42).",
    )
    parser.add_argument(
        "--max-step",
        type=int,
        default=7,
        help="Maksimalni korak propagacije u zbirnoj tabeli (podrazumijevano: 7).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Broj ekstremnih kaskada za ispis u izvještaju (podrazumijevano: 3).",
    )
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Ignoriši keš i ponovo izračunaj embeddinge (npr. ako su se tekstovi promijenili).",
    )
    return parser.parse_args()


def load_cascades(input_path: Path) -> tuple[list[dict], dict[int, dict[str, str]]]:
    """Učitava čiste kaskade i izdvaja mapu jedinstvenih članaka."""
    if not input_path.exists():
        raise FileNotFoundError(f"Ulazni fajl nije pronađen: {input_path.resolve()}")

    print(f"1/6 Učitavanje kaskada iz: {input_path}")
    cascades: list[dict] = []
    unique_articles: dict[int, dict[str, str]] = {}

    with input_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            cascade = json.loads(line)
            if not cascade.get("chain"):
                continue
            cascades.append(cascade)
            for item in cascade["chain"]:
                aid = item["article_id"]
                if aid not in unique_articles:
                    unique_articles[aid] = {
                        "title": (item.get("title") or "").strip(),
                        "text": (item.get("text") or "").strip(),
                    }

    return cascades, unique_articles


def detect_lang(text: str) -> str:
    """Heuristička detekcija jezika: udio čestih engleskih naspram čestih BCMS riječi.

    Služi samo da se izdvoje parovi kod kojih je izvorni članak na engleskom, a
    preneseni na lokalnom jeziku (ili obrnuto).
    """
    toks = re.findall(r"[a-zA-ZčćžšđČĆŽŠĐ]+", text[:2000].lower())
    en = sum(t in EN_WORDS for t in toks)
    bcms = sum(t in BCMS_WORDS for t in toks)
    return "en" if en > bcms else "bcms"


def compute_truncation_stats(
    model: SentenceTransformer, texts: list[str], max_seq_length: int
) -> dict[str, float]:
    """Mjeri dužinu članaka u tokenima i udio članaka koje model reže."""
    tok_lens = np.array(
        [
            len(model.tokenizer(t, add_special_tokens=True, truncation=False)["input_ids"])
            for t in tqdm(texts, desc="Tokenizacija")
        ]
    )
    stats = {
        "tokens_median": float(np.median(tok_lens)),
        "tokens_p90": float(np.percentile(tok_lens, 90)),
        "pct_over_512": round(float((tok_lens > 512).mean() * 100), 2),
        "pct_over_max_seq": round(float((tok_lens > max_seq_length).mean() * 100), 2),
    }
    print(
        f"    Dužina članaka u tokenima: medijan {stats['tokens_median']:.0f}, "
        f"P90 {stats['tokens_p90']:.0f}"
    )
    print(f"    Članaka dužih od {max_seq_length} tokena (model ih reže): {stats['pct_over_max_seq']}%")
    return stats


def compute_embeddings(
    unique_articles: dict[int, dict[str, str]],
    model_name: str,
    model_key: str,
    max_seq_length: int,
    batch_size: int | None,
    cache_dir: Path,
    recompute: bool,
) -> tuple[dict[int, int], np.ndarray, np.ndarray, dict[str, float]]:
    """Enkodira pune članke i naslove posebno, ili ih učitava iz keša ako postoji."""
    device = get_device()
    if batch_size is not None:
        text_batch_size = batch_size
    elif device == "cuda":
        text_batch_size = 64
    elif device == "mps":
        text_batch_size = 32
    else:
        text_batch_size = 16
    title_batch_size = min(256, text_batch_size * 4)

    print(f"\n2/6 Učitavanje modela {model_name}...")
    model = SentenceTransformer(model_name, device=device)
    model.max_seq_length = max_seq_length
    print(
        f"    Aktivni uređaj: {device} | max_seq_length: {max_seq_length} "
        f"| batch_size: {text_batch_size} (tekstovi), {title_batch_size} (naslovi)"
    )
    if device == "cuda":
        model.half()

    article_ids = list(unique_articles.keys())
    aid_to_idx = {aid: i for i, aid in enumerate(article_ids)}
    str_ids = [str(aid) for aid in article_ids]

    full_texts = [
        f"{unique_articles[aid]['title']}. {unique_articles[aid]['text']}"
        for aid in article_ids
    ]
    only_titles = [unique_articles[aid]["title"] for aid in article_ids]

    trunc_stats = compute_truncation_stats(model, full_texts, max_seq_length)

    cache_dir.mkdir(parents=True, exist_ok=True)
    full_cache = cache_dir / f"{model_key}_full_{max_seq_length}.npy"
    title_cache = cache_dir / f"{model_key}_title.npy"
    ids_cache = cache_dir / f"{model_key}_ids.json"
    cache_ok = (
        not recompute
        and full_cache.exists()
        and title_cache.exists()
        and ids_cache.exists()
        and json.loads(ids_cache.read_text(encoding="utf-8")) == str_ids
    )

    if cache_ok:
        print("    Učitavanje embeddinga iz keša...")
        full_embs = np.load(full_cache)
        title_embs = np.load(title_cache)
    else:
        print("    Kodiranje punih članaka (naslov + tijelo teksta)...")
        full_embs = model.encode(
            full_texts,
            batch_size=text_batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)

        print("    Kodiranje isključivo naslova (za analizu mutacije naslova)...")
        title_embs = model.encode(
            only_titles,
            batch_size=title_batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)

        np.save(full_cache, full_embs)
        np.save(title_cache, title_embs)
        ids_cache.write_text(json.dumps(str_ids), encoding="utf-8")

    # fp16 zaokruživanje -> ponovo normalizujemo u fp32, da sličnost članka sa samim sobom bude 1
    full_embs /= np.linalg.norm(full_embs, axis=1, keepdims=True)
    title_embs /= np.linalg.norm(title_embs, axis=1, keepdims=True)

    del model, full_texts, only_titles
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    return aid_to_idx, full_embs, title_embs, trunc_stats


def calibrate_baseline(
    full_embs: np.ndarray, title_embs: np.ndarray, num_pairs: int, seed: int
) -> tuple[float, float, float]:
    """Mjeri prosječnu sličnost (i std) na nasumičnim parovima članaka i naslova."""
    n_art = full_embs.shape[0]
    if n_art < 2:
        raise ValueError("Za kalibraciju su potrebna najmanje 2 različita članka.")

    print(f"\n3/6 Kalibracija modela na {num_pairs} nasumičnih parova članaka...")
    rng = np.random.default_rng(seed)
    idx_a = rng.integers(0, n_art, size=num_pairs)
    idx_b = rng.integers(0, n_art, size=num_pairs)
    valid_mask = idx_a != idx_b
    idx_a, idx_b = idx_a[valid_mask], idx_b[valid_mask]
    random_sims = np.sum(full_embs[idx_a] * full_embs[idx_b], axis=1)
    random_title_sims = np.sum(title_embs[idx_a] * title_embs[idx_b], axis=1)

    baseline_sim = float(np.mean(random_sims))
    baseline_std = float(np.std(random_sims, ddof=1))
    baseline_title_sim = float(np.mean(random_title_sims))
    print(
        f"    Prosječna sličnost nepovezanih vijesti (šum modela): "
        f"{baseline_sim:.4f} (std={baseline_std:.4f})"
    )
    print(f"    Prosječna sličnost nepovezanih naslova:              {baseline_title_sim:.4f}")
    return baseline_sim, baseline_std, baseline_title_sim


def evaluate_cascades(
    cascades: list[dict],
    art_lang: dict[int, str],
    aid_to_idx: dict[int, int],
    full_embs: np.ndarray,
    title_embs: np.ndarray,
    baseline_sim: float,
    baseline_std: float,
    model_key: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Računa sličnosti, sirovi i kalibrisani pad, z-skor iznad šuma i mutaciju naslova.

    Z-skor pokazuje koliko je standardnih devijacija sličnost para iznad prosjeka
    nasumičnih parova, pa se može porediti između modela sa različitim šumom.
    """
    print("\n4/6 Računanje metrika po koracima...")
    rows: list[dict] = []
    cascade_summaries: list[dict] = []
    denom = max(1.0 - baseline_sim, 1e-6)

    for cascade in tqdm(cascades, desc="Evaluacija kaskada"):
        cid = cascade["cascade_id"]
        chain = cascade["chain"]
        origin = chain[0]
        orig_idx = aid_to_idx[origin["article_id"]]
        orig_len = max(len(origin.get("text") or ""), 1)
        orig_lang = art_lang[origin["article_id"]]

        step_losses_cal: list[float] = []

        for pos, item in enumerate(chain):
            curr_idx = aid_to_idx[item["article_id"]]
            prev_idx = aid_to_idx[chain[pos - 1]["article_id"]] if pos > 0 else orig_idx

            sim_origin = float(np.dot(full_embs[orig_idx], full_embs[curr_idx]))
            sim_prev = float(np.dot(full_embs[prev_idx], full_embs[curr_idx]))
            title_sim_origin = float(np.dot(title_embs[orig_idx], title_embs[curr_idx]))

            raw_loss_pct = max(0.0, (1.0 - sim_origin) * 100.0)
            cal_loss_pct = float(np.clip((1.0 - sim_origin) / denom, 0.0, 1.0) * 100.0)
            z_above_noise = (sim_origin - baseline_sim) / baseline_std
            title_drift_gap = round((sim_origin - title_sim_origin) * 100.0, 2)

            rows.append(
                {
                    "cascade_id": cid,
                    "num_portals": cascade["num_portals"],
                    "step": item["step"],
                    "is_last": int(pos == len(chain) - 1),
                    "origin_portal": origin["portal_id"],
                    "portal_id": item["portal_id"],
                    "delay_minutes": item["delay_minutes"],
                    "len_ratio": round(len(item.get("text") or "") / orig_len, 3),
                    "cross_lingual": int(art_lang[item["article_id"]] != orig_lang),
                    f"{model_key}_sim_origin": round(sim_origin, 5),
                    f"{model_key}_sim_prev": round(sim_prev, 5),
                    f"{model_key}_raw_loss_pct": round(raw_loss_pct, 3),
                    f"{model_key}_cal_loss_pct": round(cal_loss_pct, 3),
                    f"{model_key}_z_above_noise": round(z_above_noise, 3),
                    f"{model_key}_title_sim_origin": round(title_sim_origin, 5),
                    f"{model_key}_title_drift_gap": title_drift_gap,
                }
            )

            if pos > 0:
                step_losses_cal.append(cal_loss_pct)

        mean_chain_cal = float(np.mean(step_losses_cal)) if step_losses_cal else 0.0
        std_chain_cal = float(np.std(step_losses_cal, ddof=1)) if len(step_losses_cal) > 1 else 0.0
        last = rows[-1]

        cascade_summaries.append(
            {
                "cascade_id": cid,
                "origin_portal": origin["portal_id"],
                "last_portal": chain[-1]["portal_id"],
                "origin_title": origin.get("title") or "",
                "last_title": chain[-1].get("title") or "",
                "total_duration_min": chain[-1]["delay_minutes"],
                "final_cross_lingual": last["cross_lingual"],
                "final_sim_origin": last[f"{model_key}_sim_origin"],
                "final_raw_loss_pct": last[f"{model_key}_raw_loss_pct"],
                "final_cal_loss_pct": last[f"{model_key}_cal_loss_pct"],
                "final_z_above_noise": last[f"{model_key}_z_above_noise"],
                "mean_chain_cal_loss_pct": round(mean_chain_cal, 3),
                "std_chain_cal_loss_pct": round(std_chain_cal, 3),
                "final_title_drift_gap": last[f"{model_key}_title_drift_gap"],
            }
        )

    return pd.DataFrame(rows), pd.DataFrame(cascade_summaries)


def save_and_print_report(
    df_res: pd.DataFrame,
    df_casc: pd.DataFrame,
    results_dir: Path,
    model_key: str,
    model_hf_name: str,
    model_num: int,
    max_seq_length: int,
    trunc_stats: dict[str, float],
    baseline_sim: float,
    baseline_std: float,
    baseline_title_sim: float,
    max_step: int,
    top_k: int,
) -> None:
    """Snima CSV/JSON fajlove i ispisuje detaljan statistički izvještaj."""
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / f"eval_model_{model_num}_{model_key}.csv"
    casc_csv_path = results_dir / f"cascades_model_{model_num}_{model_key}.csv"
    json_path = results_dir / f"summary_model_{model_num}_{model_key}.json"

    df_res.to_csv(csv_path, index=False, encoding="utf-8")
    df_casc.to_csv(casc_csv_path, index=False, encoding="utf-8")

    print("\n" + "=" * 125)
    print(f"5/6 IZVJEŠTAJ ZA MODEL {model_num}: {model_hf_name} ({len(df_casc)} kaskada)")
    print("=" * 125)

    # A) Propagacija po koracima
    step_df = (
        df_res[df_res["step"] <= max_step]
        .groupby("step")
        .agg(
            broj_clanaka=("cascade_id", "count"),
            prosj_kasnjenje_min=("delay_minutes", "mean"),
            sim_origin_mean=(f"{model_key}_sim_origin", "mean"),
            sim_origin_std=(f"{model_key}_sim_origin", "std"),
            raw_loss_mean=(f"{model_key}_raw_loss_pct", "mean"),
            raw_loss_std=(f"{model_key}_raw_loss_pct", "std"),
            cal_loss_mean=(f"{model_key}_cal_loss_pct", "mean"),
            cal_loss_std=(f"{model_key}_cal_loss_pct", "std"),
            z_mean=(f"{model_key}_z_above_noise", "mean"),
            title_sim_mean=(f"{model_key}_title_sim_origin", "mean"),
            omjer_duzine=("len_ratio", "mean"),
        )
        .reset_index()
    )

    print("\nA) GUBITAK INFORMACIJE PO KORACIMA PROPAGACIJE (P1 -> Pk):")
    print(
        f"{'Korak':<6} | {'Uzorak':>6} | {'Kašnjenje':>10} | {'Sličnost (mean±std)':>21} | "
        f"{'Sirovi pad %':>13} | {'Kalibr. pad % (mean±std)':>25} | {'z iznad šuma':>12} | "
        f"{'Slič. naslova':>13}"
    )
    print("-" * 125)
    for _, r in step_df.iterrows():
        print(
            f"P{int(r['step']):<5} | {int(r['broj_clanaka']):>6} | {r['prosj_kasnjenje_min']:>7.1f} m | "
            f"{r['sim_origin_mean']:.4f} ± {r['sim_origin_std']:.4f} | "
            f"{r['raw_loss_mean']:>11.2f}% | "
            f"{r['cal_loss_mean']:>9.2f}% ± {r['cal_loss_std']:>6.2f}% | "
            f"{r['z_mean']:>12.2f} | "
            f"{r['title_sim_mean']:>13.4f}"
        )

    # B) Ukupni bilans P1 -> P_last
    print("\nB) UKUPNI BILANS OD IZVORNOG (P1) DO POSLJEDNJEG PORTALA U LANCU (P_last):")
    print(
        f"  Prosječna sličnost P1 -> P_last:          "
        f"{df_casc['final_sim_origin'].mean():.4f} (std = {df_casc['final_sim_origin'].std():.4f})"
    )
    print(
        f"  Prosječni sirovi pad informacije:         "
        f"{df_casc['final_raw_loss_pct'].mean():.2f}% (std = {df_casc['final_raw_loss_pct'].std():.2f}%)"
    )
    print(
        f"  Prosječni kalibrisani pad informacije:    "
        f"{df_casc['final_cal_loss_pct'].mean():.2f}% (std = {df_casc['final_cal_loss_pct'].std():.2f}%)"
    )
    print(
        f"  Prosječni z-skor iznad šuma:              "
        f"{df_casc['final_z_above_noise'].mean():.2f} (std = {df_casc['final_z_above_noise'].std():.2f})"
    )
    print(
        f"  Unutar-lančana std. devijacija gubitka:   "
        f"{df_casc['std_chain_cal_loss_pct'].mean():.2f}%"
    )

    # C) Ponašanje po portalima kada prenose vijest (korak >= 2)
    transmitters = (
        df_res[df_res["step"] > 1]
        .groupby("portal_id")
        .agg(
            broj_prenosa=("cascade_id", "count"),
            prosj_kasnjenje_min=("delay_minutes", "mean"),
            sim_mean=(f"{model_key}_sim_origin", "mean"),
            sim_std=(f"{model_key}_sim_origin", "std"),
            cal_loss_mean=(f"{model_key}_cal_loss_pct", "mean"),
            cal_loss_std=(f"{model_key}_cal_loss_pct", "std"),
            title_drift_mean=(f"{model_key}_title_drift_gap", "mean"),
            len_ratio_mean=("len_ratio", "mean"),
        )
        .sort_values("cal_loss_mean")
    )

    print("\nC) ANALIZA PO PORTALIMA KADA PRENOSE VIJEST (od najmanjeg do najvećeg gubitka):")
    print(
        f"{'Portal':<10} | {'Prenosa':>7} | {'Kašnjenje':>10} | {'Sličnost (mean±std)':>21} | "
        f"{'Kalibr. pad % (mean±std)':>25} | {'Mutacija naslova':>16} | {'Omjer dužine':>12}"
    )
    print("-" * 116)
    for pid, r in transmitters.iterrows():
        print(
            f"{pid:<10} | {int(r['broj_prenosa']):>7} | {r['prosj_kasnjenje_min']:>7.1f} m | "
            f"{r['sim_mean']:.4f} ± {r['sim_std']:.4f} | "
            f"{r['cal_loss_mean']:>9.2f}% ± {r['cal_loss_std']:>6.2f}% | "
            f"{r['title_drift_mean']:>14.2f}% | "
            f"{r['len_ratio_mean']:>11.2f}x"
        )

    # D) Najveći gubitak informacije
    print(f"\nD) TOP {top_k} KASKADE SA NAJVEĆIM GUBITKOM INFORMACIJE (P1 -> P_last):")
    for _, ex in df_casc.sort_values("final_cal_loss_pct", ascending=False).head(top_k).iterrows():
        print(
            f"  Kaskada #{int(ex['cascade_id'])} | {ex['origin_portal']} -> {ex['last_portal']} | "
            f"Kalibr. pad: {ex['final_cal_loss_pct']:.1f}% (sirovi: {ex['final_raw_loss_pct']:.1f}%) | "
            f"različit jezik: {'da' if ex['final_cross_lingual'] else 'ne'}"
        )
        print(f"    [P1]   {ex['origin_title']}")
        print(f"    [Last] {ex['last_title']}")

    # E) Najveća mutacija naslova
    print(f"\nE) TOP {top_k} KASKADE SA NAJVEĆOM MUTACIJOM NASLOVA (tekst sličan, naslov promijenjen):")
    for _, ex in df_casc.sort_values("final_title_drift_gap", ascending=False).head(top_k).iterrows():
        print(
            f"  Kaskada #{int(ex['cascade_id'])} | {ex['origin_portal']} -> {ex['last_portal']} | "
            f"Jaz naslov-tekst: {ex['final_title_drift_gap']:.1f}%"
        )
        print(f"    [P1]   {ex['origin_title']}")
        print(f"    [Last] {ex['last_title']}")

    # F) Uticaj jezika: da li model "kažnjava" prevod
    lang_df = (
        df_res[df_res["step"] > 1]
        .groupby("cross_lingual")
        .agg(
            parova=("cascade_id", "count"),
            sim_mean=(f"{model_key}_sim_origin", "mean"),
            cal_loss_mean=(f"{model_key}_cal_loss_pct", "mean"),
            z_mean=(f"{model_key}_z_above_noise", "mean"),
        )
    )
    same_lang_casc = df_casc[df_casc["final_cross_lingual"] == 0]

    print("\nF) ISTI JEZIK vs. RAZLIČIT JEZIK (izvor EN, prenos BCMS ili obrnuto):")
    for cross_lingual, r in lang_df.iterrows():
        label = "različit jezik" if cross_lingual else "isti jezik"
        print(
            f"  {label:<14} | parova: {int(r['parova']):>6} | sličnost: {r['sim_mean']:.4f} | "
            f"kalibr. pad: {r['cal_loss_mean']:.2f}% | z: {r['z_mean']:.2f}"
        )
    print(
        f"  Kalibr. pad P1 -> P_last samo za kaskade bez promjene jezika: "
        f"{same_lang_casc['final_cal_loss_pct'].mean():.2f}% (n = {len(same_lang_casc)})"
    )

    summary_payload = {
        "model_key": model_key,
        "model_hf_name": model_hf_name,
        "max_seq_length": max_seq_length,
        "truncation_stats": trunc_stats,
        "baseline_random_sim": baseline_sim,
        "baseline_random_std": baseline_std,
        "baseline_random_title_sim": baseline_title_sim,
        "p1_to_plast_sim_mean": round(float(df_casc["final_sim_origin"].mean()), 5),
        "p1_to_plast_sim_std": round(float(df_casc["final_sim_origin"].std()), 5),
        "p1_to_plast_raw_loss_mean": round(float(df_casc["final_raw_loss_pct"].mean()), 3),
        "p1_to_plast_raw_loss_std": round(float(df_casc["final_raw_loss_pct"].std()), 3),
        "p1_to_plast_cal_loss_mean": round(float(df_casc["final_cal_loss_pct"].mean()), 3),
        "p1_to_plast_cal_loss_std": round(float(df_casc["final_cal_loss_pct"].std()), 3),
        "p1_to_plast_z_mean": round(float(df_casc["final_z_above_noise"].mean()), 3),
        "p1_to_plast_cal_loss_same_lang_mean": round(
            float(same_lang_casc["final_cal_loss_pct"].mean()), 3
        ),
        "within_chain_std_mean": round(float(df_casc["std_chain_cal_loss_pct"].mean()), 3),
        "step_curve": step_df.to_dict(orient="records"),
        "portal_stats": transmitters.reset_index().to_dict(orient="records"),
        "lang_stats": lang_df.reset_index().to_dict(orient="records"),
    }

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(summary_payload, f, ensure_ascii=False, indent=2, default=float)

    print(
        f"\nSvi rezultati za Model {model_num} sačuvani u:"
        f"\n  - {csv_path}\n  - {casc_csv_path}\n  - {json_path}"
    )


def compare_models(results_dir: Path) -> None:
    """Poredi sve modele čiji su eval_model_*.csv fajlovi u results/ folderu.

    Nivo: prosječni kalibrisani pad po modelu. Rang: Spearmanova korelacija gubitka
    po kaskadi. Portali: da li modeli daju isti redoslijed portala.
    """
    print("\n6/6 Poređenje sa ostalim modelima...")
    last_steps: dict[str, pd.DataFrame] = {}
    portal_ranks: dict[str, pd.Series] = {}

    for path in sorted(results_dir.glob("eval_model_*_*.csv")):
        match = re.fullmatch(r"eval_model_\d+_(.+)\.csv", path.name)
        if match is None:
            continue
        key = match.group(1)
        df = pd.read_csv(path)
        last_steps[key] = df[df["is_last"] == 1].set_index("cascade_id")[
            [f"{key}_cal_loss_pct", f"{key}_sim_origin"]
        ]
        portal_ranks[key] = (
            df[df["step"] > 1].groupby("portal_id")[f"{key}_cal_loss_pct"].mean().rank().astype(int)
        )

    if len(last_steps) < 2:
        print(f"    Za poređenje su potrebna bar 2 modela u {results_dir}.")
        return

    keys = list(last_steps)
    merged = pd.concat(last_steps.values(), axis=1, join="inner")

    print("\nNIVO: kalibrisani pad P1 -> P_last po modelu")
    for key in keys:
        s = merged[f"{key}_cal_loss_pct"]
        print(f"  {key:<10} {s.mean():6.2f}% ± {s.std():5.2f}%")

    print("\nRANG: Spearman korelacija gubitka po kaskadi (P1 -> P_last)")
    corr = merged[[f"{key}_cal_loss_pct" for key in keys]].corr(method="spearman")
    corr.index = corr.columns = keys
    print(corr.round(3).to_string())

    top_n = max(1, int(len(merged) * 0.10))
    top_sets = {key: set(merged[f"{key}_cal_loss_pct"].nlargest(top_n).index) for key in keys}
    print(f"\nPresjek top 10 % kaskada sa najvećim gubitkom ({top_n} kaskada):")
    for a, b in combinations(keys, 2):
        print(f"  {a} vs {b}: {len(top_sets[a] & top_sets[b]) / top_n * 100:.1f}%")

    print("\nPORTALI: rang portala po prosječnom kalibrisanom padu (1 = najmanji gubitak)")
    print(pd.DataFrame(portal_ranks).to_string())

    comparison_path = results_dir / "comparison_models_last_step.csv"
    merged.reset_index().to_csv(comparison_path, index=False, encoding="utf-8")
    print(f"\nPoređenje sačuvano u: {comparison_path}")


def main() -> None:
    args = parse_args()

    cascades, unique_articles = load_cascades(args.input)
    if not cascades:
        print("Ulazni fajl je prazan. Nema kaskada za evaluaciju.")
        return

    art_lang = {aid: detect_lang(f"{a['title']} {a['text']}") for aid, a in unique_articles.items()}
    n_en = sum(lang == "en" for lang in art_lang.values())
    print(
        f"    Učitano {len(cascades)} kaskada | "
        f"Jedinstvenih članaka: {len(unique_articles)} | Na engleskom: {n_en}"
    )

    aid_to_idx, full_embs, title_embs, trunc_stats = compute_embeddings(
        unique_articles=unique_articles,
        model_name=args.model,
        model_key=args.model_key,
        max_seq_length=args.max_seq_length,
        batch_size=args.batch_size,
        cache_dir=args.results_dir / "emb_cache",
        recompute=args.recompute,
    )

    baseline_sim, baseline_std, baseline_title_sim = calibrate_baseline(
        full_embs=full_embs,
        title_embs=title_embs,
        num_pairs=args.num_random_pairs,
        seed=args.seed,
    )

    df_res, df_casc = evaluate_cascades(
        cascades=cascades,
        art_lang=art_lang,
        aid_to_idx=aid_to_idx,
        full_embs=full_embs,
        title_embs=title_embs,
        baseline_sim=baseline_sim,
        baseline_std=baseline_std,
        model_key=args.model_key,
    )

    save_and_print_report(
        df_res=df_res,
        df_casc=df_casc,
        results_dir=args.results_dir,
        model_key=args.model_key,
        model_hf_name=args.model,
        model_num=args.model_num,
        max_seq_length=args.max_seq_length,
        trunc_stats=trunc_stats,
        baseline_sim=baseline_sim,
        baseline_std=baseline_std,
        baseline_title_sim=baseline_title_sim,
        max_step=args.max_step,
        top_k=args.top_k,
    )

    compare_models(args.results_dir)


if __name__ == "__main__":
    main()

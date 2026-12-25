"""Evaluacija očuvanja i gubitka informacija za Model 6 (Qwen/Qwen3-Embedding-0.6B).

Učitava verificirane kaskade iz cascades_5plus_clean.jsonl, odvojeno enkodira
tekstove i naslove, kalibriše osnovni šum modela na nasumičnim parovima
nepovezanih članaka, računa metrike propagacije po koracima i portalima te
snima rezultate u CSV i JSON formatu u results/ folder.

Tekst članka se dijeli na dijelove od --chunk-words riječi (podrazumijevano 150),
dijelovi se enkodiraju zasebno, a vektori se usrednjavaju u vektor članka.
Sa --chunk-words 0 enkodira se "naslov. tekst" odjednom (skraćeno na max-seq-length).
Qwen3-Embedding ne traži prefiks ispred teksta.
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

DEFAULT_MODEL = "Qwen/Qwen3-Embedding-0.6B"
DEFAULT_MODEL_KEY = "qwen3"
DEFAULT_MODEL_NUM = 6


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
        description="Evaluacija propagacije i gubitka informacija (Model 6: Qwen3-Embedding-0.6B)."
    )
    parser.add_argument("--input", type=Path, default=Path("cascades_5plus_clean.jsonl"),
                        help="Putanja do ulaznog JSONL fajla (podrazumijevano: cascades_5plus_clean.jsonl).")
    parser.add_argument("--results-dir", type=Path, default=Path("results"),
                        help="Folder za snimanje CSV i JSON rezultata (podrazumijevano: results).")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL,
                        help=f"Hugging Face ID modela (podrazumijevano: {DEFAULT_MODEL}).")
    parser.add_argument("--model-key", type=str, default=DEFAULT_MODEL_KEY,
                        help=f"Kratki prefiks za kolone i nazive fajlova (podrazumijevano: {DEFAULT_MODEL_KEY}).")
    parser.add_argument("--model-num", type=int, default=DEFAULT_MODEL_NUM,
                        help=f"Redni broj modela u nazivima izlaznih fajlova (podrazumijevano: {DEFAULT_MODEL_NUM}).")
    parser.add_argument("--max-seq-length", type=int, default=512,
                        help="Maksimalan broj tokena po tekstu (podrazumijevano: 512).")
    parser.add_argument("--chunk-words", type=int, default=150,
                        help="Dužina dijela teksta u riječima; 0 = bez dijeljenja (podrazumijevano: 150).")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Veličina batch-a za tekstove (podrazumijevano: 32 CUDA / 32 MPS / 16 CPU).")
    parser.add_argument("--num-random-pairs", type=int, default=20000,
                        help="Broj nasumičnih parova za kalibraciju šuma modela (podrazumijevano: 20000).")
    parser.add_argument("--seed", type=int, default=0,
                        help="Seed za ponovljiv izbor nasumičnih parova (podrazumijevano: 0).")
    parser.add_argument("--max-step", type=int, default=7,
                        help="Maksimalni korak propagacije u zbirnoj tabeli (podrazumijevano: 7).")
    parser.add_argument("--top-k", type=int, default=3,
                        help="Broj ekstremnih kaskada za ispis u izvještaju (podrazumijevano: 3).")
    parser.add_argument("--cache-dir", type=Path, default=None,
                        help="Folder za keširanje embeddinga; ako postoje, ponovo se ne računaju.")
    return parser.parse_args()


def load_cascades(input_path: Path) -> tuple[list[dict], dict[int, dict[str, str]]]:
    """Učitava čiste kaskade i izdvaja mapu jedinstvenih članaka."""
    if not input_path.exists():
        raise FileNotFoundError(f"Ulazni fajl nije pronađen: {input_path.resolve()}")

    print(f"1/5 Učitavanje kaskada iz: {input_path}")
    cascades: list[dict] = []
    unique_articles: dict[int, dict[str, str]] = {}

    with input_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            cascade = json.loads(line)
            cascades.append(cascade)
            for item in cascade["chain"]:
                aid = item["article_id"]
                if aid not in unique_articles:
                    unique_articles[aid] = {
                        "title": (item.get("title") or "").strip(),
                        "text": (item.get("text") or "").strip(),
                    }

    print(f"    Učitano {len(cascades)} kaskada | Jedinstvenih članaka za enkodiranje: {len(unique_articles)}")
    return cascades, unique_articles


def make_chunks(text: str, n: int) -> list[str]:
    words = text.split()
    return [" ".join(words[i:i + n]) for i in range(0, max(len(words), 1), n)] or [""]


def compute_embeddings(
    unique_articles: dict[int, dict[str, str]],
    model_name: str,
    max_seq_length: int,
    chunk_words: int,
    batch_size: int | None,
    cache_dir: Path | None,
    model_key: str,
) -> tuple[list[int], dict[int, int], np.ndarray, np.ndarray]:
    """Enkodira tekstove i naslove posebno, uz L2 normalizaciju vektora."""
    article_ids = list(unique_articles.keys())
    aid_to_idx = {aid: i for i, aid in enumerate(article_ids)}

    if cache_dir is not None:
        f_text = cache_dir / f"emb_{model_key}_text.npy"
        f_title = cache_dir / f"emb_{model_key}_title.npy"
        if f_text.exists() and f_title.exists():
            full_embs = np.load(f_text).astype(np.float32)
            title_embs = np.load(f_title).astype(np.float32)
            if full_embs.shape[0] == len(article_ids):
                print(f"\n2/5 Embeddinzi učitani iz keša: {cache_dir}")
                return article_ids, aid_to_idx, full_embs, title_embs

    device = get_device()
    if batch_size is not None:
        text_batch_size = batch_size
    elif device in ("cuda", "mps"):
        text_batch_size = 32
    else:
        text_batch_size = 16

    print(
        f"\n2/5 Učitavanje modela {model_name} "
        f"(uređaj: {device}, max_seq_length: {max_seq_length}, batch_size: {text_batch_size}, "
        f"dijelovi: {chunk_words or 'bez'})..."
    )
    model = SentenceTransformer(model_name, device=device)
    model.max_seq_length = max_seq_length
    if device == "cuda":
        model.half()

    only_titles = [unique_articles[aid]["title"] for aid in article_ids]

    print("    Kodiranje naslova...")
    title_embs = model.encode(
        only_titles, batch_size=text_batch_size, show_progress_bar=True,
        convert_to_numpy=True, normalize_embeddings=True,
    ).astype(np.float32)

    print("    Kodiranje tekstova članaka...")
    if chunk_words > 0:
        flat: list[str] = []
        owner: list[int] = []
        for k, aid in enumerate(article_ids):
            for ch in make_chunks(unique_articles[aid]["text"], chunk_words):
                flat.append(ch)
                owner.append(k)
        vecs = model.encode(
            flat, batch_size=text_batch_size, show_progress_bar=True,
            convert_to_numpy=True, normalize_embeddings=True,
        ).astype(np.float32)
        full_embs = np.zeros((len(article_ids), vecs.shape[1]), np.float32)
        np.add.at(full_embs, np.array(owner), vecs)
        full_embs /= np.linalg.norm(full_embs, axis=1, keepdims=True) + 1e-9
        print(f"    Dijelova teksta: {len(flat)}")
    else:
        full_texts = [
            f"{unique_articles[aid]['title']}. {unique_articles[aid]['text']}" for aid in article_ids
        ]
        full_embs = model.encode(
            full_texts, batch_size=text_batch_size, show_progress_bar=True,
            convert_to_numpy=True, normalize_embeddings=True,
        ).astype(np.float32)

    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(cache_dir / f"emb_{model_key}_text.npy", full_embs.astype(np.float16))
        np.save(cache_dir / f"emb_{model_key}_title.npy", title_embs.astype(np.float16))

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    return article_ids, aid_to_idx, full_embs, title_embs


def calibrate_baseline(
    full_embs: np.ndarray, title_embs: np.ndarray, num_pairs: int, seed: int
) -> tuple[float, float, np.ndarray, float]:
    """Mjeri prosječnu sličnost i standardnu devijaciju na nasumičnim parovima članaka."""
    n_art = full_embs.shape[0]
    if n_art < 2:
        raise ValueError("Za kalibraciju su potrebna najmanje 2 različita članka.")

    print(f"\n3/5 Kalibracija modela na {num_pairs} nasumičnih parova nepovezanih članaka...")
    rng = np.random.default_rng(seed)
    idx_a = rng.integers(0, n_art, size=num_pairs)
    idx_b = rng.integers(0, n_art, size=num_pairs)
    valid = idx_a != idx_b
    random_sims = np.sum(full_embs[idx_a[valid]] * full_embs[idx_b[valid]], axis=1)
    title_sims = np.sum(title_embs[idx_a[valid]] * title_embs[idx_b[valid]], axis=1)

    baseline_sim = float(np.mean(random_sims))
    baseline_std = float(np.std(random_sims, ddof=1)) if len(random_sims) > 1 else 0.0
    title_baseline = float(np.mean(title_sims))
    print(
        f"    Prosječna sličnost nepovezanih vijesti (šum modela): "
        f"{baseline_sim:.4f} (std={baseline_std:.4f}) | naslovi: {title_baseline:.4f}"
    )
    return baseline_sim, baseline_std, random_sims, title_baseline


def evaluate_cascades(
    cascades: list[dict],
    aid_to_idx: dict[int, int],
    full_embs: np.ndarray,
    title_embs: np.ndarray,
    baseline_sim: float,
    model_key: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Računa sličnosti, sirovi i kalibrisani pad informacije i mutaciju naslova."""
    print("\n4/5 Računanje sličnosti, pada informacije i standardne devijacije po koracima...")
    rows: list[dict] = []
    cascade_summaries: list[dict] = []
    denom = max(1.0 - baseline_sim, 1e-6)

    for cascade in tqdm(cascades, desc="Evaluacija kaskada"):
        chain = cascade.get("chain") or []
        if not chain:
            continue

        cid = cascade["cascade_id"]
        origin = chain[0]
        orig_idx = aid_to_idx[origin["article_id"]]
        orig_len = max(len(origin.get("text") or ""), 1)

        step_losses_cal: list[float] = []

        for pos, item in enumerate(chain):
            curr_idx = aid_to_idx[item["article_id"]]
            prev_idx = aid_to_idx[chain[pos - 1]["article_id"]] if pos > 0 else orig_idx

            # Samopoređenje na P1 je fiksirano na 1.0 da se izbjegne šum zaokruživanja
            if pos == 0 or curr_idx == orig_idx:
                sim_origin = 1.0
                title_sim_origin = 1.0
            else:
                sim_origin = float(np.clip(np.dot(full_embs[orig_idx], full_embs[curr_idx]), -1.0, 1.0))
                title_sim_origin = float(
                    np.clip(np.dot(title_embs[orig_idx], title_embs[curr_idx]), -1.0, 1.0)
                )

            if pos == 0 or curr_idx == prev_idx:
                sim_prev = 1.0
            else:
                sim_prev = float(np.clip(np.dot(full_embs[prev_idx], full_embs[curr_idx]), -1.0, 1.0))

            raw_loss_pct = max(0.0, (1.0 - sim_origin) * 100.0)
            cal_loss_pct = float(np.clip((1.0 - sim_origin) / denom, 0.0, 1.0) * 100.0)
            title_drift_gap = round((sim_origin - title_sim_origin) * 100.0, 2)
            len_ratio = round(len(item.get("text") or "") / orig_len, 3)

            rows.append(
                {
                    "cascade_id": cid,
                    "num_portals": cascade["num_portals"],
                    "step": item["step"],
                    "is_last": int(pos == len(chain) - 1),
                    "origin_portal": origin["portal_id"],
                    "portal_id": item["portal_id"],
                    "delay_minutes": item["delay_minutes"],
                    "len_ratio": len_ratio,
                    f"{model_key}_sim_origin": round(sim_origin, 5),
                    f"{model_key}_sim_prev": round(sim_prev, 5),
                    f"{model_key}_raw_loss_pct": round(raw_loss_pct, 3),
                    f"{model_key}_cal_loss_pct": round(cal_loss_pct, 3),
                    f"{model_key}_title_sim_origin": round(title_sim_origin, 5),
                    f"{model_key}_title_drift_gap": title_drift_gap,
                }
            )

            if pos > 0:
                step_losses_cal.append(cal_loss_pct)

        mean_chain_cal = float(np.mean(step_losses_cal)) if step_losses_cal else 0.0
        std_chain_cal = float(np.std(step_losses_cal, ddof=1)) if len(step_losses_cal) > 1 else 0.0

        cascade_summaries.append(
            {
                "cascade_id": cid,
                "origin_portal": origin["portal_id"],
                "last_portal": chain[-1]["portal_id"],
                "origin_title": origin["title"],
                "last_title": chain[-1]["title"],
                "total_duration_min": chain[-1]["delay_minutes"],
                "final_sim_origin": rows[-1][f"{model_key}_sim_origin"],
                "final_raw_loss_pct": rows[-1][f"{model_key}_raw_loss_pct"],
                "final_cal_loss_pct": rows[-1][f"{model_key}_cal_loss_pct"],
                "mean_chain_cal_loss_pct": round(mean_chain_cal, 3),
                "std_chain_cal_loss_pct": round(std_chain_cal, 3),
                "final_title_drift_gap": rows[-1][f"{model_key}_title_drift_gap"],
            }
        )

    return pd.DataFrame(rows), pd.DataFrame(cascade_summaries)


def separation_stats(df_res: pd.DataFrame, model_key: str, random_sims: np.ndarray) -> tuple[float, float]:
    """d' i AUC između sličnosti povezanih parova (korak > 1) i nasumičnih parova."""
    from sklearn.metrics import roc_auc_score

    rel = df_res.loc[df_res["step"] > 1, f"{model_key}_sim_origin"].to_numpy()
    d = (rel.mean() - random_sims.mean()) / np.sqrt((rel.var() + random_sims.var()) / 2)
    auc = roc_auc_score(
        np.r_[np.ones(len(rel)), np.zeros(len(random_sims))], np.r_[rel, random_sims]
    )
    return float(d), float(auc)


def save_and_print_report(
    df_res: pd.DataFrame,
    df_casc: pd.DataFrame,
    results_dir: Path,
    model_key: str,
    model_hf_name: str,
    model_num: int,
    max_seq_length: int,
    baseline_sim: float,
    baseline_std: float,
    title_baseline: float,
    random_sims: np.ndarray,
    max_step: int,
    top_k: int,
) -> None:
    """Snima CSV/JSON fajlove i ispisuje detaljan statistički izvještaj."""
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / f"eval_model_{model_num}_{model_key}.csv"
    json_path = results_dir / f"summary_model_{model_num}_{model_key}.json"

    df_res.to_csv(csv_path, index=False, encoding="utf-8")

    print("\n" + "=" * 108)
    print(f"5/5 IZVJEŠTAJ ZA MODEL {model_num}: {model_hf_name} ({len(df_casc)} kaskada)")
    print("=" * 108)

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
            title_sim_mean=(f"{model_key}_title_sim_origin", "mean"),
            omjer_duzine=("len_ratio", "mean"),
        )
        .reset_index()
    )

    print("\nA) GUBITAK INFORMACIJE PO KORACIMA PROPAGACIJE (P1 -> Pk):")
    print(
        f"{'Korak':<6} | {'Uzorak':>6} | {'Kašnjenje':>10} | {'Sličnost (mean±std)':>21} | "
        f"{'Sirovi pad %':>13} | {'Kalibr. pad % (mean±std)':>25} | {'Slič. naslova':>13}"
    )
    print("-" * 108)
    for _, r in step_df.iterrows():
        print(
            f"P{int(r['step']):<5} | {int(r['broj_clanaka']):>6} | {r['prosj_kasnjenje_min']:>7.1f} m | "
            f"{r['sim_origin_mean']:.4f} ± {r['sim_origin_std']:.4f} | "
            f"{r['raw_loss_mean']:>11.2f}% | "
            f"{r['cal_loss_mean']:>9.2f}% ± {r['cal_loss_std']:>6.2f}% | "
            f"{r['title_sim_mean']:>13.4f}"
        )

    d_prime, auc = separation_stats(df_res, model_key, random_sims)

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
        f"  Unutar-lančana std. devijacija gubitka:   "
        f"{df_casc['std_chain_cal_loss_pct'].mean():.2f}%"
    )
    print(f"  Razdvajanje povezanih i nepovezanih (d'): {d_prime:.2f} | AUC: {auc:.4f}")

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

    print(f"\nD) TOP {top_k} KASKADE SA NAJVEĆIM GUBITKOM INFORMACIJE (P1 -> P_last):")
    for _, ex in df_casc.sort_values("final_cal_loss_pct", ascending=False).head(top_k).iterrows():
        print(
            f"  Kaskada #{int(ex['cascade_id'])} | {ex['origin_portal']} -> {ex['last_portal']} | "
            f"Kalibr. pad: {ex['final_cal_loss_pct']:.1f}% (sirovi: {ex['final_raw_loss_pct']:.1f}%)"
        )
        print(f"    [P1]   {ex['origin_title']}")
        print(f"    [Last] {ex['last_title']}")

    print(f"\nE) TOP {top_k} KASKADE SA NAJVEĆOM MUTACIJOM NASLOVA (tekst sličan, naslov promijenjen):")
    for _, ex in df_casc.sort_values("final_title_drift_gap", ascending=False).head(top_k).iterrows():
        print(
            f"  Kaskada #{int(ex['cascade_id'])} | {ex['origin_portal']} -> {ex['last_portal']} | "
            f"Jaz naslov-tekst: {ex['final_title_drift_gap']:.1f}%"
        )
        print(f"    [P1]   {ex['origin_title']}")
        print(f"    [Last] {ex['last_title']}")

    summary_payload = {
        "model_key": model_key,
        "model_hf_name": model_hf_name,
        "max_seq_length": max_seq_length,
        "baseline_random_sim": baseline_sim,
        "baseline_random_std": baseline_std,
        "baseline_random_title_sim": title_baseline,
        "auc_related_vs_random": round(auc, 5),
        "separation_d": round(d_prime, 4),
        "p1_to_plast_sim_mean": round(float(df_casc["final_sim_origin"].mean()), 5),
        "p1_to_plast_sim_std": round(float(df_casc["final_sim_origin"].std()), 5),
        "p1_to_plast_raw_loss_mean": round(float(df_casc["final_raw_loss_pct"].mean()), 3),
        "p1_to_plast_raw_loss_std": round(float(df_casc["final_raw_loss_pct"].std()), 3),
        "p1_to_plast_cal_loss_mean": round(float(df_casc["final_cal_loss_pct"].mean()), 3),
        "p1_to_plast_cal_loss_std": round(float(df_casc["final_cal_loss_pct"].std()), 3),
        "within_chain_std_mean": round(float(df_casc["std_chain_cal_loss_pct"].mean()), 3),
        "step_curve": step_df.to_dict(orient="records"),
        "portal_stats": transmitters.reset_index().to_dict(orient="records"),
    }

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(summary_payload, f, ensure_ascii=False, indent=2)

    print(f"\nSvi rezultati za Model {model_num} sačuvani u:\n  - {csv_path}\n  - {json_path}")


def main() -> None:
    args = parse_args()

    cascades, unique_articles = load_cascades(args.input)
    if not cascades:
        print("Ulazni fajl je prazan. Nema kaskada za evaluaciju.")
        return

    _, aid_to_idx, full_embs, title_embs = compute_embeddings(
        unique_articles=unique_articles,
        model_name=args.model,
        max_seq_length=args.max_seq_length,
        chunk_words=args.chunk_words,
        batch_size=args.batch_size,
        cache_dir=args.cache_dir,
        model_key=args.model_key,
    )

    baseline_sim, baseline_std, random_sims, title_baseline = calibrate_baseline(
        full_embs=full_embs,
        title_embs=title_embs,
        num_pairs=args.num_random_pairs,
        seed=args.seed,
    )

    df_res, df_casc = evaluate_cascades(
        cascades=cascades,
        aid_to_idx=aid_to_idx,
        full_embs=full_embs,
        title_embs=title_embs,
        baseline_sim=baseline_sim,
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
        baseline_sim=baseline_sim,
        baseline_std=baseline_std,
        title_baseline=title_baseline,
        random_sims=random_sims,
        max_step=args.max_step,
        top_k=args.top_k,
    )


if __name__ == "__main__":
    main()

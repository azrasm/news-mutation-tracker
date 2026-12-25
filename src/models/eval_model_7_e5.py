"""Evaluacija očuvanja i gubitka informacija za Model 7 (intfloat/multilingual-e5-large).

Učitava verificirane kaskade iz cascades_5plus_clean.jsonl, dijeli tekstove na
chunkove od 150 riječi (uz obavezni E5 prefiks 'query: '), odvojeno enkodira
tijela članaka i naslove, kalibriše osnovni šum modela na nasumičnim parovima,
računa metrike propagacije (uključujući kontrolu dužine, filtriranje, timed_ok
i detekciju promjene jezika), crta grafove te snima rezultate u CSV, JSON i NPY.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

DEFAULT_MODEL = "intfloat/multilingual-e5-large"
DEFAULT_MODEL_KEY = "e5"
DEFAULT_MODEL_NUM = 7
DEFAULT_PREFIX = "query: "
DEFAULT_WATCH_IDS = (116, 6672, 5187, 14, 6622)

EN_STOPWORDS = {
    "the", "and", "of", "to", "in", "for", "with", "that", "is", "on",
    "at", "by", "from", "was", "were", "has", "have", "said",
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
        description="Evaluacija propagacije i gubitka informacija (Model 7: E5-large)."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/cascades_5plus_clean.jsonl"),
        help="Putanja do ulaznog JSONL fajla (podrazumijevano: data/cascades_5plus_clean.jsonl).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("news-mutation-tracker"),
        help="Folder za embeddinge, cascade_steps CSV i grafove (podrazumijevano: news-mutation-tracker).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Folder za eval_model i summary JSON rezultate (podrazumijevano: results).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"Hugging Face ID modela (podrazumijevano: {DEFAULT_MODEL}).",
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
        "--prefix",
        type=str,
        default=DEFAULT_PREFIX,
        help=f"Prefiks za E5 enkodiranje (podrazumijevano: '{DEFAULT_PREFIX}').",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=256,
        help="Maksimalan broj tokena po chunku/naslovu (podrazumijevano: 256).",
    )
    parser.add_argument(
        "--chunk-words",
        type=int,
        default=150,
        help="Broj riječi po chunku teksta (podrazumijevano: 150).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Veličina batch-a za enkodiranje (podrazumijevano: 64).",
    )
    parser.add_argument(
        "--num-random-pairs",
        type=int,
        default=20000,
        help="Broj nasumičnih parova za kalibraciju šuma modela (podrazumijevano: 20000).",
    )
    parser.add_argument(
        "--watch-ids",
        type=int,
        nargs="*",
        default=list(DEFAULT_WATCH_IDS),
        help="ID-jevi kaskada za dodatnu provjeru.",
    )
    return parser.parse_args()


def chunks(text: str, n: int = 150) -> list[str]:
    w = text.split()
    return [" ".join(w[i : i + n]) for i in range(0, max(len(w), 1), n)] or [""]


def is_en(text: str) -> bool:
    w = re.findall(r"[a-zA-Z]+", (text or "").lower()[:600])
    return len(w) > 5 and sum(x in EN_STOPWORDS for x in w) / len(w) > 0.18


def load_cascades(input_path: Path) -> tuple[list[dict], dict[int, dict], dict[int, dict]]:
    """Učitava čiste kaskade i izdvaja mapu jedinstvenih članaka."""
    if not input_path.exists():
        raise FileNotFoundError(f"Ulazni fajl nije pronađen: {input_path.resolve()}")

    print(f"1/6 Učitavanje kaskada iz: {input_path}")
    cascades = [json.loads(line) for line in input_path.open("r", encoding="utf-8") if line.strip()]
    arts = {s["article_id"]: s for c in cascades for s in c["chain"]}
    cmap = {c["cascade_id"]: c for c in cascades}
    print(f"    Kaskada: {len(cascades)} | jedinstvenih članaka: {len(arts)}")
    return cascades, arts, cmap


def compute_embeddings(
    arts: dict[int, dict],
    model_name: str,
    prefix: str,
    max_seq_length: int,
    chunk_words: int,
    batch_size: int,
    out_dir: Path,
    model_key: str,
) -> tuple[list[int], dict[int, int], np.ndarray, np.ndarray, list[str], float]:
    """Enkodira naslove i chunkove tijela teksta, snima .npy fajlove i mjeri udio dugih chunkova."""
    device = get_device()
    print(f"\n2/6 Učitavanje modela {model_name} (uređaj: {device}, max_seq_length: {max_seq_length})...")
    model = SentenceTransformer(model_name, device=device)
    model.max_seq_length = max_seq_length
    if device == "cuda":
        model.half()

    ids = list(arts)
    pos = {i: k for k, i in enumerate(ids)}

    print("    Kodiranje naslova...")
    T = model.encode(
        [prefix + (arts[i]["title"] or "") for i in ids],
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype(np.float32)

    flat, owner = [], []
    for k, i in enumerate(ids):
        for ch in chunks(arts[i]["text"] or "", n=chunk_words):
            flat.append(prefix + ch)
            owner.append(k)

    print(f"    Kodiranje tijela teksta ({len(flat)} dijelova)...")
    V = model.encode(
        flat,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    X = np.zeros((len(ids), V.shape[1]), np.float32)
    np.add.at(X, np.array(owner), V)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"emb_{model_key}_text.npy", X.astype(np.float16))
    np.save(out_dir / f"emb_{model_key}_title.npy", T.astype(np.float16))
    print(f"    Snimljeno: {X.shape} | dijelova teksta: {len(flat)}")

    # Provjera udjela dijelova dužih od max_seq_length
    sample_size = min(5000, len(flat))
    idx = np.random.default_rng(2).choice(len(flat), sample_size, replace=False)
    dug = [len(model.tokenizer(flat[i], add_special_tokens=True)["input_ids"]) for i in idx]
    over_pct = float(np.mean(np.array(dug) > max_seq_length) * 100)

    del model, V
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    return ids, pos, X, T, flat, over_pct


def calibrate_baseline(
    X: np.ndarray, T: np.ndarray, num_pairs: int
) -> tuple[float, np.ndarray, np.ndarray]:
    """Mjeri baseline sličnost na nasumičnim parovima."""
    n = X.shape[0]
    print(f"\n3/6 Kalibracija šuma modela na {num_pairs} nasumičnih parova...")
    rng0 = np.random.default_rng(0)
    r0 = rng0.integers(0, n, (num_pairs, 2))
    base = float(np.mean((X[r0[:, 0]] * X[r0[:, 1]]).sum(1)))

    rng1 = np.random.default_rng(1)
    r1 = rng1.integers(0, n, (num_pairs, 2))
    st = (X[r1[:, 0]] * X[r1[:, 1]]).sum(1)
    tt = (T[r1[:, 0]] * T[r1[:, 1]]).sum(1)

    print(f"    Baseline (seed 0): {base:.3f}")
    print(f"    Nepovezani tekstovi (seed 1): {st.mean():.4f} (σ {st.std():.4f}) | naslovi: {tt.mean():.4f} (σ {tt.std():.4f})")
    return base, st, tt


def evaluate_cascades(
    cascades: list[dict],
    pos: dict[int, int],
    X: np.ndarray,
    T: np.ndarray,
    base: float,
    out_dir: Path,
    model_key: str,
) -> pd.DataFrame:
    """Računa sve metrike prenosa P1 -> Pk i snima cascade_steps CSV."""
    print("\n4/6 Računanje metrika po koracima i portalima...")
    rows: list[dict] = []
    for c in cascades:
        ch = c["chain"]
        o = pos[ch[0]["article_id"]]
        for k, s in enumerate(ch[1:], start=2):
            j = pos[s["article_id"]]
            sim_o = float(X[o] @ X[j])
            t_sim = float(T[o] @ T[j])
            rows.append(
                dict(
                    cascade=c["cascade_id"],
                    step=k,
                    portal=s["portal_id"],
                    origin_portal=ch[0]["portal_id"],
                    delay_min=s["delay_minutes"],
                    timed_ok=ch[0]["portal_id"] != "Portal_I",
                    sim_origin=sim_o,
                    title_sim=t_sim,
                    raw_drop=1 - sim_o,
                    calib_drop=min(max((1 - sim_o) / (1 - base), 0), 1),
                    title_mut=(1 - t_sim) - (1 - sim_o),
                    len_ratio=(len(s["text"] or "") + 1) / (len(ch[0]["text"] or "") + 1),
                )
            )

    D = pd.DataFrame(rows)
    D.to_csv(out_dir / f"cascade_steps_{model_key}.csv", index=False)
    print(f"    Prenosa: {len(D)}")
    return D


def save_report_and_plots(
    D: pd.DataFrame,
    ids: list[int],
    arts: dict[int, dict],
    cmap: dict[int, dict],
    st: np.ndarray,
    base: float,
    over_pct: float,
    max_seq_length: int,
    out_dir: Path,
    results_dir: Path,
    model_key: str,
    model_hf_name: str,
    model_num: int,
    watch_ids: list[int],
) -> None:
    """Ispisuje detaljan izvještaj, snima eval_model CSV/JSON i generiše grafove."""
    print("\n" + "=" * 90)
    print(f"5/6 IZVJEŠTAJ ZA MODEL {model_num}: {model_hf_name}")
    print("=" * 90)

    print("\n=== UKUPNI BILANS ===")
    print(f"Sličnost {D.sim_origin.mean():.4f} ± {D.sim_origin.std():.4f}")
    print(f"Sirovi pad {D.raw_drop.mean()*100:.2f}% ± {D.raw_drop.std()*100:.2f}%")
    print(f"Kalibrisani pad {D.calib_drop.mean()*100:.2f}% ± {D.calib_drop.std()*100:.2f}%")
    print(f"Unutar-lančana std: {D.groupby('cascade').calib_drop.std().mean()*100:.2f}%")
    print(f"Razmak povezanih od šuma: {(D.sim_origin.mean() - st.mean()) / st.std():.2f} σ")

    lc = D[D.len_ratio.between(0.7, 1.5)]
    print(f"Uz kontrolu dužine (0.7-1.5): {lc.calib_drop.mean()*100:.1f}% (n={len(lc)})")

    print("\n=== PO KORACIMA (svi prenosi) ===")
    step_all = D.groupby("step").agg(
        n=("step", "size"),
        sim=("sim_origin", "mean"),
        title_sim=("title_sim", "mean"),
        pad=("calib_drop", "mean"),
    ).round(3)
    print(step_all)

    print("\n=== PO KORACIMA (samo timed_ok: kašnjenje u satima) ===")
    t = D[D.timed_ok]
    print(
        t.groupby("step")
        .agg(n=("step", "size"), kasnjenje_h=("delay_min", lambda x: x.mean() / 60), pad=("calib_drop", "mean"))
        .round(3)
    )

    print("\n=== PO PORTALIMA ===")
    P = D.groupby("portal").agg(
        prenosa=("step", "size"),
        kasnjenje_min=("delay_min", "mean"),
        sim_m=("sim_origin", "mean"),
        sim_s=("sim_origin", "std"),
        pad_m=("calib_drop", "mean"),
        pad_s=("calib_drop", "std"),
        jaz_naslov=("title_mut", "mean"),
        omjer_duzine=("len_ratio", "mean"),
    )
    P["pad_m"] *= 100
    P["pad_s"] *= 100
    P["jaz_naslov"] *= 100
    print(P.sort_values("pad_m").round(3))

    print("\n=== PO PORTALIMA uz kontrolu dužine (0.7-1.5) ===")
    print((lc.groupby("portal").calib_drop.mean() * 100).round(1).sort_values())

    # Filtriranje
    thr = D.sim_origin.quantile(0.05)
    F = D[(D.sim_origin >= thr) & D.len_ratio.between(0.5, 2.0)]
    print(f"\n=== FILTRIRANO (prag {thr:.3f}, omjer dužine 0.5-2.0) ===")
    print(f"Zadržano {len(F)} od {len(D)}")
    print(
        f"Sličnost {F.sim_origin.mean():.4f} | sirovi {F.raw_drop.mean()*100:.2f}% | "
        f"kalibrisani {F.calib_drop.mean()*100:.2f}% ± {F.calib_drop.std()*100:.2f}%"
    )
    print(f"Unutar-lančana std (filtrirano): {F.groupby('cascade').calib_drop.std().mean()*100:.2f}%")
    FP = F.groupby("portal").agg(n=("step", "size"), kalibr_pad=("calib_drop", "mean"))
    FP["kalibr_pad"] *= 100
    print(FP.sort_values("kalibr_pad").round(1))

    # Provjera jezika i tokenizacije
    lang = {i: is_en(arts[i]["text"]) for i in ids}
    D["lang_change"] = [
        lang[cmap[c]["chain"][0]["article_id"]] != lang[cmap[c]["chain"][int(s) - 1]["article_id"]]
        for c, s in zip(D.cascade, D.step)
    ]
    a, b = D[~D.lang_change], D[D.lang_change]
    print("\n=== PROVJERA JEZIKA I DUŽINE ===")
    print(f"Isti jezik: pad {a.calib_drop.mean()*100:.2f}% (n={len(a)}), sim {a.sim_origin.mean():.4f}")
    print(f"Promjena jezika: pad {b.calib_drop.mean()*100:.2f}% (n={len(b)}), sim {b.sim_origin.mean():.4f}")
    bez = ~D.groupby("cascade").lang_change.transform("any")
    print(f"Kaskade bez promjene jezika: pad {D[bez].calib_drop.mean()*100:.2f}% (n={bez.sum()})")
    print(f"Udio dijelova > {max_seq_length} tokena: {over_pct:.1f}%")
    w_lens = [len((arts[i]["text"] or "").split()) for i in ids]
    print(f"Medijan dužine teksta: {np.median(w_lens):.0f} riječi, P90: {np.percentile(w_lens, 90):.0f}")

    # P1 -> P_last
    L = D.sort_values("step").groupby("cascade").tail(1).copy()
    print(f"\n=== P1 -> P_last ({len(L)} kaskada) ===")
    print(
        f"Sličnost {L.sim_origin.mean():.4f} ± {L.sim_origin.std():.4f} | "
        f"sirovi {L.raw_drop.mean()*100:.2f}% | kalibr. {L.calib_drop.mean()*100:.2f}% ± {L.calib_drop.std()*100:.2f}%"
    )

    if watch_ids:
        print("\n=== PROVJERA ODABRANIH KASKADA ===")
        for cid in watch_ids:
            sub = D[D.cascade == cid]
            if not sub.empty:
                x = sub.sort_values("step").iloc[-1]
                print(
                    f"#{cid} ({x.origin_portal} -> {x.portal}): sim {x.sim_origin:.4f}, "
                    f"kalibr. pad {x.calib_drop*100:.1f}%, jaz naslov-tekst {x.title_mut*100:.1f}%"
                )

    # Snimanje standardizovanog eval CSV i JSON za poređenje modela
    results_dir.mkdir(parents=True, exist_ok=True)
    eval_csv = results_dir / f"eval_model_{model_num}_{model_key}.csv"
    summary_json = results_dir / f"summary_model_{model_num}_{model_key}.json"

    E = D.rename(columns={"cascade": "cascade_id"})[["cascade_id", "step"]].copy()
    E[f"{model_key}_sim_origin"] = D["sim_origin"].values
    E[f"{model_key}_cal_loss_pct"] = D["calib_drop"].values * 100
    E.to_csv(eval_csv, index=False, encoding="utf-8")

    summary_payload = {
        "model_key": model_key,
        "model_hf_name": model_hf_name,
        "max_seq_length": max_seq_length,
        "baseline_random_sim": base,
        "baseline_random_std": float(st.std()),
        "p1_to_plast_sim_mean": round(float(L.sim_origin.mean()), 5),
        "p1_to_plast_sim_std": round(float(L.sim_origin.std()), 5),
        "p1_to_plast_raw_loss_mean": round(float(L.raw_drop.mean() * 100), 3),
        "p1_to_plast_raw_loss_std": round(float(L.raw_drop.std() * 100), 3),
        "p1_to_plast_cal_loss_mean": round(float(L.calib_drop.mean() * 100), 3),
        "p1_to_plast_cal_loss_std": round(float(L.calib_drop.std() * 100), 3),
        "step_curve": step_all.reset_index().to_dict(orient="records"),
        "portal_stats": P.reset_index().to_dict(orient="records"),
    }
    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(summary_payload, f, ensure_ascii=False, indent=2)

    # 6/6 Grafovi
    print("\n6/6 Generisanje grafova...")
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))

    ax[0].hist(st, bins=60, alpha=0.6, density=True, label="nepovezani članci")
    ax[0].hist(D.sim_origin, bins=60, alpha=0.6, density=True, label="članci iz iste kaskade")
    ax[0].set_title("Sličnost: povezano vs. nepovezano")
    ax[0].set_xlabel("kosinusna sličnost")
    ax[0].legend()

    s_all = D.groupby("step").calib_drop.mean()[lambda x: D.groupby("step").size() >= 100] * 100
    s_f = F.groupby("step").calib_drop.mean()[lambda x: F.groupby("step").size() >= 100] * 100
    ax[1].plot(s_all.index, s_all.values, marker="o", label="svi prenosi")
    ax[1].plot(s_f.index, s_f.values, marker="o", label="nakon filtera")
    ax[1].set_title("Kalibrisani pad po koraku lanca")
    ax[1].set_xlabel("korak (P2, P3, ...)")
    ax[1].set_ylabel("%")
    ax[1].legend()

    pp = D.groupby("portal").calib_drop.mean() * 100
    pl = lc.groupby("portal").calib_drop.mean() * 100
    o = pp.sort_values().index
    xx = np.arange(len(o))
    ax[2].bar(xx - 0.2, pp[o], 0.4, label="svi prenosi")
    ax[2].bar(xx + 0.2, pl.reindex(o), 0.4, label="omjer dužine 0.7-1.5")
    ax[2].set_xticks(xx)
    ax[2].set_xticklabels([p.replace("Portal_", "") for p in o])
    ax[2].set_title("Kalibrisani pad po portalu")
    ax[2].set_ylabel("%")
    ax[2].legend()

    plt.tight_layout()
    plot_path = out_dir / f"grafovi_{model_key}.png"
    plt.savefig(plot_path, dpi=200)
    plt.close(fig)

    print(f"\nSvi rezultati za Model {model_num} sačuvani u:")
    print(f"  - {eval_csv}")
    print(f"  - {summary_json}")
    print(f"  - {out_dir / f'cascade_steps_{model_key}.csv'}")
    print(f"  - {plot_path}")


def main() -> None:
    args = parse_args()
    cascades, arts, cmap = load_cascades(args.input)
    if not cascades:
        print("Ulazni fajl je prazan.")
        return

    ids, pos, X, T, _, over_pct = compute_embeddings(
        arts=arts,
        model_name=args.model,
        prefix=args.prefix,
        max_seq_length=args.max_seq_length,
        chunk_words=args.chunk_words,
        batch_size=args.batch_size,
        out_dir=args.out_dir,
        model_key=args.model_key,
    )

    base, st, _ = calibrate_baseline(X=X, T=T, num_pairs=args.num_random_pairs)
    D = evaluate_cascades(
        cascades=cascades,
        pos=pos,
        X=X,
        T=T,
        base=base,
        out_dir=args.out_dir,
        model_key=args.model_key,
    )

    save_report_and_plots(
        D=D,
        ids=ids,
        arts=arts,
        cmap=cmap,
        st=st,
        base=base,
        over_pct=over_pct,
        max_seq_length=args.max_seq_length,
        out_dir=args.out_dir,
        results_dir=args.results_dir,
        model_key=args.model_key,
        model_hf_name=args.model,
        model_num=args.model_num,
        watch_ids=args.watch_ids,
    )


if __name__ == "__main__":
    main()
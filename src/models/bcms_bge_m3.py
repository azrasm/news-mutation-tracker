"""Evaluacija propagacije vijesti i gubitka informacija za Model 5 (BAAI/bge-m3).

Učitava verificirane kaskade iz cascades_5plus_clean.jsonl, odvojeno enkodira
pune članke i naslove, kalibriše osnovni šum modela na nasumičnim parovima
nepovezanih članaka i računa metrike propagacije po koracima i portalima.
Pored toga računa zadržane činjenice (brojevi i imena), graf propagacije
portal -> portal, razliku isti/različit jezik i provjeru kvaliteta podataka.
Rezultate (CSV, JSON, GraphML, grafikone i zaključke) snima u results/ folder.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402
from tqdm import tqdm  # noqa: E402

DEFAULT_MODEL = "BAAI/bge-m3"
DEFAULT_MODEL_KEY = "bge_m3"
DEFAULT_MODEL_NUM = 5

EN_WORDS = {"the", "and", "of", "to", "in", "is", "for", "with", "that", "was", "has", "will", "from"}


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
        description="Evaluacija propagacije i gubitka informacija (Model 5: BAAI/bge-m3)."
    )
    parser.add_argument("--input", type=Path, default=Path("cascades_5plus_clean.jsonl"),
                        help="Putanja do ulaznog JSONL fajla (podrazumijevano: cascades_5plus_clean.jsonl).")
    parser.add_argument("--results-dir", type=Path, default=Path("results"),
                        help="Folder za snimanje rezultata (podrazumijevano: results).")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL,
                        help=f"Hugging Face ID modela (podrazumijevano: {DEFAULT_MODEL}).")
    parser.add_argument("--model-key", type=str, default=DEFAULT_MODEL_KEY,
                        help=f"Kratki prefiks za kolone i nazive fajlova (podrazumijevano: {DEFAULT_MODEL_KEY}).")
    parser.add_argument("--model-num", type=int, default=DEFAULT_MODEL_NUM,
                        help=f"Redni broj modela u nazivima izlaznih fajlova (podrazumijevano: {DEFAULT_MODEL_NUM}).")
    parser.add_argument("--max-seq-length", type=int, default=512,
                        help="Maksimalan broj tokena po tekstu (podrazumijevano: 512).")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Veličina batch-a za pune tekstove (podrazumijevano: 64 CUDA / 32 MPS / 16 CPU).")
    parser.add_argument("--num-random-pairs", type=int, default=3000,
                        help="Broj nasumičnih parova za kalibraciju šuma (podrazumijevano: 3000).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Seed za ponovljiv izbor nasumičnih parova (podrazumijevano: 42).")
    parser.add_argument("--max-step", type=int, default=7,
                        help="Maksimalni korak propagacije u zbirnoj tabeli (podrazumijevano: 7).")
    parser.add_argument("--top-k", type=int, default=5,
                        help="Broj ekstremnih kaskada za ispis u izvještaju (podrazumijevano: 5).")
    parser.add_argument("--recompute", action="store_true",
                        help="Ignoriše keširane embeddinge i računa ih ponovo.")
    return parser.parse_args()


class Report:
    """Ispisuje tekst na ekran i čuva ga za snimanje u izvještaj."""

    def __init__(self, results_dir: Path) -> None:
        self.results_dir = results_dir
        self.lines: list[str] = []

    def log(self, *args) -> None:
        line = " ".join(str(a) for a in args)
        print(line)
        self.lines.append(line)

    def table(self, df: pd.DataFrame, title: str, filename: str | None = None) -> None:
        self.log("\n" + title)
        self.log(df.to_string(index=False))
        if filename:
            df.to_csv(self.results_dir / filename, index=False)



# 1. Učitavanje i provjera kvaliteta podataka


def load_cascades(input_path: Path) -> tuple[list[dict], dict[int, dict]]:
    """Učitava čiste kaskade i izdvaja mapu jedinstvenih članaka."""
    if not input_path.exists():
        raise FileNotFoundError(f"Ulazni fajl nije pronađen: {input_path.resolve()}")

    print(f"1/6 Učitavanje kaskada iz: {input_path}")
    cascades: list[dict] = []
    articles: dict[int, dict] = {}

    with input_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            cascade = json.loads(line)
            cascades.append(cascade)
            for item in cascade["chain"]:
                aid = item["article_id"]
                if aid not in articles:
                    articles[aid] = {
                        "title": (item.get("title") or "").strip(),
                        "text": (item.get("text") or "").strip(),
                        "portal_id": item["portal_id"],
                        "ts": item.get("timestamp_utc") or item.get("published_at") or item.get("timestamp"),
                    }

    print(f"    Učitano {len(cascades)} kaskada | Jedinstvenih članaka: {len(articles)}")
    return cascades, articles


def is_english(text: str) -> bool:
    """Heuristika: udio čestih engleskih riječi u prvih 600 znakova."""
    words = re.findall(r"[a-z]+", text[:600].lower())
    return len(words) > 10 and sum(w in EN_WORDS for w in words) / len(words) > 0.12


def check_data_quality(articles: dict, article_ids: list, report: Report, model_key: str):
    """Provjerava vremena objave tačno u ponoć i članke na engleskom po portalu."""
    ts = pd.to_datetime(
        pd.Series([articles[a]["ts"] for a in article_ids]), utc=True, errors="coerce", format="mixed"
    )
    has_ts = bool(ts.notna().any())
    midnight = ((ts.dt.hour == 0) & (ts.dt.minute == 0) & (ts.dt.second == 0)).to_numpy()
    english = np.array([is_english(articles[a]["text"]) for a in article_ids])

    quality = (
        pd.DataFrame({
            "portal_id": [articles[a]["portal_id"] for a in article_ids],
            "engleski": english,
            "tacno_ponoc": midnight if has_ts else np.nan,
        })
        .groupby("portal_id")
        .agg(clanaka=("engleski", "size"), engleski_pct=("engleski", "mean"), ponoc_pct=("tacno_ponoc", "mean"))
        .reset_index()
    )
    quality[["engleski_pct", "ponoc_pct"]] = (quality[["engleski_pct", "ponoc_pct"]] * 100).round(1)
    report.table(quality, "PROVJERA PODATAKA PO PORTALIMA", f"data_quality_{model_key}.csv")
    if not has_ts:
        report.log("UPOZORENJE: vrijeme objave nije pronađeno, pa provjera ponoći nije urađena.")
    return quality, english, midnight, has_ts



# 2. Embeddinzi


def compute_embeddings(articles: dict, article_ids: list, model_name: str, max_seq_length: int,
                       batch_size: int | None, cache_path: Path, recompute: bool, report: Report):
    """Enkodira pune članke i naslove posebno (L2 normalizovano), uz keširanje."""
    ids_str = np.array([str(a) for a in article_ids])
    if cache_path.exists() and not recompute:
        z = np.load(cache_path)
        if z["ids"].tolist() == ids_str.tolist():
            report.log("Embeddinzi učitani iz cache-a.")
            return z["full"], z["title"]

    device = get_device()
    if batch_size is None:
        batch_size = {"cuda": 64, "mps": 32}.get(device, 16)
    print(f"\n2/6 Učitavanje modela {model_name} (uređaj: {device}, max_seq_length: {max_seq_length}, "
          f"batch_size: {batch_size})...")
    if device == "cpu":
        print("UPOZORENJE: nema GPU-a, kodiranje će trajati satima.")

    model = SentenceTransformer(model_name, device=device)
    model.max_seq_length = max_seq_length
    if device == "cuda":
        model.half()

    def encode(texts: list[str]) -> np.ndarray:
        embs = model.encode(texts, batch_size=batch_size, show_progress_bar=True,
                            convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
        # fp16 zaokruživanje -> ponovna normalizacija u fp32
        return embs / np.linalg.norm(embs, axis=1, keepdims=True)

    print("    Kodiranje punih članaka (naslov + tijelo teksta)...")
    full_embs = encode([f"{articles[a]['title']}. {articles[a]['text']}" for a in article_ids])
    print("    Kodiranje isključivo naslova...")
    title_embs = encode([articles[a]["title"] for a in article_ids])

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, ids=ids_str, full=full_embs, title=title_embs)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    return full_embs, title_embs


# 3. Kalibracija i provjera modela

def auc_score(pos: np.ndarray, neg: np.ndarray) -> float:
    """Vjerovatnoća da povezan par ima veću sličnost od nasumičnog (Mann-Whitney)."""
    neg = np.sort(neg)
    return float((np.searchsorted(neg, pos, "left") + np.searchsorted(neg, pos, "right")).mean() / (2 * len(neg)))


def calibrate_and_validate(cascades, aid_to_idx, full_embs, num_pairs, seed, model_hf_name,
                           results_dir: Path, model_key: str, report: Report) -> dict:
    """Mjeri šum modela na nepovezanim parovima i razdvojivost od povezanih parova."""
    n_art = full_embs.shape[0]
    if n_art < 2:
        raise ValueError("Za kalibraciju su potrebna najmanje 2 različita članka.")

    print(f"\n3/6 Kalibracija modela na {num_pairs} nasumičnih parova nepovezanih članaka...")
    rng = np.random.default_rng(seed)
    idx_a = rng.integers(0, n_art, size=num_pairs)
    idx_b = rng.integers(0, n_art, size=num_pairs)
    valid = idx_a != idx_b
    random_sims = np.sum(full_embs[idx_a[valid]] * full_embs[idx_b[valid]], axis=1)
    baseline_sim = float(random_sims.mean())
    baseline_std = float(random_sims.std(ddof=1)) if len(random_sims) > 1 else 0.0

    related_sims = np.array([
        float(full_embs[aid_to_idx[c["chain"][0]["article_id"]]] @ full_embs[aid_to_idx[it["article_id"]]])
        for c in cascades for it in c["chain"][1:]
    ])
    auc = auc_score(related_sims, random_sims)
    sep = float((related_sims.mean() - baseline_sim) / max(baseline_std, 1e-9))

    report.log(f"\nNepovezani parovi: {baseline_sim:.4f} ± {baseline_std:.4f}")
    report.log(f"Povezani parovi:   {related_sims.mean():.4f} ± {related_sims.std():.4f}")
    report.log(f"AUC = {auc:.4f} | razmak d = {sep:.2f}")

    plt.figure(figsize=(8, 4))
    plt.hist(random_sims, bins=60, alpha=.6, density=True, label="nepovezani parovi")
    plt.hist(related_sims, bins=60, alpha=.6, density=True, label="ista kaskada (P1 → Pk)")
    plt.xlabel("kosinusna sličnost")
    plt.ylabel("gustoća")
    plt.legend()
    plt.title(f"{model_hf_name}: povezano vs. nepovezano (AUC={auc:.3f})")
    plt.tight_layout()
    plt.savefig(results_dir / f"fig1_separacija_{model_key}.png", dpi=200)
    plt.close()

    return {"baseline_sim": baseline_sim, "baseline_std": baseline_std, "auc": auc, "sep": sep}


# 4. Metrike kroz kaskade

def extract_facts(text: str) -> set[str]:
    """Brojevi i vlastita imena (riječi s velikim slovom unutar rečenice; prvih 5 slova zbog padeža)."""
    found = {n.replace(",", ".") for n in re.findall(r"\d+(?:[.,]\d+)*", text)}
    for sentence in re.split(r"[.!?:\n]+", text):
        for w in re.findall(r"\w+", sentence)[1:]:
            if w[0].isupper() and len(w) > 2:
                found.add(w[:5].lower())
    return found


def all_tokens(text: str) -> set[str]:
    """Svi brojevi i prefiksi riječi (5 slova) u tekstu, za provjeru zadržanih činjenica."""
    return ({n.replace(",", ".") for n in re.findall(r"\d+(?:[.,]\d+)*", text)}
            | {w[:5].lower() for w in re.findall(r"\w+", text)})


def evaluate_cascades(cascades, articles, article_ids, aid_to_idx, full_embs, title_embs,
                      baseline_sim, baseline_std, english, midnight, has_ts):
    """Računa sličnosti, pad informacije, mutaciju naslova, činjenice i grafove veza."""
    print("\n4/6 Računanje metrika po kaskadama...")
    denom = max(1.0 - baseline_sim, 1e-6)

    art_tokens = [all_tokens(f"{articles[a]['title']}. {articles[a]['text']}") for a in article_ids]
    art_facts = {
        c["chain"][0]["article_id"]: extract_facts(
            f"{articles[c['chain'][0]['article_id']]['title']}. {articles[c['chain'][0]['article_id']]['text']}")
        for c in cascades
    }

    rows, summaries, edges = [], [], []
    for c in tqdm(cascades, desc="Kaskade"):
        chain = c.get("chain") or []
        if not chain:
            continue
        idx = [aid_to_idx[it["article_id"]] for it in chain]
        sims = full_embs[idx] @ full_embs[idx].T
        origin = chain[0]
        origin_facts = art_facts[origin["article_id"]]
        olen = max(len(origin.get("text") or ""), 1)
        has_en = bool(english[idx].any())
        has_mid = bool(has_ts and midnight[idx].any())

        casc_rows = []
        for pos, it in enumerate(chain):
            if pos == 0:  # samopoređenje fiksiramo na 1 (uklanja fp16 šum zaokruživanja)
                sim, tsim, sim_prev = 1.0, 1.0, 1.0
            else:
                sim = float(np.clip(sims[0, pos], -1.0, 1.0))
                tsim = float(np.clip(title_embs[idx[0]] @ title_embs[idx[pos]], -1.0, 1.0))
                sim_prev = float(np.clip(sims[pos - 1, pos], -1.0, 1.0))
            kept = (100 * len(origin_facts & art_tokens[idx[pos]]) / len(origin_facts)
                    if origin_facts and not has_en else np.nan)
            casc_rows.append({
                "cascade_id": c["cascade_id"], "article_id": it["article_id"], "num_portals": c["num_portals"],
                "step": it["step"], "is_last": int(pos == len(chain) - 1),
                "origin_portal": origin["portal_id"], "portal_id": it["portal_id"],
                "delay_minutes": it["delay_minutes"], "len_ratio": round(len(it.get("text") or "") / olen, 3),
                "sim_origin": sim, "sim_prev": sim_prev,
                "raw_loss_pct": max(0.0, (1 - sim) * 100),
                "cal_loss_pct": float(np.clip((1 - sim) / denom, 0, 1) * 100),
                "z_above_noise": (sim - baseline_sim) / max(baseline_std, 1e-9),
                "cross_lingual": int(english[idx[pos]] != english[idx[0]]),
                "title_sim_origin": tsim, "title_drift_gap": (sim - tsim) * 100,
                "has_english": has_en, "has_midnight": has_mid,
                "facts_retained_pct": kept,
            })
            if pos > 0:
                # pretpostavljeni "roditelj" = najsličniji raniji članak u istoj kaskadi
                j = int(np.argmax(sims[pos, :pos]))
                edges.append({
                    "cascade_id": c["cascade_id"], "source": chain[j]["portal_id"],
                    "target": it["portal_id"], "similarity": float(sims[pos, j]),
                    "lag_minutes": it["delay_minutes"] - chain[j]["delay_minutes"],
                })

        # poređenje portala na ISTOM događaju: odstupanje od prosjeka svoje kaskade
        step_losses = [r["cal_loss_pct"] for r in casc_rows[1:]]
        mean_loss = float(np.mean(step_losses)) if step_losses else np.nan
        for pos, r in enumerate(casc_rows):
            r["relative_loss_pp"] = r["cal_loss_pct"] - mean_loss if pos > 0 else np.nan
        rows += casc_rows

        last = casc_rows[-1]
        summaries.append({
            "cascade_id": c["cascade_id"], "origin_portal": origin["portal_id"],
            "last_portal": chain[-1]["portal_id"], "origin_title": origin["title"],
            "last_title": chain[-1]["title"], "total_duration_min": chain[-1]["delay_minutes"],
            "final_sim_origin": last["sim_origin"], "final_raw_loss_pct": last["raw_loss_pct"],
            "final_cal_loss_pct": last["cal_loss_pct"],
            "std_chain_cal_loss_pct": float(np.std(step_losses, ddof=1)) if len(step_losses) > 1 else 0.0,
            "final_title_drift_gap": last["title_drift_gap"],
            "has_english": has_en, "has_midnight": has_mid,
        })

    return pd.DataFrame(rows), pd.DataFrame(summaries), pd.DataFrame(edges)


# 5. Izvještaj

def build_report(df, dfc, max_step, top_k, results_dir: Path, model_key: str, report: Report):
    """Tabele po koracima, portalima, jeziku i ekstremni primjeri."""
    print("\n5/6 Izvještaj...")
    steps = df[df.step <= max_step].groupby("step").agg(
        uzorak=("cascade_id", "size"), kasnjenje_min=("delay_minutes", "mean"),
        slicnost=("sim_origin", "mean"), slicnost_std=("sim_origin", "std"),
        sirovi_pad=("raw_loss_pct", "mean"), kalibr_pad=("cal_loss_pct", "mean"),
        kalibr_std=("cal_loss_pct", "std"), slicnost_sa_prethodnim=("sim_prev", "mean"),
        slicnost_naslova=("title_sim_origin", "mean"), z_iznad_suma=("z_above_noise", "mean"),
        omjer_duzine=("len_ratio", "mean"), zadrzane_cinjenice=("facts_retained_pct", "mean"),
    ).reset_index()
    report.table(steps.round(4), "A) PO KORACIMA PROPAGACIJE", f"steps_{model_key}.csv")

    report.log("\nB) OD PRVOG DO POSLJEDNJEG PORTALA")
    for label, sub in [("sve kaskade", dfc), ("bez engleskih", dfc[~dfc.has_english]),
                       ("bez vremena tačno u ponoć", dfc[~dfc.has_midnight])]:
        if len(sub):
            report.log(f"  {label:<28} n={len(sub):>5} | sličnost {sub.final_sim_origin.mean():.4f} | "
                       f"sirovi pad {sub.final_raw_loss_pct.mean():.2f}% | "
                       f"kalibr. pad {sub.final_cal_loss_pct.mean():.2f}% ± {sub.final_cal_loss_pct.std():.2f}")

    trans = df[df.step > 1]
    lang = trans.groupby("cross_lingual").agg(
        parova=("cascade_id", "size"), slicnost=("sim_origin", "mean"),
        kalibr_pad=("cal_loss_pct", "mean"), z=("z_above_noise", "mean")).reset_index()
    lang["cross_lingual"] = lang.cross_lingual.map({0: "isti jezik", 1: "različit jezik (EN <-> BCMS)"})
    report.table(lang.round(4), "B2) ISTI vs. RAZLIČIT JEZIK (da li model kažnjava prevod)",
                 f"language_{model_key}.csv")

    portals = trans.groupby("portal_id").agg(
        prenosa=("cascade_id", "size"), kasnjenje_medijan_min=("delay_minutes", "median"),
        kalibr_pad=("cal_loss_pct", "mean"), std=("cal_loss_pct", "std"),
        relativni_pad_pp=("relative_loss_pp", "mean"), rel_std=("relative_loss_pp", "std"),
        mutacija_naslova=("title_drift_gap", "mean"), omjer_duzine=("len_ratio", "median"),
        zadrzane_cinjenice=("facts_retained_pct", "mean"),
    ).reset_index()
    portals["ci95_rel"] = 1.96 * portals.rel_std / np.sqrt(portals.prenosa)
    portals["puta_prvi"] = portals.portal_id.map(dfc.origin_portal.value_counts()).fillna(0).astype(int)
    portals = portals.drop(columns="rel_std").sort_values("relativni_pad_pp")
    report.table(portals.round(2),
                 "C) PORTALI KADA PRENOSE VIJEST (negativan relativni pad = vjerniji od prosjeka)",
                 f"portals_{model_key}.csv")

    for title, col in [("D) NAJVEĆA SEMANTIČKA PROMJENA", "final_cal_loss_pct"),
                       ("E) NAJVEĆA MUTACIJA NASLOVA (tekst sličan, naslov drugačiji)", "final_title_drift_gap")]:
        report.log("\n" + title)
        for _, r in dfc.nlargest(top_k, col).iterrows():
            report.log(f"  #{r.cascade_id} {r.origin_portal} -> {r.last_portal} | {col} = {r[col]:.1f}")
            report.log(f"     [P1]   {r.origin_title}")
            report.log(f"     [Last] {r.last_title}")
    return steps, trans, portals


def build_graph(dfe, steps, trans, portals, results_dir: Path, model_key: str, report: Report):
    """Graf portal -> portal, uloga portala i grafikoni."""
    print("\n6/6 Graf i grafikoni...")
    g = dfe.groupby(["source", "target"]).agg(
        broj=("cascade_id", "size"), slicnost=("similarity", "mean"),
        kasnjenje_min=("lag_minutes", "median")).reset_index()
    g = g[g.source != g.target]
    g.to_csv(results_dir / f"graph_edges_{model_key}.csv", index=False)

    G = nx.DiGraph()
    for r in g.itertuples():
        G.add_edge(r.source, r.target, weight=int(r.broj), similarity=float(r.slicnost), lag=float(r.kasnjenje_min))
    nx.write_graphml(G, results_dir / f"graph_{model_key}.graphml")

    nodes = pd.DataFrame({"portal_id": list(G.nodes)})
    nodes["salje"] = nodes.portal_id.map(dict(G.out_degree(weight="weight")))
    nodes["prima"] = nodes.portal_id.map(dict(G.in_degree(weight="weight")))
    nodes["neto_izvor"] = ((nodes.salje - nodes.prima) / (nodes.salje + nodes.prima)).round(3)
    nodes = nodes.sort_values("neto_izvor", ascending=False)
    report.table(nodes, "F) ULOGA PORTALA U GRAFU (neto_izvor > 0: češće šalje nego prima)",
                 f"graph_nodes_{model_key}.csv")

    # crtamo samo 20 najjačih veza da graf ostane čitljiv
    top = g.nlargest(20, "broj")
    H = nx.DiGraph()
    H.add_nodes_from(G.nodes)
    H.add_weighted_edges_from(top[["source", "target", "broj"]].values.tolist())
    plt.figure(figsize=(8, 8))
    widths = [1 + 5 * H[u][v]["weight"] / top.broj.max() for u, v in H.edges]
    nx.draw_networkx(H, nx.circular_layout(H), node_size=2200, node_color="#cfe3f5", font_size=9,
                     width=widths, edge_color="#666666", arrowsize=18, connectionstyle="arc3,rad=0.12")
    plt.title("Najjačih 20 tokova vijesti (deblja linija = više prenosa)")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(results_dir / f"fig2_graf_{model_key}.png", dpi=200)
    plt.close()

    fig, ax = plt.subplots(2, 2, figsize=(14, 10))
    s = steps[steps.step > 1]
    ax[0, 0].errorbar(s.step, s.kalibr_pad, yerr=1.96 * s.kalibr_std / np.sqrt(s.uzorak), marker="o", capsize=3)
    ax[0, 0].set(title="Promjena u odnosu na P1 po koracima (95% CI)", xlabel="korak", ylabel="kalibr. pad %")
    ax[0, 1].barh(portals.portal_id, portals.relativni_pad_pp, xerr=portals.ci95_rel)
    ax[0, 1].axvline(0, color="black", lw=.8)
    ax[0, 1].invert_yaxis()
    ax[0, 1].set(title="Portali u odnosu na prosjek iste kaskade", xlabel="procentni poeni")
    bins = pd.cut(trans.delay_minutes, [-1, 30, 60, 180, 360, 720, 1440, np.inf],
                  labels=["≤30m", "30-60m", "1-3h", "3-6h", "6-12h", "12-24h", ">24h"])
    d = trans.groupby(bins, observed=False).cal_loss_pct.mean()
    ax[1, 0].bar(d.index.astype(str), d.values)
    ax[1, 0].set(title="Kašnjenje i promjena sadržaja", ylabel="kalibr. pad %")
    ax[1, 1].scatter(portals.omjer_duzine, portals.kalibr_pad)
    for r in portals.itertuples():
        ax[1, 1].annotate(r.portal_id, (r.omjer_duzine, r.kalibr_pad), fontsize=8)
    ax[1, 1].set(title="Dužina teksta i promjena", xlabel="medijan omjera dužine (Pk / P1)",
                 ylabel="kalibr. pad %")
    plt.tight_layout()
    plt.savefig(results_dir / f"fig3_pregled_{model_key}.png", dpi=200)
    plt.close()
    return nodes


def save_results(df, dfc, steps, trans, portals, nodes, quality, has_ts, calib, results_dir: Path,
                 model_key: str, model_hf_name: str, model_num: int, max_seq_length: int, report: Report):
    """Snima CSV/JSON/MD/TXT fajlove i automatske zaključke."""
    # kolone modela dobijaju prefiks s imenom modela (kao kod ostalih modela)
    model_cols = ["z_above_noise", "sim_origin", "sim_prev", "raw_loss_pct", "cal_loss_pct",
                  "title_sim_origin", "title_drift_gap"]
    csv_path = results_dir / f"eval_model_{model_num}_{model_key}.csv"
    df.rename(columns={k: f"{model_key}_{k}" for k in model_cols}).to_csv(csv_path, index=False)
    dfc.to_csv(results_dir / f"cascades_model_{model_num}_{model_key}.csv", index=False)

    auc, sep = calib["auc"], calib["sep"]
    s2 = steps[steps.step == 2].kalibr_pad.iloc[0]
    sl = steps.iloc[-1]
    best, worst, src = portals.iloc[0], portals.iloc[-1], nodes.iloc[0]
    verdict = "dobro" if auc >= 0.95 else "umjereno" if auc >= 0.80 else "slabo"

    Z = [f"# Zaključci: {model_hf_name}", ""]
    Z.append(f"1. **Provjera modela:** AUC = {auc:.3f}, razmak d = {sep:.2f}. "
             f"Model {verdict} razlikuje članke iz iste kaskade od nasumičnih.")
    Z.append(f"2. **Gdje nastaje promjena:** već kod drugog portala (P2) kalibrisani pad je {s2:.1f}%, "
             f"a kod P{int(sl.step)} {sl.kalibr_pad:.1f}% (razlika {sl.kalibr_pad - s2:+.1f} p.p.). "
             f"Kasniji koraci imaju manji uzorak ({int(sl.uzorak)} članaka).")
    Z.append(f"3. **Portali (na istim događajima):** najmanje odstupa od izvora {best.portal_id} "
             f"({best.relativni_pad_pp:+.2f} p.p.), a najviše {worst.portal_id} ({worst.relativni_pad_pp:+.2f} p.p.).")
    Z.append(f"4. **Tok vijesti:** najizraženiji neto izvor u grafu je {src.portal_id} (neto_izvor = {src.neto_izvor}).")
    Z.append(f"5. **Naslovi:** prosječna sličnost teksta s P1 je {trans.sim_origin.mean():.3f}, "
             f"a naslova {trans.title_sim_origin.mean():.3f}.")
    kept = steps[steps.step > 1].zadrzane_cinjenice
    if kept.notna().any():
        Z.append(f"6. **Činjenice:** kasniji članci u prosjeku sadrže {trans.facts_retained_pct.mean():.1f}% "
                 f"brojeva i imena iz P1 (P2: {kept.iloc[0]:.1f}%, P{int(sl.step)}: {kept.iloc[-1]:.1f}%).")
    Z += ["", "## Ograničenja (navesti u izvještaju)",
          "- Mjeri se semantička udaljenost od P1, a ne direktno izgubljene činjenice: "
          "dodavanje novog sadržaja također povećava 'pad'.",
          "- Kaskade su filtrirane po sličnosti (E5), pa su jako izmijenjene verzije vjerovatno izbačene "
          "i promjena je potcijenjena.",
          "- Redoslijed zavisi od tačnosti vremena objave (vidjeti provjeru podataka).",
          "- Graf je procjena toka vijesti na osnovu vremena i sličnosti, ne dokaz preuzimanja."]
    if has_ts and (quality.ponoc_pct > 5).any():
        bad = ", ".join(quality[quality.ponoc_pct > 5].portal_id)
        Z.append(f"- **UPOZORENJE:** portali {bad} imaju više od 5% članaka s vremenom tačno 00:00. "
                 "Provjeriti prije zaključaka o tome ko je prvi.")
    text = "\n".join(Z)
    print("\n" + text)
    (results_dir / f"zakljucci_model_{model_num}_{model_key}.md").write_text(text, encoding="utf-8")
    (results_dir / f"izvjestaj_model_{model_num}_{model_key}.txt").write_text("\n".join(report.lines), encoding="utf-8")

    last = df[df.is_last == 1]
    payload = {
        "model_key": model_key, "model_hf_name": model_hf_name, "max_seq_length": max_seq_length,
        "baseline_random_sim": calib["baseline_sim"], "baseline_random_std": calib["baseline_std"],
        "auc_related_vs_random": auc, "separation_d": sep,
        "p1_to_plast_sim_mean": float(dfc.final_sim_origin.mean()),
        "p1_to_plast_sim_std": float(dfc.final_sim_origin.std()),
        "p1_to_plast_raw_loss_mean": float(dfc.final_raw_loss_pct.mean()),
        "p1_to_plast_raw_loss_std": float(dfc.final_raw_loss_pct.std()),
        "p1_to_plast_cal_loss_mean": float(dfc.final_cal_loss_pct.mean()),
        "p1_to_plast_cal_loss_std": float(dfc.final_cal_loss_pct.std()),
        "p1_to_plast_z_mean": float(last.z_above_noise.mean()),
        "p1_to_plast_cal_loss_same_lang_mean": float(last[last.cross_lingual == 0].cal_loss_pct.mean()),
        "step_curve": json.loads(steps.rename(columns={
            "uzorak": "broj_clanaka", "kasnjenje_min": "prosj_kasnjenje_min", "slicnost": "sim_origin_mean",
            "slicnost_std": "sim_origin_std", "sirovi_pad": "raw_loss_mean", "kalibr_pad": "cal_loss_mean",
            "kalibr_std": "cal_loss_std", "slicnost_naslova": "title_sim_mean"}).to_json(orient="records")),
        "portal_stats": json.loads(portals.rename(columns={
            "prenosa": "broj_prenosa", "kalibr_pad": "cal_loss_mean", "std": "cal_loss_std",
            "mutacija_naslova": "title_drift_mean"}).to_json(orient="records")),
    }
    json_path = results_dir / f"summary_model_{model_num}_{model_key}.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSvi rezultati za Model {model_num} sačuvani u: {results_dir.resolve()}")


def main() -> None:
    args = parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    report = Report(args.results_dir)

    cascades, articles = load_cascades(args.input)
    if not cascades:
        print("Ulazni fajl je prazan. Nema kaskada za evaluaciju.")
        return
    article_ids = list(articles)
    aid_to_idx = {a: i for i, a in enumerate(article_ids)}

    quality, english, midnight, has_ts = check_data_quality(articles, article_ids, report, args.model_key)

    full_embs, title_embs = compute_embeddings(
        articles, article_ids, args.model, args.max_seq_length, args.batch_size,
        args.results_dir / f"embeddings_{args.model_key}.npz", args.recompute, report)

    calib = calibrate_and_validate(cascades, aid_to_idx, full_embs, args.num_random_pairs, args.seed,
                                   args.model, args.results_dir, args.model_key, report)

    df, dfc, dfe = evaluate_cascades(
        cascades, articles, article_ids, aid_to_idx, full_embs, title_embs,
        calib["baseline_sim"], calib["baseline_std"], english, midnight, has_ts)

    steps, trans, portals = build_report(df, dfc, args.max_step, args.top_k, args.results_dir,
                                         args.model_key, report)
    nodes = build_graph(dfe, steps, trans, portals, args.results_dir, args.model_key, report)
    save_results(df, dfc, steps, trans, portals, nodes, quality, has_ts, calib, args.results_dir,
                 args.model_key, args.model, args.model_num, args.max_seq_length, report)


if __name__ == "__main__":
    main()
"""KIR (Key Information Retention): zadržavanje ključnih informacija kroz kaskade.

Iz članaka svake kaskade izdvaja informacijske jedinice (imena osoba, institucija i
mjesta, brojeve s pojmom i datume), spaja ih u skup jedinica događaja i za svaki par
(jedinica, članak) određuje status PRISUTNA / IZOSTAVLJENA / IZMIJENJENA. Iz statusa
računa KIR, gubitak = 1 - KIR, ponderisani KIR, iskrivljavanje, dodate informacije i
pokrivenost ključnih jedinica, te ih poredi sa embedding modelima iz results/ foldera.

Primjer: prva vijest navodi Tuzlu, 11 poginulih, 38 povrijeđenih i ministra Rimca.
Ako drugi portal pominje samo Tuzlu i 11 poginulih, KIR = 50 %, gubitak = 50 %.

"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # grafikon se samo snima u fajl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, cohen_kappa_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from rapidfuzz import fuzz

    def ratio(a, b):
        """Sličnost dva zapisa (0-1)."""
        return fuzz.ratio(a, b) / 100.0

except ImportError:  # sporija rezerva iz standardne biblioteke
    from difflib import SequenceMatcher

    def ratio(a, b):
        """Sličnost dva zapisa (0-1)."""
        return SequenceMatcher(None, a, b).ratio()


# fmt: off
MEDIA_STOP = {"fena", "klix", "klix ba", "avaz", "dnevni avaz", "n1", "rse", "radio slobodna evropa", "buka", "vijesti ba",
              "bljesak", "bljesak info", "crna hronika", "foto", "video", "saopcenje", "anadolija", "aa", "hina", "srna",
              "facebook", "instagram", "twitter", "x", "youtube", "tiktok", "telegram"}
# fmt: on


def parse_args():
    parser = argparse.ArgumentParser(
        description="KIR: zadržavanje ključnih informacija kroz kaskade (Model 6)."
    )
    parser.add_argument(
        "korak",
        choices=["pravila", "klasifikator"],
        help="pravila = baseline rezultati i uzorak za označavanje; klasifikator = treniranje na ručnim oznakama i konačni rezultati.",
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
        help="Folder sa rezultatima svih modela; KIR snima u podfolder kir/ (podrazumijevano: results).",
    )
    parser.add_argument(
        "--gold",
        type=Path,
        default=None,
        help="CSV sa ručnim oznakama (podrazumijevano: <results-dir>/kir/gold_oznake.csv).",
    )
    parser.add_argument(
        "--num-cascades",
        type=int,
        default=400,
        help="Veličina stratifikovanog uzorka kaskada; 0 = sve (podrazumijevano: 400).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed za izbor uzorka (podrazumijevano: 42).")
    parser.add_argument(
        "--limit", type=int, default=None, help="Probno pokretanje na zadatom broju kaskada, bez izvještaja."
    )
    parser.add_argument(
        "--ner",
        choices=["bertic", "regex"],
        default="bertic",
        help="Izdvajanje imena: bertic (NER model) ili regex (velika slova, bez modela; podrazumijevano: bertic).",
    )
    parser.add_argument(
        "--ner-model",
        type=str,
        default="classla/bcms-bertic-ner",
        help="Hugging Face ID NER modela (podrazumijevano: classla/bcms-bertic-ner).",
    )
    parser.add_argument(
        "--sim-backend",
        choices=["tfidf", "bge_m3"],
        default="tfidf",
        help="Sličnost konteksta: tfidf (bez GPU-a) ili bge_m3 (podrazumijevano: tfidf).",
    )
    parser.add_argument(
        "--embed-model",
        type=str,
        default="BAAI/bge-m3",
        help="Model za sličnost rečenica uz --sim-backend bge_m3 (podrazumijevano: BAAI/bge-m3).",
    )
    parser.add_argument(
        "--merge-fuzzy",
        type=float,
        default=0.80,
        help="Prag sličnosti zapisa za spajanje imena, npr. Tuzla/Tuzli (podrazumijevano: 0.80).",
    )
    parser.add_argument(
        "--generic-df",
        type=float,
        default=0.10,
        help="Jedinica u većem udjelu članaka od ovoga je opšta i izbacuje se (podrazumijevano: 0.10).",
    )
    parser.add_argument(
        "--core-min-share",
        type=float,
        default=0.5,
        help="Ključna jedinica: navodi je bar ovaj udio ostalih portala (podrazumijevano: 0.5).",
    )
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Ignoriši keš i ponovo izdvoji jedinice (npr. ako su se promijenili tekstovi ili NER model).",
    )
    args = parser.parse_args()
    if args.limit and args.korak == "klasifikator":
        parser.error("--limit se koristi samo uz korak 'pravila'.")
    return args


def build_config(args):
    """Parametri komandne linije kao rječnik koji koriste ostale funkcije."""
    return {
        "INPUT_CASCADES": args.input,
        "RESULTS_DIR": args.results_dir,
        "N_CASCADES": args.num_cascades or None,
        "SEED": args.seed,
        "NER": args.ner,
        "NER_MODEL": args.ner_model,
        "SIM_BACKEND": args.sim_backend,
        "EMBED_MODEL": args.embed_model,
        "MERGE_FUZZY": args.merge_fuzzy,
        "GENERIC_DF": args.generic_df,
        "CORE_MIN_SHARE": args.core_min_share,
        "RECOMPUTE": args.recompute,
    }


def resolve_paths(cfg):
    """Provjerava ulazni fajl i pravi folder results/kir."""
    inp, res = cfg["INPUT_CASCADES"], cfg["RESULTS_DIR"]
    if not inp.exists():
        raise FileNotFoundError(f"Ulazni fajl nije pronađen: {inp.resolve()}")
    kir_dir = res / "kir"
    kir_dir.mkdir(parents=True, exist_ok=True)
    return inp, res, kir_dir


# 1. Učitavanje, pouzdanost redoslijeda i uzorak

def load_cascades(path):
    """Učitava kaskade iz JSONL fajla."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def annotate_time_precision(cascades, midnight_share=0.5):
    """Označava pouzdanost redoslijeda objava u svakoj kaskadi.

    Portal čija su vremena većinom tačno 00:00:00 dobija time_precision = "date_only".
    Redoslijed je pouzdan ako nijedan takav članak ne dijeli datum s drugim iz kaskade.
    """
    stats = defaultdict(lambda: [0, 0])
    for c in cascades:
        for it in c["chain"]:
            s = stats[it["portal_id"]]
            s[0] += 1
            s[1] += it["timestamp_utc"].endswith("T00:00:00Z")
    date_only = {p for p, (n, m) in stats.items() if m / n > midnight_share}
    for c in cascades:
        dates = [it["timestamp_utc"][:10] for it in c["chain"]]
        reliable = True
        for i, it in enumerate(c["chain"]):
            it["time_precision"] = "date_only" if it["portal_id"] in date_only else "exact"
            if it["time_precision"] == "date_only" and dates.count(dates[i]) > 1:
                reliable = False
        c["order_reliable"] = reliable
    return date_only


def stratified_sample(cascades, n, seed):
    """Uzorak stratifikovan po broju portala i pouzdanosti redoslijeda."""
    if n is None or n >= len(cascades):
        return list(cascades)
    rng = random.Random(seed)
    strata = defaultdict(list)
    for c in cascades:
        size = "5" if c["num_portals"] == 5 else "6" if c["num_portals"] == 6 else "7+"
        strata[(size, c["order_reliable"])].append(c)
    keys = sorted(strata)
    quotas = {k: len(strata[k]) * n / len(cascades) for k in keys}
    alloc = {k: int(q) for k, q in quotas.items()}
    for k in sorted(keys, key=lambda k: quotas[k] - alloc[k], reverse=True)[: n - sum(alloc.values())]:
        alloc[k] += 1
    out = []
    for k in keys:
        out += rng.sample(strata[k], min(alloc[k], len(strata[k])))
    return sorted(out, key=lambda c: c["cascade_id"])


# 2. Tekst: rečenice, normalizacija, brojevi

# fmt: off
ABBREV = {"dr", "mr", "prof", "tzv", "npr", "itd", "br", "sv", "god", "mil", "mlrd", "gosp", "ul", "st", "min", "tj",
          "odn", "sl", "dipl", "ing", "doc", "akad", "pok", "gđa", "vs", "jan", "feb", "mar", "apr", "jun", "jul",
          "aug", "sep", "okt", "nov", "dec", "km", "kg", "m", "h", "ef"}
# fmt: on
SIGNATURE = re.compile(
    r"\(\s*(FENA|SRNA|Hina|Anadolija|AA|Klix|Patria|Tanjug|Beta)\s*\)(\s*[A-ZČĆŽŠĐ]\.\s*){0,3}", re.I
)
DATELINE = re.compile(r"^\s*[A-ZČĆŽŠĐ][A-ZČĆŽŠĐ .-]{2,40},\s*\d{1,2}\.\s*\w+\s*(\(\w+\))?\s*[-–—]\s*")
PAYWALL = re.compile(r"Sadržaj dostupan isključivo pretplatnicima\s+\w+\s+servisa\.?", re.I)
_SPLIT = re.compile(r"(?<=[.!?…])[\"”“'»]?\s+(?=[\"„“«]?[A-ZČĆŽŠĐ0-9])")


def clean_text(text):
    """Uklanja zaglavlje i potpis agencije te napomenu o pretplati."""
    text = PAYWALL.sub(" ", text or "")
    text = DATELINE.sub("", text)
    return SIGNATURE.sub(" ", text)


def split_sentences(text, min_len=25):
    """Dijeli tekst na rečenice; čuva skraćenice, redne brojeve i inicijale."""
    text = re.sub(r"\s+", " ", clean_text(text)).strip()
    out = []
    for p in _SPLIT.split(text):
        if out:
            prev = out[-1]
            m = re.findall(r"(\w+)\.?[\"”“'»]?$", prev)
            last = m[0].lower() if m else ""
            if (
                last in ABBREV
                or (len(last) == 1 and last.isalpha())
                or (last.isdigit() and len(last) <= 2)
                or len(prev) < min_len
            ):
                out[-1] = prev + " " + p
                continue
        out.append(p)
    return [s.strip() for s in out if len(s.strip()) >= min_len]


def norm(s):
    """Mala slova, bez dijakritika i interpunkcije ("Đurđević" -> "djurdjevic")."""
    s = (s or "").lower().replace("đ", "dj")
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s)).strip()


def stem(word, k=4):
    """Grubi korijen riječi: prva k slova."""
    return word[:k]


NUM_RE = re.compile(r"\d+(?:[.,]\d+)*")
# fmt: off
NUM_WORDS = {"dva": 2, "dvije": 2, "dvoje": 2, "dvojica": 2, "tri": 3, "troje": 3, "trojica": 3, "cetiri": 4,
             "cetvoro": 4, "cetvorica": 4, "pet": 5, "petoro": 5, "petorica": 5, "sest": 6, "sestorica": 6, "sedam": 7,
             "osam": 8, "devet": 9, "deset": 10, "jedanaest": 11, "dvanaest": 12, "trinaest": 13, "cetrnaest": 14,
             "petnaest": 15, "sesnaest": 16, "sedamnaest": 17, "osamnaest": 18, "devetnaest": 19, "dvadeset": 20,
             "trideset": 30, "cetrdeset": 40, "pedeset": 50, "sezdeset": 60, "sedamdeset": 70, "osamdeset": 80,
             "devedeset": 90, "sto": 100, "stotinu": 100, "dvjesto": 200, "tristo": 300, "petsto": 500, "hiljadu": 1000, "tisucu": 1000}
# fmt: on


def numbers(text):
    """Skup brojeva kao cijelih dijelova: '06:55' i '06.55' -> {6, 55}; '1.280.000' -> {1280000}; 'deset' -> {10}."""
    out = set()
    for n in NUM_RE.findall(text or ""):
        n = n.rstrip(".,")
        if re.fullmatch(r"\d{1,3}(\.\d{3})+", n):
            out.add(str(int(n.replace(".", ""))))
            continue
        out |= {str(int(p)) for p in re.split(r"[.,]", n) if p and int(p) != 0}
    for h, m in re.findall(r"\b(\d{1,2}):(\d{2})\b", text or ""):
        out |= {str(int(x)) for x in (h, m) if int(x) != 0}
    for w in norm(text).split():
        if w in NUM_WORDS:
            out.add(str(NUM_WORDS[w]))
    return out


# fmt: off
MONTHS = {"janu", "febr", "mart", "apri", "maja", "juna", "juni", "jula", "juli", "augu", "sept", "okto", "nove", "dece",
          "sije", "velj", "ozuj", "trav", "svib", "lipn", "srpn", "kolo", "rujn", "list", "stud", "pros"}
# fmt: on
_FLAT = str.maketrans("čćžšđČĆŽŠĐ", "cczsdCCZSD")  # ista dužina teksta, pa pozicije ostaju iste
UNIT_RE = re.compile(
    r"(?<![\w.,])(\d+(?:[.,:]\d+)*|(?:"
    + "|".join(sorted(NUM_WORDS, key=len, reverse=True))
    + r")\b)\.?\s*-?\s*([a-z]{3,})"
)


def number_units(sentence):
    """Trojke (broj, pojam, zapis): '11 osoba' -> ('11', 'osob', '11 osoba'); '18. marta' -> ('18', 'mart', '18. marta');
    'deset mrtvih' -> ('10', 'mrtv', 'deset mrtvih'); '1,28 miliona' -> ('1 28', 'mili', '1,28 miliona')."""
    flat = sentence.translate(_FLAT).lower()
    out = []
    for m in UNIT_RE.finditer(flat):
        num, word = m.group(1), m.group(2)
        word = word.replace("dj", "d")
        val = " ".join(sorted(numbers(num), key=int)) if num[0].isdigit() else str(NUM_WORDS.get(num, ""))
        if val:
            out.append((val, stem(word), sentence[m.start() : m.end()]))
    return out


# 3. Informacijske jedinice


class BerticNER:
    """Izdvajanje imena NER modelom za BCMS jezike."""

    def __init__(self, model_name):
        import torch
        from transformers import pipeline

        self.p = pipeline(
            "token-classification",
            model=model_name,
            aggregation_strategy="simple",
            device=0 if torch.cuda.is_available() else -1,
        )

    def __call__(self, sentences):
        out = []
        for res in self.p(sentences, batch_size=32):
            ents = []
            for e in res:
                label = e["entity_group"].upper()
                if label.startswith("DERIV"):  # pridjevi izvedeni iz imena ("Titov") nisu jedinica
                    continue
                ents.append((e["word"].replace(" ##", "").replace("##", "").strip(), label))
            out.append(ents)
        return out


# fmt: off
FUNCTION_CAPS = {"kada", "kad", "iz", "u", "na", "za", "od", "do", "ali", "i", "a", "nakon", "prema", "tokom", "tijekom",
                 "ovo", "to", "ova", "ovaj", "ove", "oni", "ona", "on", "kako", "sto", "da", "ne", "po", "sa", "s", "uz",
                 "dok", "jer", "ako", "inace", "takodjer", "takoder", "medjutim", "naime", "foto", "video", "izvor"}
# fmt: on
CAP_SEQ = re.compile(r"\b[A-ZČĆŽŠĐ][\wčćžšđČĆŽŠĐ-]+(?:\s+(?:[A-ZČĆŽŠĐ][\wčćžšđČĆŽŠĐ-]+))*")


class RegexNER:
    """Bez modela: nizovi riječi s velikim slovom. Riječ na početku rečenice uzima se samo ako je akronim ili ima više riječi."""

    def __call__(self, sentences):
        out = []
        for s in sentences:
            ents = []
            for m in CAP_SEQ.finditer(s):
                w = m.group(0)
                at_start = s[: m.start()].strip(' "„“«') == ""
                if at_start and not w.split()[0].isupper():
                    # prva riječ rečenice ima veliko slovo zbog pravopisa, ne zato što je ime
                    w = w.split(" ", 1)[1] if " " in w else ""
                    if not w:
                        continue
                words = w.split()
                while words and norm(words[0]) in FUNCTION_CAPS:  # "Iz Bošnjačkog" -> "Bošnjačkog"
                    words = words[1:]
                if words:
                    ents.append((" ".join(words), "ENT"))
            out.append(ents)
        return out


def extract_units(article, ner):
    """Izdvaja jedinice iz naslova i svih rečenica članka, uz rečenicu iz koje potiču."""
    sents = [article["title"].strip()] + split_sentences(article["text"])
    ents = ner(sents)
    units, seen = [], set()
    for si, (s, es) in enumerate(zip(sents, ents)):
        for surface, label in es:
            n = norm(surface)
            if len(n) < 3 or n in MEDIA_STOP or n.isdigit():
                continue
            key = ("E", n)
            if key not in seen:
                seen.add(key)
                units.append(
                    {"kind": label, "surface": surface, "norm": n, "num": "", "unit": "", "sent": si}
                )
        for val, unit, surface in number_units(s):
            kind = "DATUM" if unit in MONTHS else "BROJ"
            key = ("N", val, unit)
            if key not in seen:
                seen.add(key)
                units.append(
                    {
                        "kind": kind,
                        "surface": surface,
                        "norm": f"{val} {unit}",
                        "num": val,
                        "unit": unit,
                        "sent": si,
                    }
                )
    return units, sents


def extract_all(cascades, cfg, kir_dir):
    """Izdvaja jedinice za sve članke uzorka; rezultat se kešira po članku."""
    path = kir_dir / f"units_raw_{cfg['NER']}.jsonl"
    cache = {}
    if cfg["RECOMPUTE"]:
        path.unlink(missing_ok=True)
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for l in f:
                r = json.loads(l)
                cache[r["article_id"]] = r
    todo = [it for c in cascades for it in c["chain"] if it["article_id"] not in cache]
    todo = list({it["article_id"]: it for it in todo}.values())
    if todo:
        ner = BerticNER(cfg["NER_MODEL"]) if cfg["NER"] == "bertic" else RegexNER()
        with open(path, "a", encoding="utf-8") as f:
            for n, it in enumerate(todo, 1):
                units, sents = extract_units(it, ner)
                r = {"article_id": it["article_id"], "units": units, "sents": sents}
                cache[it["article_id"]] = r
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                if n % 250 == 0:
                    f.flush()
                    print(f"  jedinice: {n}/{len(todo)} članaka")
    print(
        f"Jedinice izdvojene za {len({it['article_id'] for c in cascades for it in c['chain']})} članaka "
        f"(novih: {len(todo)})."
    )
    return cache


# 4. Skup jedinica događaja


def entity_same(a, b, thr):
    """Isto ime: sličan zapis ili kraće ime sadržano u dužem ("Rimac" u "Nediljko Rimac")."""
    if ratio(a, b) >= thr:
        return True
    ta, tb = a.split(), b.split()
    short, long_ = (ta, tb) if len(ta) <= len(tb) else (tb, ta)
    long_stems = {stem(w) for w in long_}
    return len(short) < len(long_) and all(stem(w) in long_stems for w in short)


def unit_key(u):
    return ("N", u["num"], u["unit"]) if u["num"] else ("E", u["norm"])


def generic_keys(cascades, raw, max_df):
    """Opšte jedinice (npr. BiH) koje se javljaju u prevelikom udjelu članaka uzorka."""
    df = Counter()
    n_art = 0
    for c in cascades:
        for it in c["chain"]:
            n_art += 1
            keys = {
                (
                    ("N", u["num"], u["unit"])
                    if u["num"]
                    else ("E", " ".join(stem(w) for w in u["norm"].split()))
                )
                for u in raw[it["article_id"]]["units"]
            }
            df.update(keys)
    return {k for k, v in df.items() if v / max(n_art, 1) > max_df}


def is_generic(u, generic):
    k = ("N", u["num"], u["unit"]) if u["num"] else ("E", " ".join(stem(w) for w in u["norm"].split()))
    return k in generic


def build_unit_pool(cascade, raw, cfg, generic):
    """Spaja iste jedinice iz svih članaka kaskade.

    "11 osoba" i "12 osoba" ostaju dvije jedinice, da bi se prepoznalo iskrivljavanje.
    """
    pool = []
    for pos, it in enumerate(cascade["chain"]):
        r = raw[it["article_id"]]
        for u in r["units"]:
            if is_generic(u, generic):
                continue
            match = None
            for p in pool:
                if bool(p["num"]) != bool(u["num"]):
                    continue
                if u["num"]:
                    if p["num"] == u["num"] and p["unit"] == u["unit"]:
                        match = p
                        break
                elif entity_same(p["norm"], u["norm"], cfg["MERGE_FUZZY"]):
                    match = p
                    break
            if match:
                match["sources"].add(it["article_id"])
                if len(u["norm"]) > len(match["norm"]) and not u["num"]:  # čuvamo puniji oblik imena
                    match["surface"], match["norm"] = u["surface"], u["norm"]
            else:
                pool.append(
                    {
                        **u,
                        "sources": {it["article_id"]},
                        "source_article_id": it["article_id"],
                        "source_step": pos + 1,
                        "context": r["sents"][u["sent"]],
                    }
                )
    for i, p in enumerate(pool):
        p["unit_id"] = f"{cascade['cascade_id']}_{i}"
        p["cascade_id"] = cascade["cascade_id"]
        p["n_sources"] = len(p["sources"])
        p["sources"] = sorted(p["sources"])
    return pool


# 5. Osobine para (jedinica, članak) i status po pravilima

# Osobine para (jedinica, članak):
#   exact             normalizovani zapis jedinice postoji u članku
#   stem_share        udio riječi jedinice čiji se korijen javlja u članku
#   fuzzy_max         najveća sličnost zapisa s nekim imenom iz članka (hvata padeže)
#   num_present       broj se javlja bilo gdje u članku
#   num_unit_present  isti broj s istim pojmom ("11 osoba")
#   unit_other_num    isti pojam s drugim brojem istog reda veličine ("12 osoba")
#   num_rel_diff      relativna razlika do najbližeg broja s istim pojmom (0 = isti)
#   ctx_sim           sličnost izvorne rečenice s najsličnijom rečenicom članka
#   ctx_sim_hit       isto, ali samo među rečenicama koje sadrže jedinicu
#   log_len           log dužine članka
#   is_*              vrsta jedinice
# fmt: off
FEATURES = ["exact", "stem_share", "fuzzy_max", "num_present", "num_unit_present", "unit_other_num", "num_rel_diff",
            "ctx_sim", "ctx_sim_hit", "log_len", "is_number", "is_date", "is_person", "is_org", "is_loc"]
# fmt: on
LABELS = ["PRISUTNA", "IZOSTAVLJENA", "IZMIJENJENA"]


class TfidfSim:
    """Sličnost rečenica pomoću TF-IDF-a nad n-gramima slova."""

    def fit_encode(self, texts):
        X = (
            TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
            .fit_transform(texts)
            .toarray()
        )
        return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)


class BGESim:
    """Sličnost rečenica pomoću embedding modela."""

    def __init__(self, model_name):
        import torch
        from sentence_transformers import SentenceTransformer

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.m = SentenceTransformer(model_name, device=dev)
        self.m.max_seq_length = 256
        if dev == "cuda":
            self.m.half()

    def fit_encode(self, texts):
        e = self.m.encode(
            texts, batch_size=64, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
        ).astype(np.float32)
        return e / np.linalg.norm(e, axis=1, keepdims=True)


def magnitude(val):
    return max(len(x) for x in val.split()) if val else 0


def rel_diff(a, b):
    try:
        x, y = float(max(a.split(), key=len)), float(max(b.split(), key=len))
        return abs(x - y) / max(abs(x), abs(y), 1e-9)
    except ValueError:
        return 1.0


def pair_features(cascade, pool, raw, sim):
    """Računa osobine za svaku jedinicu i svaki članak kaskade."""
    chain = cascade["chain"]
    arts = [raw[it["article_id"]] for it in chain]
    # sličnost konteksta: sve rečenice kaskade i sve rečenice-izvori jedinica u istom prostoru
    all_sents = [s for a in arts for s in a["sents"]]
    offs = np.cumsum([0] + [len(a["sents"]) for a in arts])
    ctx = [u["context"] for u in pool]
    E = sim.fit_encode(all_sents + ctx)
    S_all, C = E[: len(all_sents)], E[len(all_sents) :]
    rows = []
    for pos, (it, a) in enumerate(zip(chain, arts)):
        text_norm = " " + norm(" ".join(a["sents"])) + " "
        text_stems = {stem(w) for w in text_norm.split()}
        art_ents = [u["norm"] for u in a["units"] if not u["num"]]
        art_nums = numbers(" ".join(a["sents"]))
        art_units = [(u["num"], u["unit"], u["sent"]) for u in a["units"] if u["num"]]
        S = S_all[offs[pos] : offs[pos + 1]]
        sims = C @ S.T if len(S) else np.zeros((len(pool), 1))
        sent_norms = [" " + norm(s) + " " for s in a["sents"]]
        for ui, u in enumerate(pool):
            f = dict.fromkeys(FEATURES, 0.0)
            f["is_number"] = float(u["kind"] == "BROJ")
            f["is_date"] = float(u["kind"] == "DATUM")
            f["is_person"], f["is_org"], f["is_loc"] = (float(u["kind"] == k) for k in ("PER", "ORG", "LOC"))
            f["log_len"] = math.log1p(len(" ".join(a["sents"])))
            f["ctx_sim"] = float(sims[ui].max()) if sims.shape[1] else 0.0
            if u["num"]:
                nums = set(u["num"].split())
                f["num_present"] = float(nums <= art_nums)
                same_unit = [(n, si) for n, un, si in art_units if un == u["unit"]]
                hit = [si for n, si in same_unit if n == u["num"]]
                f["num_unit_present"] = float(bool(hit))
                f["unit_other_num"] = float(
                    not hit
                    and not f["num_present"]
                    and any(n != u["num"] and magnitude(n) == magnitude(u["num"]) for n, _ in same_unit)
                )
                f["num_rel_diff"] = min([rel_diff(u["num"], n) for n, _ in same_unit], default=1.0)
                f["exact"] = f["num_unit_present"]
                hit_sents = hit
            else:
                f["exact"] = float(f" {u['norm']} " in text_norm)
                words = u["norm"].split()
                f["stem_share"] = sum(stem(w) in text_stems for w in words) / max(len(words), 1)
                f["fuzzy_max"] = max([ratio(u["norm"], e) for e in art_ents], default=0.0)
                f["num_rel_diff"] = 1.0
                hit_sents = [
                    si for si, sn in enumerate(sent_norms) if all(f" {stem(w)}" in sn for w in words)
                ]
            f["ctx_sim_hit"] = float(
                max([sims[ui, si] for si in hit_sents if si < sims.shape[1]], default=0.0)
            )
            rows.append(
                {
                    "cascade_id": cascade["cascade_id"],
                    "unit_id": u["unit_id"],
                    "article_id": it["article_id"],
                    "portal_id": it["portal_id"],
                    "step": pos + 1,
                    "is_source": it["article_id"] in u["sources"],
                    **f,
                }
            )
    return rows


def rule_status(df):
    """Status po pravilima (baseline, bez učenja)."""
    ent_present = (df.exact > 0) | (df.fuzzy_max >= 0.8) | (df.stem_share >= 1.0)
    num = (df.is_number + df.is_date) > 0
    st = np.where(
        num,
        np.where(
            df.num_unit_present > 0,
            "PRISUTNA",
            np.where(df.unit_other_num > 0, "IZMIJENJENA", "IZOSTAVLJENA"),
        ),
        np.where(ent_present, "PRISUTNA", "IZOSTAVLJENA"),
    )
    return st


# 6. Metrike


def compute_metrics(cascades, units_df, pairs_df, status_col, cfg):
    """Računa metrike po članku; F(P) su jedinice prisutne u članku P.

    KIR(Pk) = |F(P1) i F(Pk)| / |F(P1)|, a W-KIR ponderiše jedinice udjelom portala koji
    ih navode. Pokrivenost ključnih jedinica ne zavisi od toga ko je prvi objavio.
    """
    present = pairs_df[pairs_df[status_col] == "PRISUTNA"].groupby("unit_id").article_id.apply(set).to_dict()
    altered = (
        pairs_df[pairs_df[status_col] == "IZMIJENJENA"].groupby("unit_id").article_id.apply(set).to_dict()
    )
    by_c = units_df.groupby("cascade_id")
    rows, unit_rows = [], []
    for c in cascades:
        if c["cascade_id"] not in by_c.groups:
            continue
        uids = by_c.get_group(c["cascade_id"]).unit_id.tolist()
        chain, n = c["chain"], c["num_portals"]
        pres = {u: present.get(u, set()) for u in uids}
        alt = {u: altered.get(u, set()) for u in uids}
        support = {u: len(pres[u]) for u in uids}
        imp = {u: support[u] / n for u in uids}
        unit_rows += [
            {"unit_id": u, "support_portals": support[u], "importance": round(imp[u], 3)} for u in uids
        ]
        p1 = chain[0]["article_id"]
        F1 = [u for u in uids if p1 in pres[u]]
        w1 = sum(imp[u] for u in F1)
        olen = max(len(chain[0]["text"]), 1)
        for pos, it in enumerate(chain):
            a = it["article_id"]
            Fk = [u for u in uids if a in pres[u]]
            kept = [u for u in F1 if a in pres[u]]
            core = [u for u in uids if (support[u] - (a in pres[u])) / (n - 1) >= cfg["CORE_MIN_SHARE"]]
            rows.append(
                {
                    "cascade_id": c["cascade_id"],
                    "article_id": a,
                    "portal_id": it["portal_id"],
                    "step": pos + 1,
                    "num_portals": n,
                    "origin_portal": chain[0]["portal_id"],
                    "order_reliable": c["order_reliable"],
                    "delay_minutes": it["delay_minutes"],
                    "len_chars": len(it["text"]),
                    "len_ratio": round(len(it["text"]) / olen, 3),
                    "n_units_cascade": len(uids),
                    "n_units_p1": len(F1),
                    "n_units_article": len(Fk),
                    "kir_p1": len(kept) / len(F1) if F1 else np.nan,
                    "loss_p1": 1 - len(kept) / len(F1) if F1 else np.nan,
                    "wkir_p1": sum(imp[u] for u in kept) / w1 if w1 else np.nan,
                    "distortion_p1": len([u for u in F1 if a in alt[u]]) / len(F1) if F1 else np.nan,
                    "added_vs_p1": len([u for u in Fk if u not in F1]) / len(Fk) if Fk else np.nan,
                    "n_core": len(core),
                    "core_coverage": len([u for u in core if a in pres[u]]) / len(core) if core else np.nan,
                    "core_distortion": len([u for u in core if a in alt[u]]) / len(core) if core else np.nan,
                }
            )
    art = pd.DataFrame(rows)
    art["core_coverage_rel_pp"] = 100 * (
        art.core_coverage - art.groupby("cascade_id").core_coverage.transform("mean")
    )
    return art, pd.DataFrame(unit_rows)


def summarize(art):
    """Zbirne tabele po koraku, kašnjenju i portalu. Analize od P1 koriste samo pouzdane kaskade."""
    out = {}
    rel = art[art.order_reliable & (art.step > 1)]
    st = (
        rel[rel.step <= 7]
        .groupby("step")
        .agg(
            n=("cascade_id", "size"),
            gubitak_pct=("loss_p1", "mean"),
            w_kir=("wkir_p1", "mean"),
            iskrivljavanje_pct=("distortion_p1", "mean"),
            dodato_pct=("added_vs_p1", "mean"),
            kasnjenje_med_min=("delay_minutes", "median"),
        )
        .reset_index()
    )
    st["w_gubitak_pct"] = 1 - st.pop("w_kir")
    for col in ["gubitak_pct", "w_gubitak_pct", "iskrivljavanje_pct", "dodato_pct"]:
        st[col] = (100 * st[col]).round(2)
    out["by_step"] = st
    bins = pd.cut(
        rel.delay_minutes,
        [-1, 30, 60, 180, 360, 720, 1440, np.inf],
        labels=["≤30m", "30-60m", "1-3h", "3-6h", "6-12h", "12-24h", ">24h"],
    )
    bd = (
        rel.groupby(bins, observed=False)
        .agg(
            n=("cascade_id", "size"),
            gubitak_pct=("loss_p1", "mean"),
            iskrivljavanje_pct=("distortion_p1", "mean"),
        )
        .reset_index()
    )
    bd = bd.rename(columns={"delay_minutes": "kasnjenje"})
    bd[["gubitak_pct", "iskrivljavanje_pct"]] = (100 * bd[["gubitak_pct", "iskrivljavanje_pct"]]).round(2)
    out["by_delay"] = bd
    g = art.groupby("portal_id")
    out["by_portal"] = (
        pd.DataFrame(
            {
                "clanaka": g.size(),
                "pokrivenost_kljucnih_pct": (100 * g.core_coverage.mean()).round(2),
                "relativno_pp": g.core_coverage_rel_pp.mean().round(2),
                "ci95_pp": g.core_coverage_rel_pp.apply(
                    lambda s: 1.96 * s.std(ddof=1) / math.sqrt(max(len(s.dropna()), 1))
                ).round(2),
                "iskrivljavanje_kljucnih_pct": (100 * g.core_distortion.mean()).round(2),
                "medijan_duzine": g.len_chars.median().astype(int),
            }
        )
        .reset_index()
        .sort_values("relativno_pp", ascending=False)
    )
    last = art[art.order_reliable].sort_values("step").groupby("cascade_id").tail(1)
    out["p1_to_last"] = {
        "kaskada_pouzdanog_redoslijeda": int(last.cascade_id.nunique()),
        "gubitak_P1_Plast_pct": round(100 * last.loss_p1.mean(), 2),
        "gubitak_P1_Plast_std": round(100 * last.loss_p1.std(), 2),
        "w_gubitak_P1_Plast_pct": round(100 * (1 - last.wkir_p1.mean()), 2),
        "iskrivljavanje_P1_Plast_pct": round(100 * last.distortion_p1.mean(), 2),
        "dodato_P1_Plast_pct": round(100 * last.added_vs_p1.mean(), 2),
    }
    return out


# 7. Poređenje sa embedding modelima


def compare_with_embedding_models(art, results_dir, n_boot=1000, seed=42):
    """Spearmanova korelacija sličnosti s P1 (iz eval_model_*.csv) i KIR-a.

    Kontrola je omjer dužine teksta; 95 % interval je bootstrap po kaskadama.
    """
    base = art[(art.step > 1) & art.order_reliable].dropna(subset=["kir_p1"])
    cols = {}
    for path in sorted(results_dir.glob("eval_model_*_*.csv")):
        match = re.fullmatch(r"eval_model_\d+_(.+)\.csv", path.name)
        if match is None:
            continue
        key = match.group(1)
        d = pd.read_csv(path, usecols=lambda c: c in ("cascade_id", "step", f"{key}_sim_origin"))
        if f"{key}_sim_origin" in d:
            cols[key] = d.set_index(["cascade_id", "step"])[f"{key}_sim_origin"]
    m = base.set_index(["cascade_id", "step"])
    for k, s in cols.items():
        m[k] = s
    m["duzina (kontrola)"] = -np.abs(np.log(m.len_ratio.clip(lower=1e-3)))
    m = m.reset_index()
    rng = np.random.default_rng(seed)
    cids = m.cascade_id.unique()
    groups = {c: g.index.values for c, g in m.groupby("cascade_id")}
    rows = []
    for k in list(cols) + ["duzina (kontrola)"]:
        sub = m.dropna(subset=[k])
        rho = spearmanr(sub[k], sub.kir_p1).correlation
        boots = []
        for _ in range(n_boot):
            b = m.loc[np.concatenate([groups[c] for c in rng.choice(cids, len(cids))])].dropna(subset=[k])
            boots.append(spearmanr(b[k], b.kir_p1).correlation)
        lo, hi = np.nanpercentile(boots, [2.5, 97.5])
        rows.append(
            {
                "model": k,
                "spearman_sa_KIR": round(rho, 3),
                "ci95_low": round(lo, 3),
                "ci95_high": round(hi, 3),
                "parova": len(sub),
            }
        )
    return pd.DataFrame(rows).sort_values("spearman_sa_KIR", ascending=False)



# 8. Ručno označavanje (zlatni skup)


def export_gold(cascades, units_df, pairs_df, kir_dir, n_cascades=60, per_cascade=8, seed=7):
    """Snima uzorak parova za ručno označavanje, s više teških slučajeva.

    Oznake: PRISUTNA (ista informacija, makar drugim riječima ili u drugom padežu),
    IZOSTAVLJENA (nema je ili je u drugom značenju), IZMIJENJENA (ista stvar s
    drugačijim podatkom). Postojeće oznake se nikad ne prepisuju.
    """
    rng = random.Random(seed)
    cids = sorted(pairs_df.cascade_id.unique())
    pick = rng.sample(cids, min(n_cascades, len(cids)))
    art = {it["article_id"]: it for c in cascades for it in c["chain"]}
    U = units_df.set_index("unit_id")
    cand = pairs_df[pairs_df.cascade_id.isin(pick) & ~pairs_df.is_source].copy()
    cand["tezak"] = (
        ((cand.fuzzy_max >= 0.5) & (cand.fuzzy_max < 0.8) & (cand.exact == 0))
        | (cand.unit_other_num > 0)
        | ((cand.num_present > 0) & (cand.num_unit_present == 0))
        | ((cand.stem_share > 0) & (cand.stem_share < 1))
    )
    rows = []
    for cid, g in cand.groupby("cascade_id"):
        hard = g[g.tezak].sample(min(int(g.tezak.sum()), per_cascade // 2), random_state=seed)
        rest = g.drop(hard.index)
        parts = [hard] + [
            x.sample(min(len(x), max(1, per_cascade // 4)), random_state=seed)
            for _, x in rest.groupby("status_pravila")
        ]
        rows.append(pd.concat(parts).head(per_cascade))
    s = pd.concat(rows).sample(frac=1, random_state=seed)
    out = pd.DataFrame(
        {
            "pair_id": s.unit_id + "|" + s.article_id.astype(str),
            "cascade_id": s.cascade_id,
            "vrsta": s.unit_id.map(U.kind),
            "jedinica": s.unit_id.map(U.surface),
            "kontekst_jedinice": s.unit_id.map(U.context),
            "naslov_clanka": s.article_id.map(lambda a: art[a]["title"]),
            "tekst_clanka": s.article_id.map(lambda a: art[a]["text"]),
            "anotator_A": "",
            "anotator_B": "",
        }
    )
    path = kir_dir / "gold_oznake.csv"
    if path.exists() and pd.read_csv(path)[["anotator_A", "anotator_B"]].notna().any(axis=None):
        path = kir_dir / f"gold_oznake_novo_{time.strftime('%Y%m%d_%H%M')}.csv"
        print("gold_oznake.csv već ima oznake i NIJE prepisan; novi uzorak je u", path.name)
    out.to_csv(path, index=False)
    print(
        f"Za označavanje: {len(out)} parova iz {out.cascade_id.nunique()} kaskada "
        f"(teških slučajeva: {int(s.tezak.sum())}). Fajl: {path}"
    )


def load_gold(path):
    """Učitava ručne oznake, ispisuje slaganje anotatora i izbacuje neslaganja."""
    g = pd.read_csv(path)
    for c in ("anotator_A", "anotator_B"):
        g[c] = g[c].astype(str).str.strip().str.upper()
    both = g[g.anotator_A.isin(LABELS) & g.anotator_B.isin(LABELS)]
    if len(both):
        print(
            f"Cohenova kappa A–B: {cohen_kappa_score(both.anotator_A, both.anotator_B):.3f} "
            f"(n={len(both)}, slaganje {(both.anotator_A == both.anotator_B).mean():.1%})"
        )
    g = g[g.anotator_A.isin(LABELS) & (~g.anotator_B.isin(LABELS) | (g.anotator_A == g.anotator_B))]
    g = g.assign(gold=g.anotator_A)
    print(
        f"Upotrebljivih oznaka (bez neslaganja): {len(g)} | "
        + ", ".join(f"{k}: {v}" for k, v in g.gold.value_counts().items())
    )
    return g[["pair_id", "cascade_id", "jedinica", "gold"]]


def check_gold(gold, units_df):
    """Upozorava ako oznake ne odgovaraju trenutnim jedinicama.

    ID jedinice zavisi od uzorka i parametara, pa bi se uz drugačije parametre oznaka
    mogla spojiti s pogrešnom jedinicom.
    """
    surface = units_df.set_index("unit_id").surface
    current = gold.pair_id.str.split("|").str[0].map(surface)
    bad = int((current.astype(str).str.strip() != gold.jedinica.astype(str).str.strip()).sum())
    if bad:
        print(
            f"UPOZORENJE: {bad} od {len(gold)} oznaka ne odgovara trenutnim jedinicama. "
            "Pokrenite s istim parametrima i kešom s kojima je napravljen fajl za označavanje."
        )


# 9. Klasifikator


def train_classifier(pairs_df, gold, kir_dir, seed=42):
    """Poredi pravila, logističku regresiju i random forest, pa trenira najbolji.

    Unakrsna validacija je grupisana po kaskadama, da parovi iz iste kaskade ne budu i u
    treningu i u testu. Glavna mjera je macro-F1 jer je IZMIJENJENA rijetka klasa.
    """

    d = pairs_df.assign(pair_id=pairs_df.unit_id + "|" + pairs_df.article_id.astype(str)).merge(
        gold[["pair_id", "cascade_id", "gold"]], on=["pair_id", "cascade_id"]
    )
    X, y, groups = d[FEATURES].values, d.gold.values, d.cascade_id.values
    models = {
        "logisticka_regresija": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=400,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        ),
    }
    n_splits = min(5, len(set(groups)))
    oof = {k: np.empty(len(y), dtype=object) for k in models}
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        for k, m in models.items():
            m.fit(X[tr], y[tr])
            oof[k][te] = m.predict(X[te])
    preds = {"pravila": d.status_pravila.values, **oof}
    rows = []
    for k, p in preds.items():
        f1s = f1_score(y, p, labels=LABELS, average=None, zero_division=0)
        rows.append(
            {
                "pristup": k,
                "macro_F1": round(f1_score(y, p, labels=LABELS, average="macro", zero_division=0), 3),
                "tacnost": round((p == y).mean(), 3),
                **{f"F1_{l}": round(v, 3) for l, v in zip(LABELS, f1s)},
            }
        )
    res = pd.DataFrame(rows).sort_values("macro_F1", ascending=False)
    print(f"Unakrsna validacija po kaskadama ({n_splits} dijelova, {len(y)} označenih parova):")
    print(res.to_string(index=False))
    best = res[res.pristup != "pravila"].iloc[0].pristup
    print(f"\nNajbolji klasifikator: {best}\n")
    print(classification_report(y, preds[best], labels=LABELS, zero_division=0))
    print("Matrica zabune (redovi = tačno, kolone = predviđeno):")
    print(
        pd.DataFrame(
            confusion_matrix(y, preds[best], labels=LABELS), index=LABELS, columns=LABELS
        ).to_string()
    )
    final = models[best].fit(X, y)
    if best == "logisticka_regresija":
        lr = final[-1]
        imp = pd.DataFrame(lr.coef_, index=lr.classes_, columns=FEATURES).T.round(3)
        print("\nKoeficijenti (standardizovane osobine; pozitivno = povećava vjerovatnoću klase):")
    else:
        imp = (
            pd.DataFrame({"vaznost": final.feature_importances_}, index=FEATURES)
            .sort_values("vaznost", ascending=False)
            .round(3)
        )
        print("\nVažnost osobina:")
    print(imp.to_string())
    joblib.dump({"model": final, "features": FEATURES, "name": best}, kir_dir / "kir_klasifikator.joblib")
    res.to_csv(kir_dir / "kir_klasifikator_evaluacija.csv", index=False)
    imp.to_csv(kir_dir / "kir_klasifikator_osobine.csv")
    return final


def apply_classifier(pairs_df, model):
    """Primjenjuje klasifikator na sve parove."""
    p = pairs_df.copy()
    p["status_klasifikator"] = model.predict(p[FEATURES].values)
    p.loc[p.is_source, "status_klasifikator"] = (
        "PRISUTNA"  # članak iz kojeg jedinica potiče je sigurno sadrži
    )
    return p


# 10. Pokretanje i izvještaj


def run(cfg, limit=None):
    """Priprema uzorak, jedinice i osobine parova sa statusom po pravilima."""
    inp, results_dir, kir_dir = resolve_paths(cfg)
    print("Ulaz:", inp, "\nRezultati:", kir_dir)
    cascades = load_cascades(inp)
    date_only = annotate_time_precision(cascades)
    print(
        f"Kaskada: {len(cascades)} | portali samo s datumom: {sorted(date_only)} | "
        f"pouzdan redoslijed: {sum(c['order_reliable'] for c in cascades)}"
    )
    sample = stratified_sample(cascades, cfg["N_CASCADES"], cfg["SEED"])
    if limit:
        sample = random.Random(cfg["SEED"]).sample(sample, min(limit, len(sample)))
    print(
        f"Uzorak: {len(sample)} kaskada, {sum(c['num_portals'] for c in sample)} članaka, "
        f"pouzdanih: {sum(c['order_reliable'] for c in sample)}"
    )
    raw = extract_all(sample, cfg, kir_dir)
    generic = generic_keys(sample, raw, cfg["GENERIC_DF"])
    print(f"Opštih jedinica (izbačeno): {len(generic)}")
    sim = BGESim(cfg["EMBED_MODEL"]) if cfg["SIM_BACKEND"] == "bge_m3" else TfidfSim()
    units, pairs = [], []
    t0 = time.time()
    for n, c in enumerate(sample, 1):
        pool = build_unit_pool(c, raw, cfg, generic)
        if not pool:
            continue
        units += pool
        pairs += pair_features(c, pool, raw, sim)
        if n % 100 == 0:
            print(f"  osobine: {n}/{len(sample)} kaskada ({time.time() - t0:.0f}s)")
    units_df = pd.DataFrame(units).drop(columns=["sent"])
    pairs_df = pd.DataFrame(pairs)
    pairs_df["status_pravila"] = rule_status(pairs_df)
    pairs_df.loc[pairs_df.is_source, "status_pravila"] = "PRISUTNA"
    tag = f"{cfg['NER']}_{cfg['SIM_BACKEND']}" + ("_proba" if limit else "")
    units_df.assign(sources=units_df.sources.apply(json.dumps)).to_csv(
        kir_dir / f"jedinice_{tag}.csv", index=False
    )
    pairs_df.to_csv(kir_dir / f"parovi_{tag}.csv", index=False)
    print(
        f"Jedinica: {len(units_df)} (prosjek {len(units_df) / len(sample):.1f} po kaskadi) | parova: {len(pairs_df)}"
    )
    return {
        "cascades": sample,
        "units": units_df,
        "pairs": pairs_df,
        "results_dir": results_dir,
        "kir_dir": kir_dir,
        "tag": tag,
    }


def report(R, cfg, status_col="status_pravila"):
    """Računa metrike za zadati status, ispisuje izvještaj i snima tabele i grafikon."""
    pairs, units, kir_dir = R["pairs"], R["units"], R["kir_dir"]
    tag = f"{R['tag']}_{status_col.replace('status_', '')}"
    art, ustats = compute_metrics(R["cascades"], units, pairs, status_col, cfg)
    L = []

    def log(s=""):
        print(s)
        L.append(str(s))

    S = summarize(art)
    log(f"# Model 6 (KIR) — {tag}\n")
    nonsrc = pairs[~pairs.is_source]
    log(
        f"Kaskada: {art.cascade_id.nunique()} | članaka: {len(art)} | jedinica: {len(units)} | parova: {len(pairs)}"
    )
    log("Vrste jedinica: " + ", ".join(f"{k} {v}" for k, v in units.kind.value_counts().items()))
    log(
        "Statusi (bez izvornih članaka): "
        + ", ".join(f"{k} {v:.1%}" for k, v in nonsrc[status_col].value_counts(normalize=True).items())
    )
    log("\n## Od P1 do posljednjeg portala (samo kaskade s pouzdanim redoslijedom)")
    for k, v in S["p1_to_last"].items():
        log(f"- {k}: {v}")
    log("\n## Po koraku\n" + S["by_step"].to_string(index=False))
    log("\n## Po kašnjenju u odnosu na P1\n" + S["by_delay"].to_string(index=False))
    log(
        "\n## Portali: pokrivenost ključnih jedinica (relativno = u odnosu na prosjek iste kaskade)\n"
        + S["by_portal"].to_string(index=False)
    )
    cmp = compare_with_embedding_models(art, R["results_dir"])
    log("\n## Koji embedding model najbolje prati KIR (Spearman, 95% CI)\n" + cmp.to_string(index=False))
    ex = (
        nonsrc[nonsrc[status_col] == "IZMIJENJENA"]
        .merge(units[["unit_id", "surface", "context"]], on="unit_id")
        .head(8)
    )
    art_txt = {it["article_id"]: it for c in R["cascades"] for it in c["chain"]}
    log("\n## Primjeri iskrivljavanja (za poster)")
    for r in ex.itertuples():
        a = art_txt[r.article_id]
        unit = units.set_index("unit_id").unit.get(r.unit_id, "")
        hit = next(
            (
                s
                for s in [a["title"]] + split_sentences(a["text"])
                if any(un == unit for _, un, _ in number_units(s))
            ),
            "",
        )
        log(
            f"- kaskada #{r.cascade_id}, {r.portal_id} (korak {r.step}): '{r.surface}'\n"
            f"    izvor:    {r.context[:220]}\n    u članku: {hit[:220]}"
        )
    for k, v in S.items():
        if isinstance(v, pd.DataFrame):
            v.to_csv(kir_dir / f"kir_{k}_{tag}.csv", index=False)
    art.to_csv(kir_dir / f"kir_clanci_{tag}.csv", index=False)
    cmp.to_csv(kir_dir / f"kir_vs_modeli_{tag}.csv", index=False)
    with open(kir_dir / f"kir_summary_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(S["p1_to_last"], f, ensure_ascii=False, indent=2)
    (kir_dir / f"kir_izvjestaj_{tag}.md").write_text("\n".join(L), encoding="utf-8")

    fig, ax = plt.subplots(2, 2, figsize=(14, 10))
    s = S["by_step"]
    for col, mk, lab in [
        ("gubitak_pct", "o-", "gubitak (1−KIR)"),
        ("iskrivljavanje_pct", "s-", "iskrivljavanje"),
        ("dodato_pct", "^-", "dodato"),
    ]:
        ax[0, 0].plot(s.step, s[col], mk, label=lab)
    ax[0, 0].set(title="Jedinice iz P1 po koraku (pouzdan redoslijed)", xlabel="korak", ylabel="%")
    ax[0, 0].legend()
    d = S["by_delay"]
    ax[0, 1].bar(d.kasnjenje.astype(str), d.gubitak_pct)
    ax[0, 1].set(title="Gubitak po kašnjenju u odnosu na P1", ylabel="% jedinica iz P1 koje nedostaju")
    p = S["by_portal"].sort_values("relativno_pp")
    ax[1, 0].barh(p.portal_id, p.relativno_pp, xerr=p.ci95_pp)
    ax[1, 0].axvline(0, color="k", lw=0.8)
    ax[1, 0].set(title="Pokrivenost ključnih jedinica u odnosu na prosjek kaskade", xlabel="procentni poeni")
    c = cmp.sort_values("spearman_sa_KIR")
    ax[1, 1].barh(
        c.model, c.spearman_sa_KIR, xerr=[c.spearman_sa_KIR - c.ci95_low, c.ci95_high - c.spearman_sa_KIR]
    )
    ax[1, 1].set(title="Slaganje modela s KIR-om (Spearman)", xlabel="ρ")
    fig.tight_layout()
    fig.savefig(kir_dir / f"fig_kir_{tag}.png", dpi=200)
    plt.close(fig)
    print(f"\nSvi rezultati sačuvani u: {kir_dir}")


def main():
    args = parse_args()
    cfg = build_config(args)

    if args.limit:
        R = run(cfg, limit=args.limit)
        cols = ["unit_id", "portal_id", "exact", "fuzzy_max", "num_unit_present", "ctx_sim", "status_pravila"]
        print(R["pairs"][cols].head(15).to_string())
        return

    if args.korak == "pravila":
        R = run(cfg)
        report(R, cfg, "status_pravila")
        export_gold(R["cascades"], R["units"], R["pairs"], R["kir_dir"])
        return

    gold_path = args.gold or args.results_dir / "kir" / "gold_oznake.csv"
    if not gold_path.exists():
        raise FileNotFoundError(f"Nema ručnih oznaka: {gold_path}. Prvo pokrenite korak 'pravila'.")
    gold = load_gold(gold_path)
    if gold.empty:
        raise SystemExit(f"U {gold_path} još nema popunjenih oznaka (kolone anotator_A i anotator_B).")
    R = run(cfg)
    check_gold(gold, R["units"])
    model = train_classifier(R["pairs"], gold, R["kir_dir"])
    R["pairs"] = apply_classifier(R["pairs"], model)
    report(R, cfg, "status_klasifikator")


if __name__ == "__main__":
    main()

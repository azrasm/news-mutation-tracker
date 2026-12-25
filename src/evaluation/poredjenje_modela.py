"""Poređenje modela: da li se različiti jezički modeli slažu oko gubitka informacije?

Skripta ne računa embeddinge. Učitava rezultate koje su skripte pojedinačnih modela
sačuvale u results/ (eval_model_*_<key>.csv i summary_model_*_<key>.json) i poredi ih
na istim parovima članaka:

    1. Pouzdanost modela kao mjernog instrumenta: razmak od šuma (d′), AUC, zasićenje skale
    2. Nivo gubitka: prosječni pad P1 -> P_last sa 95 % bootstrap intervalom
    3. Tok gubitka kroz korake propagacije
    4. Slaganje oko kaskada: Spearman, Kendallov W, presjek top 10 %, konsenzus
    5. Slaganje oko portala: rang, Kendallov W, relativni pad
    6. Šta modeli mjere: veza pada sa dužinom teksta, kašnjenjem i promjenom jezika (R²)
    7. Konkretni primjeri kaskada
    8. Sažetak

Pošto modeli imaju različite skale (BERTić ~0,98 za nasumične članke, BGE ~0,33), dio
poređenja se radi na percentilnom rangu gubitka unutar svakog modela (0 = najmanji
gubitak, 100 = najveći), što je nezavisno od skale.

"""

import argparse
import glob
import json
import os
import re
from itertools import combinations

import matplotlib

matplotlib.use("Agg")  # grafici se samo snimaju u fajlove
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

parser = argparse.ArgumentParser(
    description="Poređenje modela: slaganje oko gubitka informacije kroz kaskade."
)
parser.add_argument(
    "--input",
    default="cascades_5plus_clean.jsonl",
    help="Putanja do ulaznog JSONL fajla (podrazumijevano: cascades_5plus_clean.jsonl).",
)
parser.add_argument(
    "--results-dir",
    default="results",
    help="Folder sa rezultatima modela; tu se snima i poređenje (podrazumijevano: results).",
)
args = parser.parse_args()

INPUT_CASCADES = args.input
RESULTS_DIR = args.results_dir
if not os.path.exists(INPUT_CASCADES):
    parser.error(f"ulazni fajl ne postoji: {INPUT_CASCADES} (zadaj putanju sa --input)")
if not os.path.isdir(RESULTS_DIR):
    parser.error(f"folder sa rezultatima ne postoji: {RESULTS_DIR} (zadaj putanju sa --results-dir)")
FIG_DIR = os.path.join(RESULTS_DIR, "figures_poredjenje")
os.makedirs(FIG_DIR, exist_ok=True)

# Lijepi nazivi modela za grafike (ključ = MODEL_KEY iz notebooka modela)
MODEL_LABELS = {
    "bertic": "BERTić",
    "labse": "LaBSE",
    "distiluse": "DistilUSE",
    "mpnet": "MPNet",
    "bge_m3": "BGE-M3",
    "bgem3": "BGE-M3",
    "qwen3": "Qwen3",
    "crosloengual": "CroSloEngual",
}
TOP_SHARE = 0.10  # "najgori" dio kaskada za presjek
N_BOOT = 1000
SEED = 42

# Boje: fiksan redoslijed (model uvijek ima istu boju na svim graficima)
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 160,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#bdbdbd",
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "legend.frameon": False,
    }
)


def end_labels(ax, items, min_gap_frac=0.055):
    """Nazivi serija na kraju linija, razmaknuti da se ne preklapaju. items = [(x, y, tekst)]."""
    if not items:
        return
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * min_gap_frac
    items = sorted(items, key=lambda t: t[1])
    ys = [it[1] for it in items]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    shift = max(0, ys[-1] - (hi - gap / 2))
    ys = [y - shift for y in ys]
    for i in range(len(ys) - 2, -1, -1):
        ys[i] = min(ys[i], ys[i + 1] - gap)
    for (x, y0, txt), y in zip(items, ys):
        ax.text(x + 0.12, y, txt, color=INK, fontsize=9, va="center")


def save(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"   grafik: {path}")


# 0. Učitavanje rezultata svih modela

def model_key(path):
    return re.search(r"eval_model_\d+_(.+)\.csv$", os.path.basename(path)).group(1)


files = {}
for p in sorted(glob.glob(os.path.join(RESULTS_DIR, "eval_model_*_*.csv"))):
    k = model_key(p)
    if k in files:  # isti model snimljen pod dva redna broja -> uzima se noviji fajl
        older, newer = sorted([files[k], p], key=os.path.getmtime)
        print(f"Upozorenje: dva fajla za '{k}', koristi se noviji: {os.path.basename(newer)}")
        p = newer
    files[k] = p

BASE = ["cascade_id", "step", "is_last", "origin_portal", "portal_id", "delay_minutes", "len_ratio"]
W, meta = None, {}
for k, p in files.items():
    d = pd.read_csv(p)
    need = [f"{k}_sim_origin", f"{k}_cal_loss_pct"]
    if any(c not in d.columns for c in need):
        print(f"Preskačem {k}: nema kolona {need}")
        continue
    opt = [
        c for c in (f"{k}_title_sim_origin", f"{k}_title_drift_gap", f"{k}_raw_loss_pct") if c in d.columns
    ]
    cols = need + opt
    d = d[BASE + cols] if W is None else d[["cascade_id", "step"] + cols]
    W = d if W is None else W.merge(d, on=["cascade_id", "step"], how="inner")

    sj = glob.glob(os.path.join(RESULTS_DIR, f"summary_model_*_{k}.json"))
    s = json.load(open(max(sj, key=os.path.getmtime), encoding="utf-8")) if sj else {}
    meta[k] = {
        "hf": s.get("model_hf_name", k),
        "b": s.get("baseline_random_sim", np.nan),
        "b_std": s.get("baseline_random_std", np.nan),
    }

KEYS = list(meta)
LBL = {k: MODEL_LABELS.get(k, k) for k in KEYS}
COL = {k: PALETTE[i % len(PALETTE)] for i, k in enumerate(KEYS)}
assert len(KEYS) >= 2, "Za poređenje su potrebna bar 2 modela u results/."

# Jezik i naslovi računaju se jednom, isto za sve modele (stariji CSV-ovi nemaju kolonu cross_lingual)
EN_W = {
    "the",
    "and",
    "of",
    "to",
    "in",
    "is",
    "for",
    "on",
    "with",
    "that",
    "was",
    "said",
    "by",
    "at",
    "from",
    "has",
    "will",
}
BC_W = {
    "je",
    "i",
    "u",
    "na",
    "da",
    "se",
    "za",
    "od",
    "su",
    "sa",
    "koji",
    "nije",
    "kao",
    "što",
    "sto",
    "će",
    "ce",
    "iz",
    "bi",
}


def lang(t):
    toks = re.findall(r"[a-zA-ZčćžšđČĆŽŠĐ]+", t[:2000].lower())
    return "en" if sum(x in EN_W for x in toks) > sum(x in BC_W for x in toks) else "bcms"


lang_rows, titles = [], {}
with open(INPUT_CASCADES, encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        c = json.loads(line)
        ch = c["chain"]
        o_lang = lang(ch[0]["title"] + " " + ch[0]["text"])
        titles[c["cascade_id"]] = (ch[0]["title"], ch[-1]["title"], ch[0]["portal_id"], ch[-1]["portal_id"])
        for it in ch:
            lang_rows.append(
                (c["cascade_id"], it["step"], int(lang(it["title"] + " " + it["text"]) != o_lang))
            )
W = W.merge(
    pd.DataFrame(lang_rows, columns=["cascade_id", "step", "cross_lingual"]),
    on=["cascade_id", "step"],
    how="left",
)

T = W[W["step"] > 1].copy()  # svi prenosi (P1 -> Pk, k >= 2)
L = T[T["is_last"] == 1].copy()  # P1 -> P_last, jedan red po kaskadi
for k in KEYS:  # percentilni rang gubitka unutar modela (0-100)
    T[f"{k}_pct"] = T[f"{k}_cal_loss_pct"].rank(pct=True) * 100
    L[f"{k}_pct"] = L[f"{k}_cal_loss_pct"].rank(pct=True) * 100

print(f"Modeli ({len(KEYS)}): " + ", ".join(f"{LBL[k]} [{meta[k]['hf']}]" for k in KEYS))
print(
    f"Zajedničkih parova: {len(T)} | kaskada: {L['cascade_id'].nunique()} | parova sa promjenom jezika: {int(T['cross_lingual'].sum())}"
)

# 1. Koliko je svaki model pouzdan mjerni instrument?
# * Razmak od šuma d′ = (prosječna sličnost članaka iz iste kaskade − prosječna sličnost nasumičnih parova) / σ nasumičnih.
#   Što je veći, model jasnije razlikuje "ista vijest" od "nepovezana vijest".
# * AUC = vjerovatnoća da je par iz iste kaskade sličniji od nasumičnog para (0,5 = model ne razlikuje, 1 = savršeno).
#   Računa se uz normalnu aproksimaciju šuma iz kalibracije (prosjek b i σ iz 3.000 nasumičnih parova).
# * Zasićenje = udio parova sa kalibrisanim padom tačno 100 % (sličnost ispod prosjeka šuma). Visok udio znači da
#   skala "puca" i da model povezane vijesti vidi kao nepovezane.

same = T[T["cross_lingual"] == 0]
rel = []
for k in KEYS:
    s = same[f"{k}_sim_origin"]
    b, sd = meta[k]["b"], meta[k]["b_std"]
    rel.append(
        {
            "model": LBL[k],
            "šum b": b,
            "σ šuma": sd,
            "sličnost iste kaskade": s.mean(),
            "d′": (s.mean() - b) / sd if sd == sd else np.nan,
            "AUC": norm.cdf((s - b) / sd).mean() if sd == sd else np.nan,
            "zasićenje 100 % (%)": (T[f"{k}_cal_loss_pct"] >= 99.999).mean() * 100,
            "pad = 0 % (%)": (T[f"{k}_cal_loss_pct"] <= 0.001).mean() * 100,
        }
    )
rel = pd.DataFrame(rel).set_index("model")
print(rel.round(4).to_string())

# Grafik: raspodjela sličnosti parova iz iste kaskade naspram normalne aproksimacije šuma
ncol = min(3, len(KEYS))
nrow = int(np.ceil(len(KEYS) / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.0 * nrow), squeeze=False)
for ax, k in zip(axes.flat, KEYS):
    s = same[f"{k}_sim_origin"]
    b, sd = meta[k]["b"], meta[k]["b_std"]
    lo = min(s.quantile(0.005), b - 3 * sd) if sd == sd else s.min()
    bins = np.linspace(lo, 1, 60)
    ax.hist(
        s,
        bins=bins,
        density=True,
        color=COL[k],
        alpha=0.85,
        edgecolor="white",
        linewidth=0.5,
        label="parovi iz iste kaskade",
    )
    if sd == sd:
        x = np.linspace(lo, 1, 300)
        ax.plot(x, norm.pdf(x, b, sd), color=INK2, lw=2, ls="--", label="šum (normalna aproks.)")
    ax.set_title(f"{LBL[k]}   d′ = {rel.loc[LBL[k], 'd′']:.2f}", loc="left")
    ax.set_xlabel("kosinusna sličnost s izvornikom P1")
    ax.set_yticks([])
for ax in axes.flat[len(KEYS) :]:
    ax.axis("off")
axes.flat[0].legend(loc="upper left", fontsize=8)
fig.suptitle(
    "Koliko jasno model odvaja istu vijest od nepovezanih vijesti", x=0.01, ha="left", fontweight="bold"
)
fig.tight_layout()
save(fig, "01_razdvajanje_od_suma.png")

# 2. Nivo gubitka: prosječni pad P1 → P_last (95 % bootstrap interval po kaskadama)
rng = np.random.default_rng(SEED)
Ls = L[L["cross_lingual"] == 0]
idx = rng.integers(0, len(Ls), size=(N_BOOT, len(Ls)))
lvl = []
for k in KEYS:
    v = Ls[f"{k}_cal_loss_pct"].to_numpy()
    boots = v[idx].mean(axis=1)
    lvl.append(
        {
            "model": LBL[k],
            "key": k,
            "pad svi (%)": L[f"{k}_cal_loss_pct"].mean(),
            "pad isti jezik (%)": v.mean(),
            "CI 2.5 %": np.percentile(boots, 2.5),
            "CI 97.5 %": np.percentile(boots, 97.5),
            "std (%)": v.std(ddof=1),
            "medijan (%)": np.median(v),
        }
    )
lvl = pd.DataFrame(lvl).set_index("model")
print(lvl.drop(columns="key").round(2).to_string())
cons = lvl["pad isti jezik (%)"]
print(
    f"\nRaspon prosječnog pada među modelima: {cons.min():.1f} % – {cons.max():.1f} % (medijan modela {cons.median():.1f} %)"
)
wo = lvl.drop(index=LBL.get("bertic", "_")) if "bertic" in KEYS else lvl
print(
    f"Bez BERTića (model nije treniran za sličnost): {wo['pad isti jezik (%)'].min():.1f} % – {wo['pad isti jezik (%)'].max():.1f} %"
)

fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(KEYS) + 1.2))
order = lvl.sort_values("pad isti jezik (%)").index
data = [Ls[f"{lvl.loc[m, 'key']}_cal_loss_pct"] for m in order]
_bpkw = dict(
    widths=0.55,
    patch_artist=True,
    showfliers=False,
    medianprops=dict(color="white", lw=2),
    whiskerprops=dict(color=INK2),
    capprops=dict(color=INK2),
)
try:
    bp = ax.boxplot(data, orientation="horizontal", **_bpkw)  # matplotlib >= 3.10
except TypeError:
    bp = ax.boxplot(data, vert=False, **_bpkw)  # starije verzije
for patch, m in zip(bp["boxes"], order):
    patch.set_facecolor(COL[lvl.loc[m, "key"]])
    patch.set_edgecolor("white")
for i, m in enumerate(order, start=1):
    r = lvl.loc[m]
    ax.plot(r["pad isti jezik (%)"], i, marker="D", ms=7, color=INK, mec="white", zorder=5)
    ax.text(
        101,
        i,
        f"{r['pad isti jezik (%)']:.1f} %  [{r['CI 2.5 %']:.1f}–{r['CI 97.5 %']:.1f}]",
        va="center",
        fontsize=9,
        color=INK,
    )
ax.set_yticks(range(1, len(order) + 1), order)
ax.set_xlim(0, 100)
ax.set_xlabel("kalibrisani pad P1 → P_last (%), kaskade bez promjene jezika")
ax.set_title("Nivo gubitka po modelu (kutija = 25–75 %, romb = prosjek, u zagradi 95 % CI)", loc="left")
ax.grid(axis="y", visible=False)
save(fig, "02_nivo_gubitka.png")

# 3. Tok gubitka kroz korake propagacije
# Kriva "svi" koristi sve kaskade, ali na P6 i P7 ostaju samo kaskade sa 6–7 portala (drugačiji uzorak).
# Zato se računa i uravnotežena kriva samo na kaskadama koje imaju sve korake P2–P7, pa je uzorak isti na svakom
# koraku. Nagib = prosječni porast pada po koraku (linearna regresija).
full_ids = same.groupby("cascade_id")["step"].max()
full_ids = full_ids[full_ids >= 7].index
bal = same[same["cascade_id"].isin(full_ids) & (same["step"] <= 7)]
curve_rows = []
for k in KEYS:
    for name, src in (("svi", same[same["step"] <= 7]), ("uravnoteženo", bal)):
        g = src.groupby("step")[f"{k}_cal_loss_pct"]
        m, se = g.mean(), g.std() / np.sqrt(g.count())
        slope = np.polyfit(src["step"], src[f"{k}_cal_loss_pct"], 1)[0] if len(src) else np.nan
        curve_rows.append(
            {
                "model": LBL[k],
                "uzorak": name,
                "P2 (%)": m.get(2, np.nan),
                "P_max (%)": m.iloc[-1],
                "porast P2→kraj (p.p.)": m.iloc[-1] - m.get(2, np.nan),
                "nagib (p.p./korak)": slope,
                "monoton rast": bool(np.all(np.diff(m.values) > 0)),
            }
        )
curves = pd.DataFrame(curve_rows)
print(f"Uravnoteženi uzorak: {len(full_ids)} kaskada sa svim koracima P2–P7\n")
print(curves.round(2).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for ax, (name, src, ycol, ttl) in zip(
    axes,
    [
        ("svi", same[same["step"] <= 7], "cal", "Kalibrisani pad (%), sve kaskade"),
        ("uravnoteženo", bal, "pct", f"Percentilni rang gubitka, uravnoteženo (n = {len(full_ids)})"),
    ],
):
    ends = []
    for k in KEYS:
        col = f"{k}_cal_loss_pct" if ycol == "cal" else f"{k}_pct"
        g = src.groupby("step")[col]
        m, se = g.mean(), g.std() / np.sqrt(g.count())
        ax.fill_between(m.index, m - 1.96 * se, m + 1.96 * se, color=COL[k], alpha=0.15, lw=0)
        ax.plot(m.index, m.values, color=COL[k], lw=2, marker="o", ms=5, mec="white", label=LBL[k])
        ends.append((m.index[-1], m.values[-1], LBL[k]))
    ax.set_xticks(range(2, 8), [f"P{i}" for i in range(2, 8)])
    ax.set_xlim(1.8, 8.1)
    ax.set_title(ttl, loc="left")
    ax.set_xlabel("korak propagacije")
    end_labels(ax, ends)
fig.suptitle("Kako gubitak raste kroz korake (traka = 95 % interval)", x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
save(fig, "03_tok_po_koracima.png")


# 4. Da li se modeli slažu koje kaskade gube najviše?
# * Spearman ρ između svaka dva modela, na svim prenosima (P1 → Pk) bez promjene jezika.
# * Kendallov W (koeficijent saglasnosti): jedan broj za sve modele zajedno, 0 = nema slaganja, 1 = potpuno slaganje.
# * Presjek top 10 %: koliko se "najgorih" kaskada poklapa (slučajno bi bilo 10 %).
# * Slaganje sa konsenzusom: korelacija modela sa prosječnim rangom SVIH OSTALIH modela. Model sa najnižom
#   vrijednošću je "odstupnik".
def kendall_w(R):
    n, m = R.shape
    Rs = R.sum(axis=1)
    return 12 * ((Rs - Rs.mean()) ** 2).sum() / (m**2 * (n**3 - n))


pct_cols = [f"{k}_pct" for k in KEYS]
same_p = T[T["cross_lingual"] == 0]
rho = same_p[[f"{k}_cal_loss_pct" for k in KEYS]].corr(method="spearman")
rho.index = rho.columns = [LBL[k] for k in KEYS]
rho_last = L[L["cross_lingual"] == 0][[f"{k}_cal_loss_pct" for k in KEYS]].corr(method="spearman")
rho_last.index = rho_last.columns = [LBL[k] for k in KEYS]

Wk = kendall_w(same_p[[f"{k}_cal_loss_pct" for k in KEYS]].rank().to_numpy(dtype=float))
Wk_no = (
    kendall_w(same_p[[f"{k}_cal_loss_pct" for k in KEYS if k != "bertic"]].rank().to_numpy(dtype=float))
    if "bertic" in KEYS and len(KEYS) > 2
    else np.nan
)

Ls_ = L[L["cross_lingual"] == 0]
top_n = max(1, int(len(Ls_) * TOP_SHARE))
tops = {k: set(Ls_.nlargest(top_n, f"{k}_cal_loss_pct")["cascade_id"]) for k in KEYS}
overlap = pd.DataFrame(
    [[len(tops[a] & tops[b]) / top_n * 100 for b in KEYS] for a in KEYS],
    index=[LBL[k] for k in KEYS],
    columns=[LBL[k] for k in KEYS],
)

loo = {}
for k in KEYS:
    others = [f"{o}_pct" for o in KEYS if o != k]
    loo[LBL[k]] = same_p[f"{k}_pct"].corr(same_p[others].mean(axis=1), method="spearman")
loo = pd.Series(loo).sort_values(ascending=False)

print("Spearman ρ, svi prenosi (isti jezik):")
print(rho.round(3).to_string())
print("\nSpearman ρ, samo P1 -> P_last:")
print(rho_last.round(3).to_string())
off = rho.where(~np.eye(len(rho), dtype=bool)).stack()
print(f"\nProsječni ρ između parova modela: {off.mean():.3f} (min {off.min():.3f}, max {off.max():.3f})")
print(f"Kendallov W (svi modeli): {Wk:.3f}" + (f" | bez BERTića: {Wk_no:.3f}" if Wk_no == Wk_no else ""))
print(f"\nPresjek top {int(TOP_SHARE * 100)} % kaskada (slučajno očekivano: {TOP_SHARE * 100:.0f} %):")
print(overlap.round(1).to_string())
print("\nSlaganje modela sa konsenzusom ostalih (Spearman):")
print(loo.round(3).to_string())


def heat(ax, M, title, fmt, vmin, vmax, cmap):
    im = ax.imshow(M.values, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(M)), M.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(M)), M.index)
    ax.grid(False)
    for i in range(len(M)):
        for j in range(len(M)):
            v = M.values[i, j]
            ax.text(
                j,
                i,
                fmt.format(v),
                ha="center",
                va="center",
                fontsize=9,
                color="white" if (v - vmin) / (vmax - vmin) > 0.55 else INK,
            )
    ax.set_title(title, loc="left")
    return im


fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
heat(axes[0], rho, "Spearman ρ gubitka po paru članaka", "{:.2f}", 0, 1, "Blues")
heat(axes[1], overlap, f"Presjek top {int(TOP_SHARE * 100)} % kaskada (%)", "{:.0f}", 0, 100, "Blues")
fig.suptitle(
    f"Slaganje modela oko pojedinačnih kaskada   (Kendallov W = {Wk:.2f})",
    x=0.01,
    ha="left",
    fontweight="bold",
)
fig.tight_layout()
save(fig, "04_slaganje_kaskade.png")

# Najsličniji i najrazličitiji par modela: gustina tačaka
pairs = sorted(((rho.loc[LBL[a], LBL[b]], a, b) for a, b in combinations(KEYS, 2)))
fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
for ax, (r, a, b), ttl in zip(axes, [pairs[-1], pairs[0]], ["Najveće slaganje", "Najmanje slaganje"]):
    ax.hexbin(same_p[f"{a}_pct"], same_p[f"{b}_pct"], gridsize=35, cmap="Blues", mincnt=1, linewidths=0.2)
    ax.plot([0, 100], [0, 100], color=INK2, lw=1, ls="--")
    ax.set_xlabel(f"{LBL[a]}: percentilni rang gubitka")
    ax.set_ylabel(f"{LBL[b]}: percentilni rang gubitka")
    ax.set_title(f"{ttl}: {LBL[a]} vs {LBL[b]} (ρ = {r:.2f})", loc="left")
    ax.grid(False)
fig.tight_layout()
save(fig, "05_par_modela.png")


# 5. Da li se modeli slažu oko portala?
# * Rang portala po prosječnom padu (1 = najmanji gubitak) i Kendallov W za portale.
# * Relativni pad = prosječni percentilni rang prenosa tog portala − 50. Negativno = portal čuva više od prosjeka.
#   Ova mjera je uporediva između modela jer ne zavisi od skale.

pr = pd.DataFrame(
    {LBL[k]: same_p.groupby("portal_id")[f"{k}_cal_loss_pct"].mean().rank().astype(int) for k in KEYS}
)
rel_p = pd.DataFrame({LBL[k]: same_p.groupby("portal_id")[f"{k}_pct"].mean() - 50 for k in KEYS})
W_portal = kendall_w(pr.to_numpy(dtype=float))
pr["prosj. rang"] = pr.mean(axis=1)
pr["raspon"] = pr[[LBL[k] for k in KEYS]].max(axis=1) - pr[[LBL[k] for k in KEYS]].min(axis=1)
pr = pr.sort_values("prosj. rang")
print(f"Kendallov W za redoslijed portala: {W_portal:.3f}\n")
print(pr.round(2).to_string())
agree = pr[pr["raspon"] <= 1].index.tolist()
split = pr[pr["raspon"] >= 4].index.tolist()
print(f"\nPortali oko kojih se modeli slažu (raspon ranga ≤ 1): {', '.join(agree) or '-'}")
print(f"Portali oko kojih se razilaze (raspon ranga ≥ 4): {', '.join(split) or '-'}")
print("\nRelativni pad portala (percentilni poeni, negativno = bolje od prosjeka):")
print(rel_p.loc[pr.index].round(1).to_string())

fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1.35]})
M = pr[[LBL[k] for k in KEYS]]
im = axes[0].imshow(M.values, cmap="Blues_r", vmin=1, vmax=len(M) + 2, aspect="auto")
axes[0].set_xticks(range(M.shape[1]), M.columns, rotation=30, ha="right")
axes[0].set_yticks(range(len(M)), M.index)
axes[0].grid(False)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        v = M.values[i, j]
        axes[0].text(j, i, str(v), ha="center", va="center", fontsize=10, color="white" if v <= 4 else INK)
axes[0].set_title(f"Rang portala (1 = najmanji gubitak), W = {W_portal:.2f}", loc="left")

ax = axes[1]
y = np.arange(len(pr))
rp = rel_p.loc[pr.index]
ax.hlines(y, rp.min(axis=1), rp.max(axis=1), color="#cfcfcf", lw=6, zorder=1)
offs = np.linspace(-0.25, 0.25, len(KEYS))
for o, k in zip(offs, KEYS):
    ax.scatter(rp[LBL[k]], y + o, s=42, color=COL[k], edgecolor="white", linewidth=1, zorder=3, label=LBL[k])
ax.axvline(0, color=INK2, lw=1)
ax.set_yticks(y, pr.index)
ax.invert_yaxis()
ax.set_xlabel("relativni pad (percentilni poeni): ← čuva više   |   gubi više →")
ax.set_title("Relativni pad portala po modelu", loc="left")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8, ncol=len(KEYS))
ax.grid(axis="y", visible=False)
fig.tight_layout()
save(fig, "06_portali.png")

# 6. Šta modeli zapravo mjere?
# Ako je pad stvarni gubitak informacije, ne bi trebao snažno zavisiti od formalnih osobina para. Za svaki model:
# * Spearman pada sa log omjera dužine (dopuna ili skraćivanje teksta) i sa apsolutnim log omjerom
#   (bilo kakva promjena dužine), sa kašnjenjem i sa promjenom jezika;
# * R² linearnog modela koji percentilni rang gubitka objašnjava samo tim formalnim faktorima (+ korak).
#   Visok R² = model u velikoj mjeri mjeri dužinu/jezik, a ne sadržaj.
# * Kazna za prevod = razlika prosječnog percentilnog ranga parova sa promjenom jezika i bez nje.
X = T.copy()
X["log_len"] = np.log(X["len_ratio"].clip(lower=1e-3))
X["abs_log_len"] = X["log_len"].abs()
X["log_delay"] = np.log1p(X["delay_minutes"].clip(lower=0))
F = np.column_stack(
    [np.ones(len(X)), X["log_len"], X["abs_log_len"], X["log_delay"], X["cross_lingual"], X["step"]]
)
conf = []
for k in KEYS:
    y_ = X[f"{k}_pct"].to_numpy()
    beta, *_ = np.linalg.lstsq(F, y_, rcond=None)
    r2 = 1 - ((y_ - F @ beta) ** 2).sum() / ((y_ - y_.mean()) ** 2).sum()
    conf.append(
        {
            "model": LBL[k],
            "key": k,
            "ρ log dužine": X[f"{k}_pct"].corr(X["log_len"], method="spearman"),
            "ρ |log dužine|": X[f"{k}_pct"].corr(X["abs_log_len"], method="spearman"),
            "ρ kašnjenje": X[f"{k}_pct"].corr(X["log_delay"], method="spearman"),
            "R² formalni faktori": r2,
            "pad isti jezik (%)": X.loc[X.cross_lingual == 0, f"{k}_cal_loss_pct"].mean(),
            "pad promjena jezika (%)": X.loc[X.cross_lingual == 1, f"{k}_cal_loss_pct"].mean(),
            "kazna za prevod (perc. poeni)": X.loc[X.cross_lingual == 1, f"{k}_pct"].mean()
            - X.loc[X.cross_lingual == 0, f"{k}_pct"].mean(),
        }
    )
conf = pd.DataFrame(conf).set_index("model")
print(conf.drop(columns="key").round(3).to_string())

fig, axes = plt.subplots(1, 2, figsize=(13, 0.5 * len(KEYS) + 2.4))
ax = axes[0]
facs = [
    ("ρ |log dužine|", "promjena dužine", PALETTE[0]),
    ("ρ kašnjenje", "kašnjenje", PALETTE[1]),
    ("R² formalni faktori", "R² (svi faktori)", PALETTE[2]),
]
y = np.arange(len(conf))
h = 0.26
for i, (c, lab, colr) in enumerate(facs):
    ax.barh(y + (i - 1) * h, conf[c], height=h - 0.03, color=colr, label=lab)
ax.axvline(0, color=INK2, lw=1)
ax.set_yticks(y, conf.index)
ax.invert_yaxis()
ax.grid(axis="y", visible=False)
ax.set_xlabel("Spearman ρ / R²")
ax.set_title("Koliko pad zavisi od formalnih osobina para", loc="left")
ax.legend(loc="lower right", fontsize=8)

ax = axes[1]
for i, (m, r) in enumerate(conf.iterrows()):
    ax.plot([r["pad isti jezik (%)"], r["pad promjena jezika (%)"]], [i, i], color="#cfcfcf", lw=4, zorder=1)
    ax.scatter(r["pad isti jezik (%)"], i, s=70, color=COL[r["key"]], edgecolor="white", zorder=3)
    ax.scatter(
        r["pad promjena jezika (%)"],
        i,
        s=70,
        facecolor="white",
        edgecolor=COL[r["key"]],
        linewidth=2,
        zorder=3,
    )
    ax.text(
        max(r["pad isti jezik (%)"], r["pad promjena jezika (%)"]) + 1.5,
        i,
        f"+{r['pad promjena jezika (%)'] - r['pad isti jezik (%)']:.1f} p.p.",
        va="center",
        fontsize=9,
        color=INK,
    )
ax.set_yticks(range(len(conf)), conf.index)
ax.invert_yaxis()
ax.grid(axis="y", visible=False)
ax.set_xlabel("kalibrisani pad (%)   ● isti jezik   ○ promjena jezika (EN ↔ BCMS)")
ax.set_title("Kazna za prevod", loc="left")
fig.tight_layout()
save(fig, "07_sta_modeli_mjere.png")


# 7. Konkretni primjeri
# * Visok gubitak: kaskade koje SVI modeli stavljaju među 20 % najgorih.
# * Nizak gubitak: kaskade koje SVI modeli stavljaju među 20 % najboljih.
# * Najveće neslaganje: kaskade sa najvećim rasponom percentilnog ranga između modela.
Lc = L[L["cross_lingual"] == 0].copy()
P = Lc[pct_cols]
Lc["min_pct"], Lc["max_pct"], Lc["mean_pct"] = P.min(axis=1), P.max(axis=1), P.mean(axis=1)
Lc["raspon"] = Lc["max_pct"] - Lc["min_pct"]
hi = Lc[Lc["min_pct"] >= 80].sort_values("mean_pct", ascending=False)
lo = Lc[Lc["max_pct"] <= 20].sort_values("mean_pct")
dis = Lc.sort_values("raspon", ascending=False)


def show(df, n, title):
    print(f"\n{title} (ukupno takvih: {len(df)})")
    for _, r in df.head(n).iterrows():
        o, l, po, pl = titles[r["cascade_id"]]
        ranks = " | ".join(f"{LBL[k]} {r[f'{k}_pct']:.0f}" for k in KEYS)
        print(
            f"  Kaskada #{int(r['cascade_id'])} ({po} → {pl}, korak P{int(r['step'])}) | percentili: {ranks}"
        )
        print(f"    [P1]   {o}")
        print(f"    [Last] {l}")


show(hi, 5, "A) SVI MODELI: VISOK GUBITAK")
show(lo, 3, "B) SVI MODELI: NIZAK GUBITAK")
show(dis, 5, "C) NAJVEĆE NESLAGANJE MODELA")

# 8. Sažetak za dokumentaciju i poster
best_pair, worst_pair = pairs[-1], pairs[0]
summary = {
    "modeli": {LBL[k]: meta[k]["hf"] for k in KEYS},
    "broj_parova": int(len(T)),
    "broj_kaskada": int(L["cascade_id"].nunique()),
    "pouzdanost": rel.round(4).reset_index().to_dict(orient="records"),
    "nivo": lvl.drop(columns="key").round(3).reset_index().to_dict(orient="records"),
    "tok": curves.round(3).to_dict(orient="records"),
    "spearman_prosjek": round(float(off.mean()), 3),
    "kendall_w_kaskade": round(float(Wk), 3),
    "kendall_w_kaskade_bez_bertica": None if Wk_no != Wk_no else round(float(Wk_no), 3),
    "kendall_w_portali": round(float(W_portal), 3),
    "slaganje_sa_konsenzusom": loo.round(3).to_dict(),
    "rang_portala": pr.reset_index().to_dict(orient="records"),
    "formalni_faktori": conf.drop(columns="key").round(3).reset_index().to_dict(orient="records"),
}
json.dump(
    summary,
    open(os.path.join(RESULTS_DIR, "poredjenje_modela_summary.json"), "w", encoding="utf-8"),
    ensure_ascii=False,
    indent=2,
    default=float,
)

print("KLJUČNI NALAZI")
print(f"• Modeli: {', '.join(LBL[k] for k in KEYS)} | {len(T)} parova, {L['cascade_id'].nunique()} kaskada")
print(
    f"• Najjasnije odvaja istu vijest od šuma: {rel['d′'].idxmax()} (d′ = {rel['d′'].max():.2f}); najslabije: {rel['d′'].idxmin()} (d′ = {rel['d′'].min():.2f})"
)
print(f"• Prosječni pad P1→P_last (isti jezik): {cons.min():.1f}–{cons.max():.1f} % među modelima")
mono = curves[(curves["uzorak"] == "uravnoteženo")]["monoton rast"]
print(f"• Gubitak raste kroz korake kod {int(mono.sum())}/{len(mono)} modela (uravnoteženi uzorak)")
print(f"• Slaganje oko kaskada: prosječni ρ = {off.mean():.2f}, Kendallov W = {Wk:.2f}")
print(
    f"• Najviše se slažu {LBL[best_pair[1]]} i {LBL[best_pair[2]]} (ρ = {best_pair[0]:.2f}), najmanje {LBL[worst_pair[1]]} i {LBL[worst_pair[2]]} (ρ = {worst_pair[0]:.2f})"
)
print(f"• Najmanje se slaže sa ostalima: {loo.idxmin()} (ρ sa konsenzusom = {loo.min():.2f})")
print(f"• Slaganje oko portala: Kendallov W = {W_portal:.2f}; slažu se oko: {', '.join(agree) or '-'}")
print(
    f"• Najveći uticaj formalnih faktora (R²): {conf['R² formalni faktori'].idxmax()} ({conf['R² formalni faktori'].max():.2f})"
)
print(
    f"• Najveća kazna za prevod: {conf['kazna za prevod (perc. poeni)'].idxmax()} (+{conf['kazna za prevod (perc. poeni)'].max():.1f} percentilnih poena)"
)
print(f"\nGrafici: {FIG_DIR}")

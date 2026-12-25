# news-mutation-tracker
<img width="3179" height="4494" alt="Poster" src="https://github.com/user-attachments/assets/b3cb6db2-27dc-4db7-8a0c-8caf9ea18ad3" />

# Graph-Based Modeling of News Propagation and Semantic Mutation Across Online Media

Koliko se informacija izgubi, izmijeni ili doda dok se ista vijest prenosi s portala na portal? Projekat prati vijesti kroz 9 bosanskohercegovačkih portala i mjeri promjenu sadržaja na tri načina:

1. sa **sedam embedding modela** (semantička sličnost članaka u lancu),
2. metrikom **KIR** (*Key Information Retention*), koja broji koja imena i brojevi iz prve vijesti preživljavaju do kasnijih,
3. **anketom s čitaocima**, kao ljudskom referencom.

---

## Glavni nalazi

| Nalaz | Opis |
|---|---|
| **≈ 40 %** | ključnih imena i brojeva nestane od prvog do posljednjeg portala (KIR gubitak 39.9 %, ponderisan bitnošću 29.1 %) |
| **21 % → 55 %** | gubitak raste s kašnjenjem: 21.2 % kad se vijest prenese za ≤ 30 min, 55.3 % nakon više od 24 h |
| **BGE-M3 i LaBSE** | najbolje prate gubitak činjenica (Spearman ρ s KIR-om 0.740 i 0.739); BERTić najslabije razdvaja iste od različitih vijesti (d′ 0.44 naspram 7.26 za BGE-M3) |
| **Paradoks konsenzusa** | BGE-M3 je najdalje od prosjeka ostalih modela (0.629), a najbliže KIR-u; slaganje s drugim modelima nije dokaz kvaliteta |
| **KIR ≈ ljudi** | za činjenice se KIR poklapa s čitaocima (76.5 % prema 79 %), ali ne vidi gubitak opisnih informacija |
| **Proširene vijesti** | embedding modeli kod njih javljaju veliki gubitak, iako čitaoci znaju gotovo sve (9 % ljudskog gubitka) |

---

## Podaci

| | |
|---|---|
| Prikupljeni članci | 369,993 |
| Portali | 9 (anonimizirani: Portal_A … Portal_I) |
| Kaskade (isti događaj na ≥ 5 portala) | 6,673 |
| Članci u kaskadama | 34,552 |
| Kaskade s pouzdanim redoslijedom | 3,049 |

**Kaskada** je jedan događaj objavljen na najmanje pet portala, poredan po vremenu objave: `P1 → P2 → … → P_last`.

Portal_I objavljuje bez tačnog vremena (uvijek `00:00:00`). Zato je redoslijed pouzdan samo u kaskadama gdje članak Portal_I ne dijeli datum ni s jednim drugim člankom.

> **Sirovi podaci i tekstovi članaka nisu u repozitoriju** (autorska prava portala i anonimizacija). `.gitignore` isključuje `data/`, `*.jsonl` i `*.npy`. U repozitoriju su kod i agregirani rezultati.

---

## Metodologija

### 1. Čišćenje i kaskade

| Korak | Skripta | Šta radi |
|---|---|---|
| Čišćenje | `src/preprocessing/clean_data.py` | spaja 9 portala, čisti HTML, snima `data/cleaned_news.jsonl` |
| Faza 1: kandidati | `src/preprocessing/build_cascades.py` | MiniLM-L12 embeddinzi, sličnost ≥ 0.78, prozor 72 h, ≥ 5 portala |
| Faza 2: čišćenje | `src/preprocessing/clean_cascades.py` | e5-large medoid ≥ 0.85, podrška ≥ 0.83, leksička provjera, prozor 48 h |

### 2. Sedam embedding modela

| # | Model | Uloga |
|---|---|---|
| 1 | BERTić | negativna kontrola (nije treniran za sličnost rečenica) |
| 2 | LaBSE | višejezični rečenični model |
| 3 | DistilUSE | višejezični Universal Sentence Encoder |
| 4 | MPNet | paraphrase-multilingual-mpnet |
| 5 | BGE-M3 | višejezični retrieval model |
| 6 | Qwen3-Embedding-0.6B | najnoviji LLM-bazirani embedding |
| 7 | E5 | multilingual-e5 |

Za svaki par uzastopnih članaka u kaskadi računa se kosinusna sličnost `s`, a zatim **kalibrisani pad**:

```
pad = (1 − s) / (1 − b)
```

gdje je `b` prosječna sličnost nepovezanih vijesti za isti model. Tako se modeli s različitim "podrazumijevanim" nivoom sličnosti mogu porediti.

### 3. KIR: Key Information Retention

Embedding daje samo jedan broj, ali ne kaže **šta** je nestalo. KIR to mjeri direktno i ne koristi ni embeddinge ni jezičke modele, pa služi kao nezavisno mjerilo.

1. **Jedinice informacija**: imena osoba, institucija i mjesta (NER `classla/bcms-bertic-ner`, uz regex kao rezervu) i brojevi s pojmom ("11 osoba", datumi).
2. **Spajanje** varijanti istog imena (rapidfuzz ≥ 0.80 ili kraće ime sadržano u dužem) i izbacivanje opštih jedinica (prisutne u > 10 % članaka).
3. **Bitnost** jedinice = udio portala u kaskadi koji je navode.
4. **15 osobina** za svaki par (jedinica, članak): tačno i fuzzy podudaranje, zajednički korijen, brojevi i njihova razlika, sličnost konteksta (TF-IDF char n-grami 3–5), tip jedinice…
5. **Klasifikator** (RandomForest) odlučuje: *prisutno*, *izostavljeno* ili *izmijenjeno*.

Iz statusa se računaju KIR, gubitak = 1 − KIR, ponderisani KIR, iskrivljavanje, dodate informacije i pokrivenost ključnih jedinica.

**Primjer:** prva vijest navodi Tuzlu, 11 poginulih, 38 povrijeđenih i ministra. Ako drugi portal pominje samo Tuzlu i 11 poginulih, KIR = 50 %.

**Ručne oznake:** tim je ručno označio 475 parova (Cohenova κ = 0.923, slaganje 95.8 %), od čega je 456 upotrebljivo za treniranje.

| Pristup | macro-F1 | Tačnost |
|---|---|---|
| RandomForest | 0.699 | 0.770 |
| Logistička regresija | 0.563 | — |
| Pravila (baseline) | 0.465 | — |

Validacija je GroupKFold po kaskadama, tako da ista kaskada nikad nije i u treningu i u testu. Najvažnije osobine su sličnost konteksta (0.254), fuzzy podudaranje (0.135) i razlika brojeva (0.134).

### 4. Anketa s čitaocima

Za tri kaskade napravljene su dvije verzije kviza: jedna grupa (11 ispitanika) čitala je raniju, a druga (11 ispitanika) kasniju verziju vijesti, uz 13 pitanja. Ljudski gubitak je udio informacija koje čitaoci kasnije verzije više ne znaju.

| Vijest | Ljudi | KIR | BGE-M3 | LaBSE |
|---|---|---|---|---|
| #4986 | 79 % | 76.5 % | 21.3 % | 33.1 % |
| #682 | 9 % | 20.0 % | 27.2 % | 48.2 % |
| #3448 | 97 % | 0.0 % | 24.8 % | 20.5 % |

---

## Rezultati

### Koji model najbolje prati gubitak činjenica?

Spearman ρ između kalibrisanog pada modela i KIR gubitka, na 795 parova P1 → P_last s pouzdanim redoslijedom:

| Model | ρ |
|---|---|
| BGE-M3 | 0.740 |
| LaBSE | 0.739 |
| DistilUSE | 0.678 |
| E5 | 0.618 |
| Qwen3-Embedding | 0.599 |
| MPNet | 0.489 |
| BERTić | 0.481 |
| *samo razlika dužine* | *0.409* |

### Slaganje modela

- Prosječni Spearman između modela je 0.62, a Kendallov W na kaskadama 0.67.
- O poretku portala modeli se slažu bolje (W = 0.81).
- Formalni faktori (dužina, portal) objašnjavaju samo 15–18 % varijanse kod BGE-M3 i Qwen3, a 39–50 % kod ostalih modela.

### Grafikoni

| | |
|---|---|
| ![Pad po koracima](src/results/figures_poredjenje/03_tok_po_koracima.png) | ![Portali](src/results/figures_poredjenje/06_portali.png) |
| Kalibrisani pad sličnosti po koracima kaskade | Rang portala po gubitku sadržaja |
| ![Razdvajanje od šuma](src/results/figures_poredjenje/01_razdvajanje_od_suma.png) | ![Šta modeli mjere](src/results/figures_poredjenje/07_sta_modeli_mjere.png) |
| Razdvajanje istih od različitih vijesti (d′) | Koliko pad zavisi od formalnih faktora |

![Rezultati KIR-a](src/results/kir/fig_kir_bertic_tfidf_klasifikator.png)

*Rezultati KIR-a s klasifikatorom: gubitak po kašnjenju, po portalima i poređenje s modelima.*

---

## Struktura repozitorija

```
news-mutation-tracker/
├── src/
│   ├── preprocessing/
│   │   ├── clean_data.py          # čišćenje i spajanje 9 portala
│   │   ├── build_cascades.py      # faza 1: kandidatske kaskade (MiniLM-L12)
│   │   └── clean_cascades.py      # faza 2: verifikacija kaskada (e5-large)
│   ├── models/
│   │   ├── eval_model_1_bertic.py
│   │   ├── eval_model_2_labse.py
│   │   ├── eval_model_3_distiluse.py
│   │   ├── eval_model_4_mpnet.py
│   │   ├── eval_model_5_bge_m3.py
│   │   ├── eval_model_6_qwen3.py
│   │   └── eval_model_7_e5.py
│   ├── evaluation/
│   │   ├── KIR.py                  # Key Information Retention
│   │   └── poredjenje_modela.py    # poređenje svih modela
│   └── results/
│       ├── eval_model_*.csv        # rezultati po paru članaka
│       ├── summary_model_*.json    # sažeci po modelu
│       ├── poredjenje_modela_summary.json
│       ├── figures_poredjenje/     # grafikoni poređenja (01–07)
|       ├── Anketa_poredjenje.ipynb # notebook za poređenje KIR-a i modela na vijestima iz ankete
│       └── kir/                    # KIR: rezultati, evaluacija klasifikatora, grafikoni
├── Poster.pdf
└── README.md
```

---

## Pokretanje

### Instalacija

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch sentence-transformers transformers pandas numpy scipy scikit-learn \
            matplotlib tqdm beautifulsoup4 rapidfuzz joblib
```

Za embedding modele i NER preporučuje se GPU (npr. Google Colab T4).

### Redoslijed

```bash
# 1) čišćenje -> data/cleaned_news.jsonl
python src/preprocessing/clean_data.py

# 2) kaskade
python src/preprocessing/build_cascades.py --input data/cleaned_news.jsonl --output cascades_5plus.jsonl
python src/preprocessing/clean_cascades.py --input cascades_5plus.jsonl --output cascades_5plus_clean.jsonl

# 3) embedding modeli (svaki snima eval_model_*.csv i summary_model_*.json u results/)
python src/models/eval_model_1_bertic.py --input cascades_5plus_clean.jsonl --results-dir results
# ... isto za modele 2–7

# 4) poređenje modela
python src/evaluation/poredjenje_modela.py --input cascades_5plus_clean.jsonl --results-dir results

# 5) KIR
python src/evaluation/KIR.py pravila      --input cascades_5plus_clean.jsonl --results-dir results
#    -> ručno popuniti results/kir/gold_oznake.csv
python src/evaluation/KIR.py klasifikator --input cascades_5plus_clean.jsonl --results-dir results
```

Korisni parametri za `KIR.py`:

| Parametar | Podrazumijevano | Opis |
|---|---|---|
| `--num-cascades` | 400 | veličina uzorka kaskada |
| `--seed` | 42 | seed za izbor uzorka |
| `--limit` | — | probno pokretanje na N kaskada |
| `--ner` | `bertic` | `bertic` ili `regex` |
| `--sim-backend` | `tfidf` | sličnost konteksta: `tfidf` ili `bge_m3` |
| `--recompute` | — | ignoriši keš i ponovo izdvoji jedinice |

Sve skripte imaju `--help`.

---

## Ograničenja

- KIR prati samo imena i brojeve, a ne opisne informacije (vijest #3448 u anketi).
- Klasifikator je treniran na 456 ručnih oznaka; klasa *izmijenjeno* ima samo 20 primjera.
- KIR je računat na uzorku od 400 kaskada (2,228 članaka, 21,264 jedinice).
- Anketa obuhvata tri vijesti i 22 ispitanika.
- Portal_I nema vrijeme objave, pa je redoslijed pouzdan samo u dijelu kaskada.
- Pri čitanju brojeva iz teksta riječ "sto" se tumači kao 100, pa se i oblik "što" bez dijakritike može pogrešno pročitati kao broj.

---

## Tim A4

- Ajša Gičević
- Amina Rokša
- Azra Smajović
- Ajla Zukić

Elektrotehnički fakultet Sarajevo · Metode i primjena vještačke inteligencije · 2026.


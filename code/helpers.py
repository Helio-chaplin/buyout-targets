"""
helpers.py - functions shared by the notebooks of the buyout-target project.

The course asks that code used in more than one place lives in a module and is
imported, not copied. This is that module. What is in it:

  paths and seed            ROOT, DATA, RAW, FIG, TAB, SEED
  talking to the SEC        sec_get, fts_search, filing_url, html_to_text
  reading merger filings    extract_filing, get_filing_text, load_extracts, classify_pairs
  point-in-time statements  firm_years_at, load_ff12
  models and measures       naive_screen, walk_forward, hits_at_k, chance_distribution,
                            evaluate, top_k, KerasMLP
  CUSIP numbers             cusip_check_digit, find_cusips
  figures and tables        set_style, save_fig, save_table, save_numbers

Origin of this code: written with Claude (Anthropic's AI assistant) at the request
of Helio Chaplin, who directed the work and is answerable for it. Claude was
asked to write the SEC download helpers, the text rule that classifies merger
filings, the point-in-time feature construction, the walk-forward evaluation, the
neural network wrapper and the plotting helpers. No code was copied from other
repositories. See Appendix A of the paper.
"""

import os
import re
import time
import json
import html
from pathlib import Path

import numpy as np
import pandas as pd
import requests

# --------------------------------------------------------------------------
# Paths (always relative to the repository, never absolute)
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
FIG = ROOT / "figures"
TAB = ROOT / "tables"
for _p in (DATA, RAW, FIG, TAB):
    _p.mkdir(parents=True, exist_ok=True)

SEED = 42

# --------------------------------------------------------------------------
# Talking to the SEC
# --------------------------------------------------------------------------
# The SEC asks every automated client to identify itself with a contact
# address and to stay under 10 requests per second.
# https://www.sec.gov/os/accessing-edgar-data
SEC_CONTACT = os.environ.get("SEC_CONTACT", "")


def sec_headers():
    """Request headers for sec.gov. The contact address comes from the environment."""
    if not SEC_CONTACT:
        raise RuntimeError(
            "Before downloading from the SEC, put your e-mail address in the environment "
            "variable SEC_CONTACT (for example: export SEC_CONTACT=first.last@unil.ch) and "
            "restart the notebook. The SEC asks automated clients to identify themselves.")
    return {"User-Agent": f"HEC Lausanne ADA 2026 student project ({SEC_CONTACT})",
            "Accept-Encoding": "gzip, deflate"}


_MIN_INTERVAL = 0.13          # seconds between two requests (about 7.5 per second)
_last_call = [0.0]
_session = requests.Session()


def sec_get(url, params=None, max_tries=6, timeout=60):
    """GET a URL on sec.gov politely: fixed pause between calls, retry on errors."""
    headers = sec_headers()
    for attempt in range(max_tries):
        wait = _MIN_INTERVAL - (time.time() - _last_call[0])
        if wait > 0:
            time.sleep(wait)
        _last_call[0] = time.time()
        try:
            r = _session.get(url, params=params, headers=headers, timeout=timeout)
            if r.status_code == 200:
                return r
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(2.0 * (attempt + 1))        # back off, then try again
    raise RuntimeError(f"SEC request failed after {max_tries} tries: {url}")


# --------------------------------------------------------------------------
# EDGAR full-text search
# --------------------------------------------------------------------------
FTS_URL = "https://efts.sec.gov/LATEST/search-index"


def fts_search(phrase, forms, start, end, max_hits=10000):
    """
    All EDGAR full-text-search hits for an exact phrase, as a list of dicts.
    One hit is one document (a filing can contain several documents).
    The search returns 100 hits per page and at most 10,000 per query.
    """
    rows, start_at = [], 0
    while start_at < max_hits:
        r = sec_get(FTS_URL, params={
            "q": f'"{phrase}"', "forms": ",".join(forms), "dateRange": "custom",
            "startdt": start, "enddt": end, "from": start_at})
        d = r.json()
        hits = d["hits"]["hits"]
        total = d["hits"]["total"]["value"]
        for h in hits:
            s = h["_source"]
            adsh, _, fname = h["_id"].partition(":")
            rows.append({
                "phrase": phrase, "adsh": adsh, "file_name": fname,
                "form": s.get("form"), "root_form": (s.get("root_forms") or [None])[0],
                "file_type": s.get("file_type"), "sequence": s.get("sequence"),
                "file_date": s.get("file_date"),
                "ciks": "|".join(s.get("ciks") or []),
                "names": "|".join(s.get("display_names") or []),
                "sics": "|".join(s.get("sics") or []),
                "total_for_query": total,
            })
        start_at += 100
        if start_at >= total or not hits:
            break
    return rows


def filing_url(cik, adsh, file_name):
    """Address of one document inside an EDGAR filing."""
    return (f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/"
            f"{adsh.replace('-', '')}/{file_name}")


# --------------------------------------------------------------------------
# Turning a filing (HTML) into plain text
# --------------------------------------------------------------------------
_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")


def html_to_text(raw):
    """Strip tags and collapse white space. Good enough for keyword rules."""
    raw = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", raw)
    raw = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</tr>|</td>|</li>|</h\d>", " ", raw)
    txt = html.unescape(_TAG.sub(" ", raw))
    txt = txt.replace("\xa0", " ").replace("“", '"').replace("”", '"')
    txt = txt.replace("’", "'").replace("‘", "'")
    return _WS.sub(" ", txt).strip()


def save_csv(df, path, **kw):
    """Write a DataFrame as CSV (gzip if the name ends in .gz), no index."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, **kw)
    return path


# --------------------------------------------------------------------------
# Reading a merger filing: who is the buyer?
# --------------------------------------------------------------------------
# A merger proxy is 300 to 800 pages of text. We do not keep it. For every
# sponsor named in it we keep how often the name appears and, sentence by
# sentence, in what role: next to words that describe a buyer ("Parent is an
# affiliate of ..."), defined as "the Sponsor", next to an equity commitment,
# or as an existing shareholder, a lender or an adviser.
MONTH = (r"(?:January|February|March|April|May|June|July|August|September|"
         r"October|November|December)")
RX_AGREEMENT_DATE = re.compile(
    r"(?:Agreement\s+and\s+Plan\s+of\s+Merger|[Mm]erger\s+[Aa]greement|"
    r"Transaction\s+Agreement|Acquisition\s+Agreement)[^.;]{0,400}?dated\s+"
    r"(?:as\s+of\s+)?(" + MONTH + r"\s+\d{1,2},\s+\d{4})")
RX_CASH_PRICE = re.compile(
    r"\$\s?(\d{1,4}(?:,\d{3})*(?:\.\d{1,4})?)\s+(?:per\s+[Ss]hare\s*,?\s+)?"
    r"(?:in\s+cash|net\s+to\s+the\s+(?:seller|holder)|per\s+share\s+in\s+cash)")
RX_PREMIUM = re.compile(r"premium\s+of\s+(?:approximately\s+|about\s+)?(\d{1,3}(?:\.\d+)?)\s?%")

RX_SENT_END = re.compile(r"\.\s+(?=[A-Z])")          # a full stop followed by a capital letter
RX_VEHICLE = re.compile(r"\b(?:Parent|Merger\s+Subs?|Purchaser|Newco|Offeror|Buyer|Acquiror|"
                        r"Holdco|Bidco|Topco|Acquisition\s+Sub)\b")
RX_LINK = re.compile(r"affiliat\w+\s+(?:of|with)|owned\s+by|formed\s+by|controlled\s+by|"
                     r"managed\s+by|advised\s+by|sponsored\s+by|organized\s+by|"
                     r"subsidiar\w+\s+of|portfolio\s+compan\w+\s+of|led\s+by|"
                     r"funds?\s+(?:managed|advised|affiliated|sponsored)\s+(?:by|with)", re.I)
RX_DEF_SPONSOR = re.compile(r'^[^"]{0,160}\(\s*[^")]{0,90}"\s?(?:Sponsors?|Equity\s+Investors?|Investors?|'
                            r'Guarantors?|Equity\s+Financing\s+Sources?|Investor\s+Group|Consortium)\s?"')
RX_DEF_HOLDER = re.compile(r'^[^"]{0,120}\(\s*[^")]{0,90}"[^"]{0,40}(?:Stockholders?|Shareholders?|'
                           r'Holders?|Unitholders?)\s?"')
RX_HOLDER_ADJ = re.compile(r"(?:significant|principal|majority|controlling|largest)\s+"
                           r"(?:stock|share|unit)holder|beneficial(?:ly)?\s+own|selling\s+stockholder", re.I)
RX_EQUITY = re.compile(r"equity\s+commitment|equity\s+financing|limited\s+guarant", re.I)
RX_ACQ_BY = re.compile(r"(?:acquired\s+by|acquisition\s+by|acquisition\s+of\s+[^.;]{0,60}\s+by|"
                       r"taken\s+private\s+by)[^.;]{0,150}$", re.I)
RX_LENDER = re.compile(r"debt\s+commitment|debt\s+financing|lenders?\b|credit\s+agreement|"
                       r"credit\s+facilit|term\s+loan|senior\s+notes", re.I)
RX_ADVISER = re.compile(r"financial\s+advis|fairness\s+opinion|Advisory\s+Partners", re.I)

_COUNT_WORDS = {"equity commitment": "n_equity_commit", "limited guarant": "n_limited_guar",
                "debt commitment": "n_debt_commit", "going private": "n_going_private",
                "rollover": "n_rollover", "in cash": "n_in_cash", "exchange ratio": "n_exch_ratio",
                "business combination": "n_buscomb", "trust account": "n_trust"}
ROLE_KEYS = ["n", "k_buyer", "k_sponsor_def", "k_equity", "k_acq_by", "k_holder_def",
             "k_holder_adj", "k_lender", "k_adviser"]


def read_sponsors():
    """The sponsor list with one compiled regular expression per sponsor."""
    sp = pd.read_csv(DATA / "sponsors.csv")
    return sp, {r.sponsor: re.compile(r.text_regex) for r in sp.itertuples()}


def sponsor_anchors(sp):
    """
    A cheap first test before running a regular expression over a long text:
    the first word of each search phrase must be present (plain substring).
    """
    out = {}
    for r in sp.itertuples():
        words = [ph.split()[0].strip(",") for ph in r.search_phrases.split("|")]
        out[r.sponsor] = sorted(set(words))
    return out


def _sentence_around(text, a, b, reach=320):
    """The sentence that contains text[a:b], split into the part before and the part after."""
    left = text[max(0, a - reach): a]
    ends = [m.end() for m in RX_SENT_END.finditer(left)]
    if ends:
        left = left[ends[-1]:]
    right = text[b: b + reach]
    m = RX_SENT_END.search(right)
    if m:
        right = right[: m.start() + 1]
    return left, right


def extract_filing(text, sponsor_rx, anchors=None, keep=5):
    """
    Reduce one filing (plain text) to the few facts the label rules need.
    Returns a dict that can be written as one line of JSON.
    """
    rec = {"n_chars": len(text)}
    m = RX_AGREEMENT_DATE.search(text)
    rec["agreement_date"] = m.group(1) if m else None
    prices = [p.replace(",", "") for p in RX_CASH_PRICE.findall(text[:400000])]
    rec["cash_prices"] = "|".join(list(dict.fromkeys(prices))[:10])
    rec["premiums"] = "|".join(RX_PREMIUM.findall(text)[:6])
    low = text.lower()
    for word, key in _COUNT_WORDS.items():
        rec[key] = low.count(word)
    i = text.find("Agreement and Plan of Merger")
    rec["summary"] = text[max(0, i - 300): i + 1500] if i >= 0 else text[:1800]
    j = low.find("equity commitment")
    rec["equity_context"] = text[max(0, j - 500): j + 700] if j >= 0 else ""
    # sentences that say who stands behind the buyer, whoever it is
    buyer_sentences = []
    for m in RX_LINK.finditer(text):
        left, right = _sentence_around(text, m.start(), m.end(), reach=260)
        if RX_VEHICLE.search(left[-200:]) and len(left) + len(right) > 60:
            sent = (left + m.group(0) + right).strip()
            if all(sent[:80] != b[:80] for b in buyer_sentences):
                buyer_sentences.append(sent[:420])
            if len(buyer_sentences) == 3:
                break
    rec["buyer_sentences"] = buyer_sentences

    found = {}
    for name, rx in sponsor_rx.items():
        if anchors is not None and not any(a in text for a in anchors[name]):
            continue
        c = dict.fromkeys(ROLE_KEYS, 0)
        strong, other, last_end = [], [], -1
        for m in rx.finditer(text):
            a, b = m.span()
            c["n"] += 1
            left, right = _sentence_around(text, a, b)
            sent = left + m.group(0) + right
            buyer = bool(RX_LINK.search(left[-140:]) and RX_VEHICLE.search(sent))
            sdef = bool(RX_DEF_SPONSOR.match(right))
            c["k_buyer"] += buyer
            c["k_sponsor_def"] += sdef
            c["k_equity"] += bool(RX_EQUITY.search(sent))
            c["k_acq_by"] += bool(RX_ACQ_BY.search(left))
            c["k_holder_def"] += bool(RX_DEF_HOLDER.match(right))
            c["k_holder_adj"] += bool(RX_HOLDER_ADJ.search(sent))
            c["k_lender"] += bool(RX_LENDER.search(sent))
            c["k_adviser"] += bool(RX_ADVISER.search(sent))
            if a > last_end:                      # keep a few non-overlapping example sentences
                if (buyer or sdef) and len(strong) < keep:
                    strong.append(sent); last_end = b + len(right)
                elif len(other) < 3:
                    other.append(sent); last_end = b + len(right)
        if c["n"]:
            c["ctx"] = (strong + other)[:keep]
            c["n_strong_ctx"] = len(strong)
            found[name] = c
    rec["sponsors"] = found
    return rec


# --------------------------------------------------------------------------
# A local cache of filing texts (not committed: about 0.5 GB)
# --------------------------------------------------------------------------
TEXT_CACHE = RAW / "_filing_text"


def get_filing_text(cik, adsh, file_name, use_cache=True):
    """Plain text of one EDGAR document; kept on disk so rules can be re-run offline."""
    import gzip
    TEXT_CACHE.mkdir(parents=True, exist_ok=True)
    path = TEXT_CACHE / f"{adsh}__{re.sub(r'[^A-Za-z0-9_.-]', '_', file_name)}.txt.gz"
    if use_cache and path.exists():
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return f.read()
    resp = sec_get(filing_url(cik, adsh, file_name))
    if resp is None:
        return None
    text = html_to_text(resp.text)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write(text)
    return text


# --------------------------------------------------------------------------
# From filing extracts to a first guess: is this sponsor the buyer?
# --------------------------------------------------------------------------
def load_extracts(path=None):
    """
    Read the filing extracts (one JSON line per filing, written by notebook 01).
    Returns two tables: `docs` has one row per filing, `pairs` has one row per
    filing and sponsor named in it, with the role counts of extract_filing().
    """
    import gzip
    path = Path(path or RAW / "filing_extracts.jsonl.gz")
    opener = gzip.open if path.suffix == ".gz" else open
    docs, pairs = [], []
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if "error" in d:
                continue
            docs.append({k: v for k, v in d.items() if k != "sponsors"})
            for s, v in d["sponsors"].items():
                pairs.append({"deal_id": d["deal_id"], "sponsor": s,
                              **{k: v[k] for k in ROLE_KEYS}})
    return pd.DataFrame(docs), pd.DataFrame(pairs)


def classify_pairs(pairs, docs):
    """
    The text rule. For every (filing, sponsor) pair it answers one of
      buyer   the wording says the sponsor's funds stand behind the buyer
      unsure  some sign of it, a person has to read the filing
      spac    the filing is a blank-cheque merger, never a buyout
      no      the sponsor is only mentioned (holder, lender, adviser, comparison table)
    Pairs marked buyer or unsure were all read afterwards (decisions in data/review/).
    """
    m = pairs.merge(docs[["deal_id", "n_trust", "n_equity_commit", "n_limited_guar", "cash_prices"]],
                    on="deal_id")
    spac = m.n_trust >= 10
    evidence = ((m.k_buyer >= 2) | (m.k_sponsor_def >= 1)
                | ((m.k_buyer >= 1) & (m.k_equity >= 1)) | (m.k_acq_by >= 2))
    holder = (m.k_holder_def >= 1) & (m.k_buyer <= m.k_holder_def + m.k_holder_adj)
    some = (m.n >= 4) & ((m.k_buyer >= 1) | (m.k_equity >= 1) | (m.k_acq_by >= 1)
                         | (m.k_sponsor_def >= 1))
    auto = np.select([spac, evidence & ~holder & (m.n >= 4), some | (evidence & holder)],
                     ["spac", "buyer", "unsure"], "no")
    m["auto"] = auto
    # two refinements found while reading filings
    no_cash = m.cash_prices.fillna("").str.len() == 0
    weak = (m.auto == "buyer") & (no_cash | (m.k_holder_adj + m.k_holder_def >= m.k_buyer))
    m.loc[weak, "auto"] = "unsure"
    big = (m.auto == "no") & (m.n >= 15) & (m.n_equity_commit >= 5) & (m.n_trust < 10)
    m.loc[big, "auto"] = "unsure"
    return m


# --------------------------------------------------------------------------
# Figures and tables for the paper (all of them are written by code)
# --------------------------------------------------------------------------
# Colours: a fixed order of eight hues that stay distinguishable for
# colour-blind readers when neighbours in this order sit next to each other.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK_SOFT, GRID_GREY = "#0b0b0b", "#52514e", "#e3e2de"


def set_style():
    """One look for every figure: thin marks, light grid, no box around the plot."""
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.figsize": (6.0, 3.4), "figure.dpi": 110, "savefig.dpi": 300,
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
        "text.color": INK, "axes.labelcolor": INK_SOFT, "axes.titlecolor": INK,
        "xtick.color": INK_SOFT, "ytick.color": INK_SOFT,
        "axes.edgecolor": GRID_GREY, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID_GREY,
        "grid.linewidth": 0.6, "grid.linestyle": "-", "axes.axisbelow": True,
        "lines.linewidth": 1.8, "lines.markersize": 5, "lines.solid_capstyle": "round",
        "legend.frameon": False, "axes.titlelocation": "left",
        "axes.prop_cycle": mpl.cycler(color=PALETTE),
        "pdf.fonttype": 42, "figure.autolayout": False,
    })


def save_fig(fig, name):
    """Save a figure as PDF (for the paper) and PNG (for the README)."""
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", dpi=200)
    return FIG / f"{name}.pdf"


def _latex_minus(text):
    """A hyphen in front of a number becomes a real minus sign (dates like 2016-09 are left alone)."""
    return re.sub(r"(?<![\w.,$}-])-(?=\d)", lambda m: r"\ensuremath{-}", text)


def save_table(df, name, index=False, float_format="%.2f", column_format=None):
    """Write a small table as LaTeX (booktabs) so the paper can \\input it."""
    tex = df.to_latex(index=index, float_format=float_format, escape=True,
                      column_format=column_format, na_rep="")
    # "<" and ">" do not print as themselves in LaTeX's default text font
    tex = tex.replace("<", r"\textless{}").replace(">", r"\textgreater{}")
    tex = _latex_minus(tex)
    (TAB / f"{name}.tex").write_text(tex)
    return df


# --------------------------------------------------------------------------
# Point-in-time financial statements
# --------------------------------------------------------------------------
REVENUE_TAGS = ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet",
                "SalesRevenueGoodsNet", "SalesRevenueServicesNet"]


def _first_available(df, cols):
    """The first column of `cols` that has a value, row by row."""
    out = pd.Series(np.nan, index=df.index)
    for c in cols:
        if c in df:
            out = out.fillna(df[c])
    return out


def firm_years_at(facts, formation, max_age_days=550):
    """
    What an investor could read in annual reports on the day `formation`.

    `facts` is the table written by notebook 01: one line per company, XBRL tag,
    period end, value, filing date and filing number, as first reported.
    For every company we take the latest fiscal year whose annual report was
    filed on or before `formation` (and not more than `max_age_days` old) and
    use only numbers filed on or before that day.
    Returns one row per company.
    """
    formation = pd.Timestamp(formation)
    # filed by the formation date; a period that ends after its own filing date is a typing error
    a = facts[(facts.filed <= formation) & (facts.end <= facts.filed)]
    # 1. the latest balance sheet date per company
    assets = a[a.tag == "Assets"]
    fye = assets.groupby("cik").end.max().rename("fye")
    fye = fye[fye > formation - pd.Timedelta(days=max_age_days)]
    a = a.merge(fye, on="cik")
    # 2. all numbers for that fiscal year, each from the first report that showed it
    cur = (a[a.end == a.fye].sort_values("filed")
           .drop_duplicates(["cik", "tag"], keep="first"))
    w = cur.pivot(index="cik", columns="tag", values="val")
    filed = cur[cur.tag == "Assets"].set_index("cik").filed.rename("filed")
    out = pd.DataFrame(index=w.index)
    out["fye"] = fye.reindex(w.index)
    out["filed"] = filed.reindex(w.index)
    out["revenue"] = w.reindex(columns=REVENUE_TAGS).max(axis=1)
    g = lambda c: w[c] if c in w else pd.Series(np.nan, index=w.index)   # a tag, or all-missing
    z = lambda c: g(c).fillna(0)

    def biggest(*series):
        """Row-wise maximum, missing only if every input is missing."""
        return pd.concat(series, axis=1).max(axis=1)

    out["net_income"] = _first_available(w, ["NetIncomeLoss", "ProfitLoss"])
    out["interest"] = _first_available(w, ["InterestExpense", "InterestExpenseNonoperating",
                                           "InterestAndDebtExpense", "InterestExpenseDebt"])
    # operating profit (EBIT): the tagged figure, else profit before tax plus interest,
    # else net income plus tax plus interest
    pretax = _first_available(w, [
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments"])
    pretax = pretax.fillna(out["net_income"] + g("IncomeTaxExpenseBenefit"))
    out["op_income"] = g("OperatingIncomeLoss").fillna(pretax + out["interest"].fillna(0))
    out["op_income_tagged"] = g("OperatingIncomeLoss").notna()
    # depreciation and amortisation: one total if the company gives it, else the two parts
    out["da"] = _first_available(w, ["DepreciationDepletionAndAmortization", "DepreciationAndAmortization",
                                     "DepreciationAmortizationAndAccretionNet", "DepreciationAmortizationAndOther",
                                     "DepreciationAndAmortizationExcludingNuclearFuel"])
    parts = g("Depreciation").fillna(g("DepreciationNonproduction")) + z("AmortizationOfIntangibleAssets")
    out["da"] = out["da"].fillna(parts)
    out["cfo"] = _first_available(w, ["NetCashProvidedByUsedInOperatingActivities",
                                      "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"])
    out["capex"] = _first_available(w, ["PaymentsToAcquirePropertyPlantAndEquipment",
                                        "PaymentsToAcquireProductiveAssets"])
    out["rd"] = g("ResearchAndDevelopmentExpense")
    out["assets"] = g("Assets")
    out["equity"] = _first_available(w, ["StockholdersEquity",
                                         "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"])
    out["cash"] = _first_available(w, ["CashAndCashEquivalentsAtCarryingValue",
                                       "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"])
    out["ppe"] = g("PropertyPlantAndEquipmentNet")
    # debt: companies tag it in many ways. Build the total in every way that does not
    # double count and keep the largest (each way is a lower bound of the true total).
    short = biggest(g("ShortTermBorrowings"), g("CommercialPaper"), g("NotesPayableCurrent")).fillna(0)
    combos = pd.concat([
        g("LongTermDebt") + short,
        g("LongTermDebtNoncurrent") + biggest(g("DebtCurrent"), z("LongTermDebtCurrent") + short),
        g("LongTermDebtAndCapitalLeaseObligations")
        + biggest(g("DebtCurrent"), z("LongTermDebtAndCapitalLeaseObligationsCurrent") + short),
        g("LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities") + short,
        g("DebtLongtermAndShorttermCombinedAmount"), g("DebtAndCapitalLeaseObligations"),
        g("DebtCurrent"), g("ShortTermBorrowings"), g("CommercialPaper"), g("NotesPayable"),
        z("LineOfCredit") + g("LongTermLineOfCredit"), g("LineOfCredit"),
        g("ConvertibleNotesPayable"), g("ConvertibleNotesPayableNoncurrent"),
        g("SeniorNotes"), g("LongTermNotesPayable")], axis=1)
    out["debt_reported"] = combos.notna().any(axis=1)
    out["debt"] = combos.max(axis=1).fillna(0)          # no debt tag at all: treated as no debt
    # 3. last year's revenue, as shown in the newest report (the comparative column)
    prev = a[a.tag.isin(REVENUE_TAGS) & (a.end >= a.fye - pd.Timedelta(days=380))
             & (a.end <= a.fye - pd.Timedelta(days=350))]
    prev = prev.sort_values("filed").drop_duplicates(["cik", "tag"], keep="last")
    out["revenue_prev"] = prev.groupby("cik").val.max().reindex(w.index)
    # 4. public float and share count from the cover page of the same annual report
    for tag, col in [("EntityPublicFloat", "public_float"), ("EntityCommonStockSharesOutstanding", "shares")]:
        d = a[(a.tag == tag) & (a.val > 0) & (a.end >= a.fye - pd.Timedelta(days=400))]
        d = d.sort_values(["filed", "end"]).drop_duplicates("cik", keep="last")
        out[col] = d.set_index("cik").val.reindex(w.index)
        if col == "public_float":
            out["float_date"] = d.set_index("cik").end.reindex(w.index)
    out["formation"] = formation
    return out.reset_index()


def load_ff12():
    """Fama-French 12 industries: a function from SIC code to industry name."""
    ff = pd.read_csv(RAW / "ff12_sic_ranges.csv")

    def ff12(sic):
        if pd.isna(sic):
            return None
        hit = ff[(ff.lo <= sic) & (sic <= ff.hi)]
        return hit.industry.iloc[0] if len(hit) else "Other"
    return ff12


# --------------------------------------------------------------------------
# Models: walk-forward testing and the measures we report
# --------------------------------------------------------------------------
def naive_screen(df):
    """
    The benchmark any analyst could build in a spreadsheet: "cheap and cash-rich".
    Score = average of two within-year ranks, EBITDA / EV and cash / assets.
    """
    r1 = df.groupby("cohort").ebitda_yield.rank(pct=True)
    r2 = df.groupby("cohort").cash_assets.rank(pct=True)
    return ((r1.fillna(0.5) + r2.fillna(0.5)) / 2).values


def walk_forward(panel, feats, label, makers, first_test, last_test, keep_models=False, verbose=True):
    """
    Walk-forward test. For each test year Y: fit every model on all cohorts before Y,
    then score the companies of cohort Y. Cohort Y-1 is labelled with deals announced
    up to 30 June of year Y, so nothing from the future is used.

    `makers` maps a model name to a function that returns a fresh, unfitted model.
    Returns the test predictions (and the fitted models if keep_models is True).
    """
    out, fitted = [], {}
    for y in range(first_test, last_test + 1):
        tr, te = panel[panel.cohort < y], panel[panel.cohort == y]
        res = te[["cik", "name", "cohort"]].copy()
        res[label] = te[label].values
        for name, make in makers.items():
            mdl = make().fit(tr[feats], tr[label])
            res[name] = mdl.predict_proba(te[feats])[:, 1]
            if keep_models:
                fitted[(y, name)] = mdl
        out.append(res)
        if verbose:
            print(f"  test {y}: trained on {len(tr):,} rows ({int(tr[label].sum())} targets), "
                  f"scored {len(te):,} ({int(te[label].sum())} targets)", flush=True)
    preds = pd.concat(out, ignore_index=True)
    return (preds, fitted) if keep_models else preds


def hits_at_k(y, score, k=50):
    """
    Number of true targets among the k highest scores. If several companies tie for
    the last places (a decision tree gives few distinct scores), the tied group is
    shared out evenly, which is the expected count under a random tie-break.
    """
    y, s = np.asarray(y, dtype=float), np.asarray(score, dtype=float)
    if len(s) <= k:
        return float(y.sum())
    cut = np.sort(s)[::-1][k - 1]
    above, tied = s > cut, s == cut
    return float(y[above].sum() + y[tied].sum() * (k - above.sum()) / tied.sum())


def chance_distribution(sizes, targets, k=50):
    """
    Exact distribution of the total number of hits if the names were drawn at random:
    a sum of independent hypergeometric variables, one per group (a cohort, or an
    industry within a cohort). `k` is the number of names drawn per group, one number
    for all groups or one per group.
    Returns an array p where p[h] is the probability of exactly h hits in total.
    """
    from scipy.stats import hypergeom
    sizes, targets = np.asarray(sizes, dtype=int), np.asarray(targets, dtype=int)
    ks = np.broadcast_to(np.asarray(k, dtype=int), sizes.shape)
    p = np.array([1.0])
    for n, t, kk in zip(sizes, targets, ks):
        kk = min(int(kk), int(n))
        h = np.arange(0, min(int(t), kk) + 1)
        p = np.convolve(p, hypergeom.pmf(h, int(n), int(t), kk))
    return p


def evaluate(preds, label, names, k=50):
    """
    Per-cohort and overall measures for each model.
      ap    average precision (area under the precision-recall curve)
      auc   area under the ROC curve
      hits  true targets among the top k names of the year
    """
    from sklearn.metrics import average_precision_score, roc_auc_score
    rows = []
    for name in names:
        for y, g in preds.groupby("cohort"):
            has = g[label].sum() > 0
            rows.append({"model": name, "cohort": y, "n": len(g), "targets": int(g[label].sum()),
                         "ap": average_precision_score(g[label], g[name]) if has else np.nan,
                         "auc": roc_auc_score(g[label], g[name]) if has else np.nan,
                         "hits": hits_at_k(g[label], g[name], k)})
    per = pd.DataFrame(rows)
    one = per[per.model == names[0]]
    expected = (k * one.targets / one.n).sum()
    chance = chance_distribution(one.n, one.targets, k)
    summ = per.groupby("model", sort=False).agg(ap=("ap", "mean"), auc=("auc", "mean"), hits=("hits", "sum"))
    summ["expected"] = expected
    summ["lift"] = summ.hits / expected
    # probability of at least this many hits by luck (hits rounded down, to be conservative)
    summ["p_value"] = [chance[int(np.floor(h)):].sum() for h in summ.hits]
    summ["base_rate"] = one.targets.sum() / one.n.sum()
    return per, summ


def top_k(df, score_col, k=50, seed=SEED):
    """The k highest-scored rows of one cohort; ties are broken by a seeded random draw."""
    rng = np.random.default_rng(seed + int(df.cohort.iloc[0]))
    tmp = df.assign(_tie=rng.random(len(df)))
    return tmp.sort_values([score_col, "_tie"], ascending=[False, False]).head(k).drop(columns="_tie")


class KerasMLP:
    """
    A small feed-forward neural network (tensorflow.keras) with the two methods the
    walk-forward loop needs, fit and predict_proba. Inputs are median-filled and
    standardised inside the class. Several networks with different random starts are
    averaged, because a single small network on 300 positives is noisy.
    """

    def __init__(self, hidden=(32, 16), dropout=0.2, l2=1e-4, epochs=30, batch_size=512,
                 lr=1e-3, n_seeds=3, seed=SEED):
        self.hidden, self.dropout, self.l2 = tuple(hidden), dropout, l2
        self.epochs, self.batch_size, self.lr = epochs, batch_size, lr
        self.n_seeds, self.seed = n_seeds, seed

    def _prep(self, X, fit=False):
        X = np.asarray(X, dtype="float32")
        if fit:
            self.med_ = np.nanmedian(X, axis=0)
        X = np.where(np.isnan(X), self.med_, X)
        if fit:
            self.mu_, self.sd_ = X.mean(axis=0), X.std(axis=0) + 1e-6
        return (X - self.mu_) / self.sd_

    def fit(self, X, y):
        import tensorflow as tf
        X, y = self._prep(X, fit=True), np.asarray(y, dtype="float32")
        weight = {0: 1.0, 1: float((len(y) - y.sum()) / max(y.sum(), 1.0))}    # balance the classes
        self.nets_ = []
        for s in range(self.n_seeds):
            tf.keras.utils.set_random_seed(self.seed + s)
            layers = [tf.keras.Input(shape=(X.shape[1],))]
            for h in self.hidden:
                layers.append(tf.keras.layers.Dense(h, activation="relu",
                                                    kernel_regularizer=tf.keras.regularizers.l2(self.l2)))
                layers.append(tf.keras.layers.Dropout(self.dropout))
            layers.append(tf.keras.layers.Dense(1, activation="sigmoid"))
            net = tf.keras.Sequential(layers)
            net.compile(optimizer=tf.keras.optimizers.Adam(self.lr), loss="binary_crossentropy")
            net.fit(X, y, epochs=self.epochs, batch_size=self.batch_size, class_weight=weight,
                    shuffle=True, verbose=0)
            self.nets_.append(net)
        return self

    def predict_proba(self, X):
        X = self._prep(X)
        p = np.mean([net.predict(X, batch_size=4096, verbose=0).ravel() for net in self.nets_], axis=0)
        return np.column_stack([1 - p, p])


def save_numbers(stage, numbers):
    """
    Numbers quoted in the text of the paper. Each one becomes a LaTeX command, so the
    paper never contains a result typed by hand: {"nDeals": "649"} gives \\nDeals.
    Command names may only contain letters.
    """
    lines = []
    for name, value in numbers.items():
        assert name.isalpha(), f"LaTeX command names take letters only: {name}"
        lines.append(f"\\newcommand{{\\{name}}}{{{_latex_minus(str(value))}}}")
    (TAB / f"numbers_{stage}.tex").write_text("\n".join(lines) + "\n")
    return numbers


# --------------------------------------------------------------------------
# CUSIP numbers (to link SEC company numbers to price data)
# --------------------------------------------------------------------------
RX_CUSIP_NEAR = re.compile(r"CUSIP", re.I)
RX_CUSIP_TOKEN = re.compile(r"(?<![0-9A-Za-z])([0-9A-Z]{3})[ \-]?([0-9A-Z]{3})[ \-]?([0-9A-Z]{2})[ \-]?([0-9])(?![0-9A-Za-z])")


def cusip_check_digit(first8):
    """The ninth character of a CUSIP is a check digit computed from the first eight."""
    total = 0
    for i, ch in enumerate(first8):
        if ch.isdigit():
            v = int(ch)
        elif ch.isalpha():
            v = ord(ch.upper()) - 55            # A=10 ... Z=35
        else:
            v = {"*": 36, "@": 37, "#": 38}.get(ch, 0)
        if i % 2 == 1:
            v *= 2
        total += v // 10 + v % 10
    return (10 - total % 10) % 10


def find_cusips(text):
    """
    CUSIP numbers printed in a Schedule 13G or 13D: nine-character codes within 150
    characters of the word CUSIP that pass the check-digit test, most frequent first.
    """
    from collections import Counter
    found = Counter()
    for m in RX_CUSIP_NEAR.finditer(text):
        window = text[max(0, m.start() - 150): m.end() + 150]
        for t in RX_CUSIP_TOKEN.finditer(window):
            code = "".join(t.groups()).upper()
            if not any(c.isdigit() for c in code[:8]) or len(set(code)) == 1:
                continue                           # a nine-letter word, or the placeholder 000000000
            if cusip_check_digit(code[:8]) == int(code[8]):
                found[code] += 1
    return [c for c, _ in found.most_common()]

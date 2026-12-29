"""Watchlist-Analyse (v13: 🟢 nur, wenn der Umsatz nicht dauerhaft schrumpft (Quartal unter −10 % und Geschäftsjahr im Minus -> höchstens 🟡); v12: einzelne Yahoo-Aussetzer werden am Ende einmal mit längerer Pause nachgeholt; v11: Rücksetzer-Grenze je nach Schwankung (ruhig −18 %, mittel −25 %, wild −30 %); v10: besonders schonender Abruf (5-9 s Pause) mit Pausen und Abbruch bei Yahoo-Sperre): Rücksetzer, Qualitaet, Bewertung, Ergebnis-Ampel, Turnaround.

v7: Turnaround-Modul (Spalte AE "Turnaround", 2 Jahre Kurshistorie): "🔄 Kandidat", wenn die Aktie
    mind. 40 % unter dem 2-Jahres-Hoch steht, das Tief mind. ca. 2 Monate her ist und der Kurs
    mind. 10 % darüber liegt, der Trend dreht (Kurs über steigendem/flachem MA200 oder Golden Cross),
    die Zahlen besser werden (Marge steigt, Verlust schrumpft oder Analysten heben Schätzungen)
    und die Firma nicht in Geldnot ist. Unabhängig von der Ampel; sonst steht dort, was fehlt.
    "🔸 Frühphase": alles erfüllt bis auf die Trendwende (nur zum Beobachten).
    Die Ampel selbst ist unverändert wie in v6.
    Auslandsbörsen (Paris, London, Kopenhagen, Amsterdam, Mailand, Madrid, Zürich, Stockholm, Seoul,
    Tokio, Hongkong u. a.) über Google-Präfix wie EPA:, LON:, CPH:, KRX:, TYO:.

v6 (nach Backtest über 9-10 Jahre, 139 große US-/DAX-Werte und die Watchlist, siehe backtest.py):
    Die Anzahl der Boden-Signale hatte keinen messbaren Vorhersagewert. Messbar war nur, wie tief
    eine Aktie unter ihrem 200-Tage-Schnitt (MA200) liegt. Die Ampel richtet sich deshalb jetzt danach:
      🟢 Tiefer Rücksetzer: mind. 25 % unter MA200, Qualität ok, Bewertung ab 50
      🟡 Rücksetzer: 15-25 % unter MA200 (oder mind. 25 % darunter, aber teuer bewertet)
      ⚪ Kein Rücksetzer (bzw. "Läuft bereits" bei heiß gelaufenen Aktien)
      🔴 Qualität zu schwach (unverändert)
    Die 7 Boden-Signale werden weiter angezeigt, entscheiden aber nicht mehr über die Farbe.
    Krypto (ohne Fundamentaldaten) höchstens 🟡, da nicht im Backtest.

v5: Filter "Läuft bereits": Liegt der Kurs mehr als 10 % über dem 200-Tage-Schnitt oder ist er
    in rund einem Monat (21 Handelstage) um mehr als 25 % gestiegen, gibt es kein 🟢/🟡 mehr, sondern
    "⚪ Läuft bereits, kein Boden" (Boden-Signale feuern sonst auch in jedem Aufwärtstrend).
    "teuer bewertet" steht jetzt immer bei einer Bewertung unter 50.
    Fehlen die Fundamentaldaten (Yahoo-Sperre), gibt es "Fehler:" statt eines Ergebnisses nur aus Kursdaten.
    Ein Anzeige-Zusatz " · Dividende …" im Namen wird ignoriert.
    Leere Kurszeilen (Yahoo außerhalb der Handelszeit) werden direkt verworfen.

Aufruf:  python watchlist_analyse.py watchlist.json > ergebnis.json
watchlist.json: [["Beispiel AG", "NASDAQ:ABCD", "Beobachten"], ...]
  (dritter Wert = Status aus der Watchlist, optional; "Spaßdepot" schaltet den Wachstumsmodus ein,
   ebenso eine negative Gewinnmarge)
Ausgabe: {"rows": [...Tabellenzeilen inkl. Kopfzeile...], "alerts": [...]}
"""
import json
import random
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HEADER = [
    "Aktie", "Ticker", "Stand", "Kurs", "Tag %", "RSI 14",
    "Boden-Signale (0-7)",
    "Volumen-Kapitulation", "RSI-Erholung", "Bullische Divergenz", "Höheres Tief",
    "MA20 zurückerobert", "MACD-Kreuz", "Weit unter MA200",
    "Qualität (0-100)", "Umsatzwachstum", "Gewinnmarge", "Freier Cashflow",
    "Verschuldung (D/E %)", "Eigenkapitalrendite",
    "Bewertung (0-100)", "PEG", "Forward-KGV", "KUV",
    "Ergebnis", "News / Grund",
    "Modus", "Rule of 40", "Cash-Reichweite (Jahre)", "Verwässerung 12M", "Turnaround",
]


# Mindest-Bewertung (0-100) fuer 🟢: teure Aktien bekommen hoechstens 🟡
MIN_BEWERTUNG_GRUEN = 50
# Rücksetzer-Schwellen (Abstand zum 200-Tage-Schnitt), seit v11 abhängig von der Schwankung
# (annualisierte Volatilität der letzten 252 Handelstage). Backtest v11 (39 US-Werte, 10 Jahre):
# ruhige Aktien erreichen −25 % fast nie; ab −18 % lagen sie 12 Monate später im Schnitt
# deutlich besser als an normalen Tagen. Wilde Aktien erst ab −30 %.
# (obergrenze_vol, grün_ab, gelb_ab, Bezeichnung)
VOL_KLASSEN = [
    (0.35, -0.18, -0.10, "ruhig"),
    (0.50, -0.25, -0.15, "mittel"),
    (9.99, -0.30, -0.18, "wild"),
]
TIEF_RUECKSETZER = -0.25   # Rückfall, falls keine Volatilität berechenbar
RUECKSETZER = -0.15


def schwellen(vol):
    """Grün- und Gelb-Grenze passend zur Schwankung der Aktie."""
    if vol is None:
        return TIEF_RUECKSETZER, RUECKSETZER, None
    for top, gruen, gelb, name in VOL_KLASSEN:
        if vol < top:
            return gruen, gelb, name
    return TIEF_RUECKSETZER, RUECKSETZER, None
# Heiß gelaufen: kein Boden, wenn Kurs so weit über MA200 liegt oder so stark in ~1 Monat gestiegen ist
MAX_UEBER_MA200 = 0.10
MAX_ANSTIEG_1M = 0.25


BOERSEN = {
    "FRA": ".F", "EPA": ".PA", "LON": ".L", "CPH": ".CO", "AMS": ".AS", "BIT": ".MI", "BME": ".MC",
    "HEL": ".HE", "STO": ".ST", "OSL": ".OL", "SWX": ".SW", "VTX": ".SW", "EBR": ".BR", "ELI": ".LS",
    "VIE": ".VI", "WSE": ".WA", "KRX": ".KS", "KOSDAQ": ".KQ", "TYO": ".T", "HKG": ".HK", "TPE": ".TW",
    "ASX": ".AX", "TSE": ".TO", "SGX": ".SI",
}


def yf_symbol(google_ticker: str) -> str:
    g = google_ticker.strip()
    if g.startswith("ETR:"):
        return g[4:] + ".DE"
    if g.startswith("CURRENCY:"):
        pair = g[9:]
        return f"{pair[:3]}-{pair[3:]}"
    # Auslandsbörsen: Google-Präfix -> Yahoo-Endung (z. B. EPA:MC -> MC.PA, CPH:NOVO-B -> NOVO-B.CO)
    if ":" in g:
        ex, sym = g.split(":", 1)
        if ex in BOERSEN:
            return sym + BOERSEN[ex]
    if ":" in g:
        g = g.split(":", 1)[1]
    return g.replace(".", "-")  # US-Aktienklassen: MOG.A -> MOG-A (Yahoo-Schreibweise)


# ---------- Technische Indikatoren ----------

def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def swing_lows(low: pd.Series, w: int = 3) -> list:
    """Indizes lokaler Tiefs (tiefster Wert im Fenster +-w)."""
    idx = []
    vals = low.values
    for i in range(w, len(vals) - w):
        if vals[i] == vals[i - w:i + w + 1].min():
            idx.append(i)
    return idx


def signals(df: pd.DataFrame) -> dict:
    c, l, v = df["Close"], df["Low"], df["Volume"]
    r = rsi(c)
    ma20, ma50, ma200 = c.rolling(20).mean(), c.rolling(50).mean(), c.rolling(200).mean()
    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    sig = macd.ewm(span=9, adjust=False).mean()
    n = len(c)
    out = {}

    # 1 Volumen-Kapitulation: in den letzten 15 Tagen ein Tag mit >2x Durchschnittsvolumen (50T),
    #   dessen Tief zugleich das tiefste der letzten 60 Tage war.
    vavg = v.rolling(50).mean()
    cap = False
    if v.sum() > 0:
        for i in range(max(0, n - 15), n):
            if vavg.iloc[i] and v.iloc[i] > 2 * vavg.iloc[i] and l.iloc[i] <= l.iloc[max(0, i - 59):i + 1].min():
                cap = True
    out["Volumen-Kapitulation"] = cap

    # 2 RSI-Erholung: RSI war in den letzten 15 Tagen unter 30 und ist jetzt wieder darueber.
    out["RSI-Erholung"] = bool(r.iloc[-15:].min() < 30 and r.iloc[-1] > 30)

    # 3/4 Swing-Tiefs der letzten 60 Tage
    lows = [i for i in swing_lows(l) if i >= n - 60]
    div = higher = False
    if len(lows) >= 2:
        a, b = lows[-2], lows[-1]
        div = bool(l.iloc[b] < l.iloc[a] and r.iloc[b] > r.iloc[a])
        higher = bool(l.iloc[b] > l.iloc[a] and c.iloc[-1] > l.iloc[b])
    out["Bullische Divergenz"] = div
    out["Höheres Tief"] = higher

    # 5 MA20 zurueckerobert: Kurs ueber MA20 und MA20 steigt (vs. vor 5 Tagen)
    out["MA20 zurückerobert"] = bool(c.iloc[-1] > ma20.iloc[-1] and ma20.iloc[-1] > ma20.iloc[-6])

    # 6 MACD-Kreuz: MACD liegt ueber Signallinie, Kreuzung nach oben in den letzten 10 Tagen
    above = macd > sig
    cross = any((not above.iloc[i - 1]) and above.iloc[i] for i in range(n - 10, n))
    out["MACD-Kreuz"] = bool(above.iloc[-1] and cross)

    # 7 Weit unter MA200: Kurs mindestens 25 % unter dem 200-Tage-Schnitt
    out["Weit unter MA200"] = bool(pd.notna(ma200.iloc[-1]) and c.iloc[-1] <= 0.75 * ma200.iloc[-1])

    # Heiß gelaufen? (kein Boden-Signal, sondern Filter)
    hot = None
    ma200_dist = float(c.iloc[-1] / ma200.iloc[-1] - 1) if pd.notna(ma200.iloc[-1]) else None
    chg_1m = float(c.iloc[-1] / c.iloc[-22] - 1) if n >= 22 else None
    if chg_1m is not None and chg_1m > MAX_ANSTIEG_1M:
        hot = f"+{chg_1m * 100:.0f} % in 1 Monat".replace(".", ",")
    elif ma200_dist is not None and ma200_dist > MAX_UEBER_MA200:
        hot = f"+{ma200_dist * 100:.0f} % über MA200".replace(".", ",")

    lr = np.log(c).diff().dropna()
    vol = float(lr.iloc[-252:].std() * np.sqrt(252)) if len(lr) >= 120 else None

    return {"signals": out, "rsi": float(r.iloc[-1]), "hot": hot, "ma200_dist": ma200_dist, "vol": vol,
            "close": float(c.iloc[-1]), "chg": float(c.iloc[-1] / c.iloc[-2] - 1)}


# ---------- Fundamentaldaten ----------

def tier(x, steps, pts):
    """steps absteigend; gibt Punkte fuer erste Schwelle, die x erreicht."""
    for s, p in zip(steps, pts):
        if x >= s:
            return p
    return 0


def quality(info: dict):
    parts, vals = [], {}
    g = info.get("revenueGrowth")
    m = info.get("profitMargins")
    f = info.get("freeCashflow")
    d = info.get("debtToEquity")
    e = info.get("returnOnEquity")
    vals.update(growth=g, margin=m, fcf=f, de=d, roe=e)
    pts = {}  # Teilpunkte je Baustein, fuer die Begruendung bei Rot
    if g is not None:
        pts["Umsatz schrumpft" if g < 0 else "wenig Wachstum"] = tier(g, [0.20, 0.10, 0.05, 0.0], [20, 15, 10, 5])
    if m is not None:
        pts["kaum Gewinn"] = tier(m, [0.20, 0.10, 0.05, 1e-9], [20, 15, 10, 5])
    if f is not None:
        pts["negativer Cashflow"] = 20 if f > 0 else 0
    # Bei Banken/Finanzdienstleistern gehoert hohe Verschuldung zum Geschaeftsmodell -> nicht werten
    if d is not None and info.get("sector") != "Financial Services":
        pts["hohe Schulden"] = 20 if d <= 50 else 15 if d <= 100 else 8 if d <= 200 else 0
    if e is not None:
        pts["geringe Kapitalrendite"] = tier(e, [0.20, 0.10, 0.05, 1e-9], [20, 15, 10, 5])
    parts = list(pts.values())
    score = round(sum(parts) / (20 * len(parts)) * 100) if parts else None
    vals["weakest"] = min(pts, key=pts.get) if pts else None
    return score, vals


def valuation(info: dict):
    peg = info.get("trailingPegRatio") or info.get("pegRatio")
    fpe = info.get("forwardPE")
    ps = info.get("priceToSalesTrailing12Months")
    parts = []
    if peg is not None and peg > 0:
        parts.append(100 if peg <= 1 else 75 if peg <= 1.5 else 50 if peg <= 2 else 25 if peg <= 3 else 0)
    if fpe is not None:
        parts.append(0 if fpe <= 0 else 100 if fpe <= 15 else 75 if fpe <= 25 else 50 if fpe <= 35 else 25 if fpe <= 50 else 0)
    if ps is not None and ps > 0:
        parts.append(100 if ps <= 2 else 75 if ps <= 5 else 50 if ps <= 10 else 25 if ps <= 20 else 0)
    score = round(sum(parts) / len(parts)) if parts else None
    return score, {"peg": peg, "fpe": fpe, "ps": ps}


# ---------- Wachstumsmodus ----------

def dilution(t):
    """Veraenderung der Aktienanzahl ueber ca. 12 Monate (Quartalsbilanzen)."""
    try:
        bs = t.quarterly_balance_sheet
        for key in ("Ordinary Shares Number", "Share Issued"):
            if key in bs.index:
                s = bs.loc[key].dropna()
                if len(s) >= 4 and s.iloc[3] > 0:
                    return float(s.iloc[0] / s.iloc[3] - 1)
    except Exception:
        pass
    return None


def growth_metrics(info: dict, dil):
    g = info.get("revenueGrowth")
    rev = info.get("totalRevenue")
    fcf = info.get("freeCashflow")
    cash = info.get("totalCash")
    fcf_margin = fcf / rev if (fcf is not None and rev) else None
    r40 = (g + fcf_margin) * 100 if (g is not None and fcf_margin is not None) else None
    if fcf is None:
        runway = None
    elif fcf >= 0:
        runway = float("inf")
    else:
        runway = cash / -fcf if cash is not None else None
    return {"growth": g, "gross": info.get("grossMargins"), "r40": r40, "runway": runway, "dil": dil}


def growth_quality(m: dict):
    parts = []  # (punkte, maximal)
    if m["r40"] is not None:
        r = m["r40"]
        parts.append((30 if r >= 40 else 20 if r >= 25 else 10 if r >= 10 else 0, 30))
    if m["growth"] is not None:
        g = m["growth"]
        parts.append((25 if g >= 0.5 else 20 if g >= 0.3 else 12 if g >= 0.15 else 6 if g >= 0.05 else 0, 25))
    if m["gross"] is not None:
        gm = m["gross"]
        parts.append((15 if gm >= 0.6 else 11 if gm >= 0.4 else 7 if gm >= 0.25 else 3 if gm > 0 else 0, 15))
    if m["runway"] is not None:
        rw = m["runway"]
        parts.append((15 if rw >= 3 else 11 if rw >= 2 else 6 if rw >= 1 else 0, 15))
    if m["dil"] is not None:
        d = m["dil"]
        parts.append((15 if d <= 0.02 else 11 if d <= 0.05 else 6 if d <= 0.10 else 0, 15))
    if not parts:
        return None
    return round(sum(p for p, _ in parts) / sum(mx for _, mx in parts) * 100)


def growth_valuation(info: dict):
    ps = info.get("priceToSalesTrailing12Months")
    g = info.get("revenueGrowth")
    if ps is None or g is None:
        return None
    if g <= 0:
        return 0
    ratio = ps / (g * 100)  # KUV je Prozentpunkt Wachstum
    return 100 if ratio <= 0.2 else 75 if ratio <= 0.35 else 50 if ratio <= 0.5 else 25 if ratio <= 0.8 else 0


def pct(x):
    return f"{x * 100:+.1f} %".replace(".", ",").replace("-", "−")


def lage(s, prefix=""):
    """Farbe und Text allein aus der Kurslage (Abstand zum MA200)."""
    d = s.get("ma200_dist")
    if d is None:
        return "⚪", prefix + "Noch keine 200-Tage-Linie"
    gruen, gelb, klasse = schwellen(s.get("vol"))
    zusatz = f", {klasse}: grün ab {gruen * 100:.0f} %".replace("-", "−") if klasse else ""
    if d <= gruen:
        return "🟢", f"{prefix}Tiefer Rücksetzer ({pct(d)} zum MA200{zusatz})"
    if d <= gelb:
        return "🟡", f"{prefix}Rücksetzer ({pct(d)} zum MA200{zusatz})"
    if s.get("hot"):
        return "⚪", f"{prefix}Läuft bereits, kein Rücksetzer ({s['hot']})"
    return "⚪", f"{prefix}Kein Rücksetzer ({pct(d)} zum MA200)"


def finish(farbe, text, val, gruen_erlaubt=True):
    if farbe == "🟢" and (not gruen_erlaubt or (val is not None and val < MIN_BEWERTUNG_GRUEN)):
        farbe = "🟡"
    base = f"{farbe} {text}"
    if val is not None and val < MIN_BEWERTUNG_GRUEN:
        base += " · teuer bewertet"
    return base


def growth_verdict(q, n_sig, val, m, s):
    if q is None or q < 50:
        base = "🔴 Wachstum: " + growth_reason(m)
        if val is not None and val < MIN_BEWERTUNG_GRUEN:
            base += " · teuer bewertet"
        return base
    farbe, text = lage(s, "Wachstum: ")
    return finish(farbe, text, val)


def growth_reason(m: dict) -> str:
    """Groesster Schwachpunkt einer Wachstumsfirma, in Prioritaet."""
    g, rw, dil, r40 = m.get("growth"), m.get("runway"), m.get("dil"), m.get("r40")
    if g is not None and g < 0:
        return "Umsatz schrumpft"
    strong = g is not None and g >= 0.3
    if rw is not None and rw < 1:
        return "stark, aber Geld knapp" if strong else "Geld knapp"
    if dil is not None and dil > 0.10:
        return "stark, aber starke Verwässerung" if strong else "starke Verwässerung"
    if g is not None and g < 0.15:
        return "wenig Wachstum"
    if r40 is not None and r40 < 10:
        return "hoher Cash-Verbrauch"
    return "schwach"


UMSATZ_SCHRUMPF_GRENZE = -0.10   # v13: Quartal (ggü. Vorjahr) schlechter als −10 % ...


def umsatz_geschaeftsjahr(t):
    """Umsatzveränderung letztes Geschäftsjahr ggü. Vorjahr (z. B. -0.18), sonst None."""
    try:
        inc = t.income_stmt
        if inc is None or inc.empty or "Total Revenue" not in inc.index:
            return None
        rev = inc.loc["Total Revenue"].dropna()
        if len(rev) < 2 or not rev.iloc[1]:
            return None
        return float(rev.iloc[0] / rev.iloc[1] - 1)   # Spalten: neuestes Jahr zuerst
    except Exception:
        return None


def umsatz_bremse(ver, g, t):
    """v13: 🟢 nur, wenn der Umsatz nicht dauerhaft schrumpft. Greift nur, wenn das letzte Quartal
    mehr als 10 % unter dem Vorjahresquartal liegt UND auch das letzte Geschäftsjahr geschrumpft ist.
    Fehlen die Jahreszahlen, bleibt alles wie es ist (keine Strafe ohne Beleg)."""
    if not ver.startswith("🟢") or g is None or g >= UMSATZ_SCHRUMPF_GRENZE:
        return ver
    gj = umsatz_geschaeftsjahr(t)
    if gj is None or gj >= 0:
        return ver
    zusatz = f" · Umsatz schrumpft (Quartal {g*100:.0f} %, Geschäftsjahr {gj*100:.0f} %)".replace("-", "−")
    return "🟡" + ver[1:] + zusatz


def verdict(q, n_sig, val, weakest, s):
    if q is not None and q < 60:
        base = "🔴 Schwach: " + (weakest or "Qualität niedrig")
        if val is not None and val < MIN_BEWERTUNG_GRUEN:
            base += " · teuer bewertet"
        return base
    farbe, text = lage(s)
    # ohne Fundamentaldaten (z. B. Bitcoin) nicht im Backtest geprüft -> höchstens 🟡
    return finish(farbe, text, val, gruen_erlaubt=q is not None)


# ---------- Turnaround-Modul (v7) ----------
# Sucht Firmen, die weit unter ihrem 2-Jahres-Hoch stehen, deren Kurs schon länger nicht mehr
# fällt, deren Trend dreht und deren Zahlen besser werden (auch wenn sie noch schwach sind),
# und die finanziell nicht in Not sind. Bewusst unabhängig von der Ampel (auch bei 🔴).
TA_MIN_ABSTAND_HOCH = -0.40   # mind. 40 % unter dem 2-Jahres-Hoch
TA_MIN_TAGE_SEIT_TIEF = 40     # Tief mind. ca. 2 Monate her
TA_MIN_ERHOLUNG = 0.10         # mind. 10 % über dem Tief


def _improving(t):
    """Werden die Zahlen besser? Gibt Liste mit Gründen zurück."""
    why = []
    try:
        q = t.quarterly_income_stmt
        if q is not None and not q.empty:
            rev = q.loc["Total Revenue"] if "Total Revenue" in q.index else None
            op = q.loc["Operating Income"] if "Operating Income" in q.index else None
            ni = q.loc["Net Income"] if "Net Income" in q.index else None
            j = 4 if q.shape[1] > 4 else q.shape[1] - 1  # gleiches Quartal im Vorjahr
            if j >= 1 and rev is not None and op is not None and rev.iloc[0] and rev.iloc[j]:
                m0, m1 = op.iloc[0] / rev.iloc[0], op.iloc[j] / rev.iloc[j]
                if pd.notna(m0) and pd.notna(m1) and m0 > m1 + 0.02:
                    why.append("Marge steigt")
            if j >= 1 and ni is not None and pd.notna(ni.iloc[0]) and pd.notna(ni.iloc[j]):
                if ni.iloc[j] < 0 and ni.iloc[0] > ni.iloc[j] * 0.5:
                    why.append("Verlust schrumpft" if ni.iloc[0] < 0 else "wieder Gewinn")
    except Exception:
        pass
    try:
        et = t.eps_trend
        if et is not None and not et.empty and "0y" in et.index:
            cur, old = et.loc["0y", "current"], et.loc["0y", "90daysAgo"]
            if pd.notna(cur) and pd.notna(old) and cur > old + abs(old) * 0.03:
                why.append("Analysten heben Schätzungen")
    except Exception:
        pass
    return why


def _survival(info, dil):
    """Finanziell sicher genug? Gibt (ok, Grund) zurück."""
    fcf, cash = info.get("freeCashflow"), info.get("totalCash")
    if fcf is not None and fcf < 0 and cash is not None and cash / -fcf < 1.5:
        return False, "Geld knapp"
    if dil is not None and dil > 0.10:
        return False, "starke Verwässerung"
    de = info.get("debtToEquity")
    if fcf is not None and fcf < 0 and de is not None and de > 200 and info.get("sector") != "Financial Services":
        return False, "hohe Schulden bei negativem Cashflow"
    return True, ""


def turnaround(df, info, t, dil, is_equity):
    c = df["Close"]
    n = len(c)
    if n < 250:
        return "– (zu wenig Kurshistorie)", False
    dd = float(c.iloc[-1] / c.max() - 1)
    if dd > TA_MIN_ABSTAND_HOCH:
        return "–", False
    pos_high = int(np.argmax(c.values))
    pos_low = pos_high + int(np.argmin(c.values[pos_high:]))  # Tief NACH dem Hoch
    tage = n - 1 - pos_low
    erholung = float(c.iloc[-1] / c.iloc[pos_low] - 1)
    ma50, ma200 = c.rolling(50).mean(), c.rolling(200).mean()
    trend = bool(c.iloc[-1] > ma200.iloc[-1] and ma200.iloc[-1] >= ma200.iloc[-21] * 0.995)
    gc = any(ma50.iloc[i - 1] <= ma200.iloc[i - 1] and ma50.iloc[i] > ma200.iloc[i]
             for i in range(max(201, n - 30), n))
    fehlt, gruende = [], []
    if tage < TA_MIN_TAGE_SEIT_TIEF or erholung < TA_MIN_ERHOLUNG:
        fehlt.append("Boden noch frisch")
    if trend or gc:
        gruende.append("Golden Cross" if gc else "Trend dreht")
    else:
        fehlt.append("Trendwende")
    if is_equity:
        imp = _improving(t)
        if imp:
            gruende += imp
        else:
            fehlt.append("bessere Zahlen")
        ok, grund = _survival(info, dil)
        if not ok:
            fehlt.append(grund)
    seit = f"{tage} Handelstagen" if tage < 42 else f"{round(tage / 21)} Mon."
    lage_txt = f"{pct(dd)} zum 2J-Hoch, Tief vor {seit}"
    if not fehlt:
        return "🔄 Kandidat | " + ", ".join([lage_txt] + gruende), True
    if fehlt == ["Trendwende"]:
        # alles erfüllt bis auf die Trendwende: Vorstufe, nur zum Beobachten (kein Push)
        return "🔸 Frühphase | " + ", ".join([lage_txt] + gruende) + "; fehlt: Trendwende", False
    return f"– ({lage_txt}; fehlt: {', '.join(fehlt)})", False


def fmt(x):
    if x is None or (isinstance(x, float) and (np.isnan(x) or np.isinf(x))):
        return ""
    return round(float(x), 4)


def analyse_one(yf, name, sym, status, stand):
    """Analysiert eine Aktie. Gibt (row, alert oder None, turnaround_ok) zurück, wirft bei Fehlern."""
    t = yf.Ticker(sym)
    df = t.history(period="2y", interval="1d", auto_adjust=True).dropna(subset=["Close"])
    if len(df) < 60:
        raise ValueError("zu wenig Kursdaten")
    s = signals(df)
    try:
        info = t.info or {}
    except Exception:
        info = {}
    is_equity = info.get("quoteType", "EQUITY") == "EQUITY"
    q, qv = quality(info) if is_equity else (None, {})
    if is_equity and q is None:
        # Yahoo sperrt die Fundamentaldaten zeitweise (401/429); ohne sie wäre das Ergebnis
        # nur aus Kursdaten und könnte fälschlich 🟢 zeigen -> lieber als Fehler melden
        raise ValueError("keine Fundamentaldaten von Yahoo (evtl. Sperre, später erneut)")
    val, vv = valuation(info) if is_equity else (None, {})
    n_sig = sum(s["signals"].values())
    margin = info.get("profitMargins")
    growth_mode = is_equity and (
        (status or "").strip().lower() == "spaßdepot" or (margin is not None and margin < 0))
    gm = {}
    dil = dilution(t) if is_equity else None
    if growth_mode:
        gm = growth_metrics(info, dil)
        q = growth_quality(gm)
        val = growth_valuation(info)
        ver = growth_verdict(q, n_sig, val, gm, s)
        modus = "Wachstum"
    else:
        ver = verdict(q, n_sig, val, qv.get("weakest"), s)
        if is_equity:
            ver = umsatz_bremse(ver, qv.get("growth"), t)
        modus = "Standard" if is_equity else "Krypto/Sonstiges"
    row = [name, sym, stand, fmt(s["close"]), fmt(s["chg"]), fmt(s["rsi"]), n_sig]
    row += ["✓" if s["signals"][k] else "–" for k in HEADER[7:14]]
    row += [q if q is not None else "", fmt(qv.get("growth")), fmt(qv.get("margin")),
            ("ja" if qv["fcf"] > 0 else "nein") if qv.get("fcf") is not None else "",
            fmt(qv.get("de")), fmt(qv.get("roe")),
            val if val is not None else "", fmt(vv.get("peg")), fmt(vv.get("fpe")), fmt(vv.get("ps")),
            ver, ""]
    # Name hinter das Farbsymbol, damit man in langen Tabellen nicht verrutscht
    row[HEADER.index("Ergebnis")] = f"{ver[0]} {name} |{ver[1:]}"
    rw = gm.get("runway")
    row += [modus, fmt(gm.get("r40")),
            ("unbegrenzt" if rw == float("inf") else fmt(rw)) if rw is not None else "",
            fmt(gm.get("dil"))]
    ta_txt, ta_ok = turnaround(df, info, t, dil, is_equity)
    row.append(ta_txt)
    alert = None
    if ver.startswith("🟢") or abs(s["chg"]) >= 0.08:
        alert = {"aktie": name, "ticker": sym, "ergebnis": ver, "tag_pct": round(s["chg"] * 100, 1)}
    return row, alert, ta_ok


def fehler_row(name, sym, stand, text):
    err = [name, sym, stand] + [""] * (len(HEADER) - 3)
    err[HEADER.index("Ergebnis")] = text
    return err


def main():
    import yfinance as yf

    wl = json.load(open(sys.argv[1]))
    stand = datetime.now(ZoneInfo("Europe/Berlin")).strftime("%d.%m.%Y %H:%M")
    rows, alerts, turnarounds = [HEADER], [], []
    pause_min, pause_max = 5.0, 9.0   # Sekunden Pause zwischen zwei Aktien (schonend fuer Yahoo)
    max_fehler_folge = 4              # so viele Yahoo-Fehler in Folge -> Abbruch, nicht weiter nachfragen
    # v12: Nachholrunde für einzelne Aussetzer (nicht bei vermuteter Sperre)
    max_nachholen = 8                 # mehr Fehler = eher ein Yahoo-Problem -> nicht nachholen
    nach_pause_start = 60             # Sekunden Wartezeit vor der Nachholrunde
    nach_pause_min, nach_pause_max = 15.0, 25.0
    fehler_folge, gesperrt, erste = 0, False, True
    fehlgeschlagen = []               # (Zeilenindex, name, sym, status)
    for entry in wl:
        name, gt = (entry + [None, None])[:2]
        status = entry[2] if len(entry) > 2 else ""
        if not name or not gt:
            continue
        # Anzeige-Zusatz aus der Watchlist (z. B. "BMW · Dividende 7,7 %") nicht mitnehmen
        name = str(name).split(" · Dividende")[0].strip()
        sym = yf_symbol(gt)
        if gesperrt:
            # Yahoo hat mehrfach hintereinander abgelehnt: keine weiteren Anfragen schicken
            rows.append(fehler_row(name, sym, stand,
                                   "Fehler: Yahoo-Sperre vermutet, nicht abgefragt (Abbruch zum Schutz)"))
            continue
        if not erste:
            time.sleep(random.uniform(pause_min, pause_max))
        erste = False
        try:
            row, alert, ta_ok = analyse_one(yf, name, sym, status, stand)
            rows.append(row)
            if alert:
                alerts.append(alert)
            if ta_ok:
                turnarounds.append(name)
            fehler_folge = 0
        except Exception as ex:  # eine Aktie darf den Lauf nicht abbrechen
            rows.append(fehler_row(name, sym, stand, f"Fehler: {ex}"))
            fehlgeschlagen.append((len(rows) - 1, name, sym, status))
            fehler_folge += 1
            if fehler_folge >= max_fehler_folge:
                gesperrt = True

    # Nachholrunde: einzelne Aussetzer einmal mit längerer Pause erneut abfragen
    nachgeholt = []
    if fehlgeschlagen and not gesperrt and len(fehlgeschlagen) <= max_nachholen:
        time.sleep(nach_pause_start)
        fehler_in_folge = 0
        for i, (idx, name, sym, status) in enumerate(fehlgeschlagen):
            if i:
                time.sleep(random.uniform(nach_pause_min, nach_pause_max))
            try:
                row, alert, ta_ok = analyse_one(yf, name, sym, status, stand)
                rows[idx] = row
                if alert:
                    alerts.append(alert)
                if ta_ok:
                    turnarounds.append(name)
                nachgeholt.append(name)
                fehler_in_folge = 0
            except Exception as ex:
                rows[idx] = fehler_row(name, sym, stand, f"Fehler (auch im 2. Versuch): {ex}")
                fehler_in_folge += 1
                if fehler_in_folge >= 2:  # Yahoo will gerade nicht -> nicht weiter nachbohren
                    break
    json.dump({"rows": rows, "alerts": alerts, "turnarounds": turnarounds, "nachgeholt": nachgeholt},
              sys.stdout, ensure_ascii=False)


if __name__ == "__main__":
    main()

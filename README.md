# Aktien-Watchlist

Analyse-Skript für die Google-Tabelle „Aktien-Watchlist Live“.

- `watchlist_analyse.py`: aktuelle Version (v13): 🟢 nur, wenn der Umsatz nicht dauerhaft schrumpft (letztes Quartal unter −10 % ggü. Vorjahresquartal UND letztes Geschäftsjahr im Minus -> höchstens 🟡); volatilitätsabhängige Rücksetzer-Grenzen (ruhig −18 %, mittel −25 %, wild −30 % unter MA200); einzelne Yahoo-Aussetzer werden am Ende einmal mit längerer Pause nachgeholt (nicht bei vermuteter Sperre).
- Die geplanten Aufgaben (Tagesupdate 17:57, Abendanalyse 22:45, Mo–Fr) holen das Skript von hier.
- Daten kommen von Yahoo (yfinance), schonend abgefragt.

Information, keine Anlageberatung.

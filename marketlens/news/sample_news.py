"""Local sample news dataset (illustrative, NOT real headlines).

The app is designed to work without any news API. This module ships a small,
deterministic set of realistic-sounding financial headlines for the four
instruments so the sentiment analysis demonstrably runs offline.

IMPORTANT
---------
These headlines were **written for this educational project** and do not
represent real reporting. The UI clearly labels them as sample content.
When a live news source is integrated later, only the loader changes - the
sentiment pipeline stays identical.
"""

from __future__ import annotations

import pandas as pd

SAMPLE_HEADLINES: list[dict] = [
    # --- SPY (2021-2025) ---
    {"date": "2021-03-15", "instrument": "SPY", "title": "Stocks rally to record high as US growth optimism returns"},
    {"date": "2021-06-10", "instrument": "SPY", "title": "Fed signals patient policy; equities climb on strong data"},
    {"date": "2021-09-21", "instrument": "SPY", "title": "Market falls as inflation worries weigh on investors"},
    {"date": "2022-01-18", "instrument": "SPY", "title": "Tech-led selloff drags S&P 500 into correction territory"},
    {"date": "2022-06-16", "instrument": "SPY", "title": "Stocks slump after hawkish central bank comments"},
    {"date": "2022-10-13", "instrument": "SPY", "title": "Stocks rebound sharply on slowing inflation report"},
    {"date": "2023-03-10", "instrument": "SPY", "title": "Banking sector concerns hit broad market sentiment"},
    {"date": "2023-07-19", "instrument": "SPY", "title": "Index surges to a fresh high as earnings beat estimates"},
    {"date": "2024-02-02", "instrument": "SPY", "title": "Jobs report fuels rally; investors buy risk assets"},
    {"date": "2024-11-05", "instrument": "SPY", "title": "Election week rally lifts equities to record close"},
    {"date": "2025-04-10", "instrument": "SPY", "title": "Stocks retreat on renewed tariff fears and weak guidance"},
    {"date": "2025-08-19", "instrument": "SPY", "title": "Broad market rises as earnings season delivers strong beats"},
    {"date": "2026-02-11", "instrument": "SPY", "title": "Equities slide as bond yields jump and growth worries mount"},
    {"date": "2026-07-22", "instrument": "SPY", "title": "S&P 500 climbs as consumers and factory data brighten outlook"},
    # --- QQQ ---
    {"date": "2021-11-02", "instrument": "QQQ", "title": "Nasdaq hits record as megacap tech surged on strong results"},
    {"date": "2021-12-28", "instrument": "QQQ", "title": "Tech stocks slide as investors rotate out of growth names"},
    {"date": "2022-01-27", "instrument": "QQQ", "title": "Nasdaq plunges into bear market; big tech crumbles"},
    {"date": "2022-05-05", "instrument": "QQQ", "title": "Growth concerns deepen as Nasdaq logs worst session in years"},
    {"date": "2023-01-25", "instrument": "QQQ", "title": "AI optimism fuels powerful rally in semiconductor names"},
    {"date": "2023-10-10", "instrument": "QQQ", "title": "Rising bond yields pressure high-valuation tech stocks"},
    {"date": "2024-05-15", "instrument": "QQQ", "title": "Chip giants soar after strong earnings and guidance"},
    {"date": "2024-12-13", "instrument": "QQQ", "title": "Rate-cut hopes boost Nasdaq to another record high"},
    {"date": "2025-06-06", "instrument": "QQQ", "title": "Nasdaq rallies on tech spending surge and positive outlook"},
    {"date": "2025-10-09", "instrument": "QQQ", "title": "Cloud and AI demand pushes tech shares to fresh highs"},
    {"date": "2026-03-25", "instrument": "QQQ", "title": "Tech index dips as guidance disappoints and selling accelerates"},
    {"date": "2026-08-06", "instrument": "QQQ", "title": "Optimism returns to Nasdaq after strong platform earnings"},
    # --- GLD ---
    {"date": "2021-06-01", "instrument": "GLD", "title": "Gold climbs on safe-haven demand amid market uncertainty"},
    {"date": "2022-03-08", "instrument": "GLD", "title": "Gold surges above fresh highs as geopolitical tensions spike"},
    {"date": "2022-09-26", "instrument": "GLD", "title": "Precious metals slide as the dollar strengthens"},
    {"date": "2023-05-04", "instrument": "GLD", "title": "Gold tumbles as risk appetite improves and yields rise"},
    {"date": "2023-12-04", "instrument": "GLD", "title": "Haven buyers push gold to a record as bonds wobble"},
    {"date": "2024-03-20", "instrument": "GLD", "title": "Fed rate signals buoy bullion; gold gains for fourth week"},
    {"date": "2024-08-16", "instrument": "GLD", "title": "Central bank buying underpins steady gain in gold prices"},
    {"date": "2025-04-07", "instrument": "GLD", "title": "Gold retreats from peak as traders lock in profits"},
    {"date": "2025-09-22", "instrument": "GLD", "title": "Bullion rallies as investors seek haven from market swings"},
    {"date": "2026-01-14", "instrument": "GLD", "title": "Gold slides as dollar firms and yields climb"},
    {"date": "2026-06-02", "instrument": "GLD", "title": "Gold edges higher as central banks keep buying bullion"},
    # --- USO ---
    {"date": "2021-06-23", "instrument": "USO", "title": "Oil surges as demand recovery outpaces supply additions"},
    {"date": "2022-03-07", "instrument": "USO", "title": "Crude rockets past highs on supply disruption fears"},
    {"date": "2022-06-14", "instrument": "USO", "title": "Oil prices slump on recession worries and demand outlook"},
    {"date": "2022-12-09", "instrument": "USO", "title": "Energy markets slide as inventories swell"},
    {"date": "2023-07-03", "instrument": "USO", "title": "Saudi output cut sparks rally across crude benchmarks"},
    {"date": "2023-11-30", "instrument": "USO", "title": "Oil falls as OPEC+ hesitates and stockpiles climb"},
    {"date": "2024-04-10", "instrument": "USO", "title": "Geopolitical supply risk lifts crude for a third day"},
    {"date": "2025-01-21", "instrument": "USO", "title": "Oil retreats on softer demand data and stronger dollar"},
    {"date": "2025-05-27", "instrument": "USO", "title": "Crude gains as stockpiles shrink more than expected"},
    {"date": "2025-11-17", "instrument": "USO", "title": "Oil falls as demand outlook weakens and output rises"},
    {"date": "2026-04-01", "instrument": "USO", "title": "Supply cut hopes rally energy futures"},
]

def sample_news_for(
    instrument: str | None = None, start: str | None = None, end: str | None = None
) -> pd.DataFrame:
    """Return sample headlines, optionally filtered by instrument/date range."""
    df = pd.DataFrame(SAMPLE_HEADLINES)
    df["date"] = pd.to_datetime(df["date"])
    if instrument:
        df = df[df["instrument"] == instrument]
    if start:
        df = df[df["date"] >= pd.Timestamp(start)]
    if end:
        df = df[df["date"] <= pd.Timestamp(end)]
    return df.reset_index(drop=True)
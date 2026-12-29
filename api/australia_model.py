import csv
import math
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parents[1] / "australia_a_league_2023_2026.csv"
_ROWS = None
_INDEX = None
ALIASES = {
    "western sydney wanderers": "ws wanderers",
    "western sydney wanderers fc": "ws wanderers",
    "macarthur": "macarthur",
    "central coast": "central coast mariners",
    "newcastle united jets": "newcastle jets",
}

def _norm(s):
    return " ".join(str(s).casefold().replace("fc", "").split())

def _load():
    global _ROWS, _INDEX
    if _ROWS is not None:
        return _ROWS
    rows = []
    with DATA_PATH.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            try:
                hh, ha = [int(x) for x in r["ht_result"].split(":")]
                fh, fa = [int(x) for x in r["ft_result"].split(":")]
                if fh < hh or fa < ha:
                    continue
                rows.append({"date": r["match_date"], "home": r["home_team"].strip(),
                    "away": r["away_team"].strip(), "hh": hh, "ha": ha,
                    "fh": fh, "fa": fa})
            except (KeyError, ValueError, TypeError):
                continue
    if len(rows) < 300:
        raise RuntimeError("Australian A-League history is incomplete.")
    rows.sort(key=lambda x: x["date"])
    _ROWS = rows
    idx = {}
    for r in rows:
        idx.setdefault(_norm(r["home"]), []).append((r["date"], r["fh"], r["fa"], r["hh"], r["ha"], "home"))
        idx.setdefault(_norm(r["away"]), []).append((r["date"], r["fa"], r["fh"], r["ha"], r["hh"], "away"))
    _INDEX = idx
    return rows

def _history(team, before, venue=None):
    _load()
    key = _norm(team)
    key = ALIASES.get(key, key)
    entries = [x for x in _INDEX.get(key, []) if x[0] < before and (venue is None or x[5] == venue)]
    return entries[-10:][::-1]

def _avg(rows, i):
    return sum(x[i] for x in rows) / len(rows) if rows else None

def _blend(overall, venue, i):
    a, b = _avg(overall, i), _avg(venue, i)
    if a is None:
        return b
    if b is None:
        return a
    return 0.4 * a + 0.6 * b

def _pois(lam, cap=10):
    lam = max(0.001, float(lam))
    vals = [math.exp(-lam)]
    for k in range(1, cap + 1):
        vals.append(vals[-1] * lam / k)
    total = sum(vals)
    return [v / total for v in vals]

def _result(h, a):
    return "1" if h > a else ("2" if h < a else "X")

def predict_australia(home_team, away_team, match_date):
    rows = _load()
    hh = _history(home_team, match_date)
    ah = _history(away_team, match_date)
    hv = _history(home_team, match_date, "home")
    av = _history(away_team, match_date, "away")
    if min(len(hh), len(ah)) < 3:
        return {"available": False, "note": "Avstraliya komandası üçün ən azı 3 əvvəlki oyun tapılmadı."}
    # Full-time goal rates; recent overall form blended with venue-specific form.
    hgf, hga = _blend(hh, hv, 1), _blend(hh, hv, 2)
    agf, aga = _blend(ah, av, 1), _blend(ah, av, 2)
    # HT rates use the same recency and venue weighting.
    hhtf, hhta = _blend(hh, hv, 3), _blend(hh, hv, 4)
    ahtf, ahta = _blend(ah, av, 3), _blend(ah, av, 4)
    lfh = sum(r["fh"] for r in rows if r["date"] < match_date) / max(1, sum(1 for r in rows if r["date"] < match_date))
    lfa = sum(r["fa"] for r in rows if r["date"] < match_date) / max(1, sum(1 for r in rows if r["date"] < match_date))
    # Smoothed attack/defence blend shrinks sparse rates toward league scoring levels.
    lam_h = max(0.15, 0.5 * (hgf + aga) * 0.5 + 0.5 * lfh)
    lam_a = max(0.15, 0.5 * (agf + hga) * 0.5 + 0.5 * lfa)
    ht_h = max(0.05, 0.5 * (hhtf + ahta) * 0.5 + 0.5 * (lfh * 0.44))
    ht_a = max(0.05, 0.5 * (ahtf + hhta) * 0.5 + 0.5 * (lfa * 0.44))
    ht_h = min(ht_h, lam_h * 0.9)
    ht_a = min(ht_a, lam_a * 0.9)
    second_h, second_a = max(0.05, lam_h - ht_h), max(0.05, lam_a - ht_a)
    ph, pa = _pois(ht_h), _pois(ht_a)
    p2h, p2a = _pois(second_h), _pois(second_a)
    combos = [f"{x}/{y}" for x in ("1", "X", "2") for y in ("1", "X", "2")]
    joint = {k: 0.0 for k in combos}
    ht_m = {"1": 0.0, "X": 0.0, "2": 0.0}
    ft_m = {"1": 0.0, "X": 0.0, "2": 0.0}
    score = [[0.0 for _ in range(11)] for __ in range(11)]
    for h in range(11):
        for a in range(11):
            pht = ph[h] * pa[a]
            htres = _result(h, a)
            ht_m[htres] += pht
            for sh in range(11):
                for sa in range(11):
                    p = pht * p2h[sh] * p2a[sa]
                    ftres = _result(h + sh, a + sa)
                    joint[htres + "/" + ftres] += p
                    ft_m[ftres] += p
    total = sum(joint.values())
    joint = {k: v / total for k, v in joint.items()}
    best = max(joint, key=joint.get)
    reversal = {"1/2": joint["1/2"], "2/1": joint["2/1"]}
    ht_goal_prob = 1 - math.exp(-(ht_h + ht_a))
    # Independent Poisson FT goal-market estimates.
    over = {}
    for line in (1.5, 2.5, 3.5):
        p = sum(_pois(lam_h + lam_a)[int(line) + 1:])
        over[str(line)] = min(0.99, max(0.01, p))
    btts = (1 - math.exp(-lam_h)) * (1 - math.exp(-lam_a))
    home_hist = {"last5_ht_scored": _avg(hh[:5],3), "last5_ht_conceded": _avg(hh[:5],4),
        "last20_ht_scored": _avg(hh,3), "last20_ht_conceded": _avg(hh,4),
        "home_venue_ht_scored": _avg(hv,3) or 0.0, "home_venue_ht_conceded": _avg(hv,4) or 0.0}
    away_hist = {"last5_ht_scored": _avg(ah[:5],3), "last5_ht_conceded": _avg(ah[:5],4),
        "last20_ht_scored": _avg(ah,3), "last20_ht_conceded": _avg(ah,4),
        "away_venue_ht_scored": _avg(av,3) or 0.0, "away_venue_ht_conceded": _avg(av,4) or 0.0}
    return {
        "available": True, "home_history": home_hist, "away_history": away_hist,
        "matched_home": home_team, "matched_away": away_team,
        "history_counts": {"home_all":len(hh),"away_all":len(ah),"home_venue":len(hv),"away_venue":len(av)},
        "history_warning": min(len(hh),len(ah)) < 5 or min(len(hv),len(av)) < 2,
        "one_x_two": ft_m,
        "htft": {"probabilities":joint,"best":best,"reversal_best":max(reversal,key=reversal.get),
            "reversal_total":sum(reversal.values()),"reversal_probabilities":reversal,
            "ht_marginal":ht_m,"ft_marginal":ft_m,"home_sample":len(hh),"away_sample":len(ah),
            "home_venue_sample":len(hv),"away_venue_sample":len(av),
            "note":"Eksperimental Avstraliya A-League Poisson-statistik modeli; W8/W7 deyil. 2025/26 testində nəticələr hələ tam kalibrasiya olunmayıb."},
        "ht_goal": {"available":True,"probability_any_goal":ht_goal_prob,
            "expected_home_ht_goals":ht_h,"expected_away_ht_goals":ht_a},
        "ft_goals": {"available":True,"over_1_5":over["1.5"],"under_1_5":1-over["1.5"],
            "over_2_5":over["2.5"],"under_2_5":1-over["2.5"],
            "over_3_5":over["3.5"],"under_3_5":1-over["3.5"],
            "btts_yes":btts,"btts_no":1-btts,"home_to_score":1-math.exp(-lam_h),
            "home_no_goal":math.exp(-lam_h),"away_to_score":1-math.exp(-lam_a),
            "away_no_goal":math.exp(-lam_a),"expected_home_goals":lam_h,
            "expected_away_goals":lam_a,"expected_total_goals":lam_h+lam_a,
            "home_sample":len(hh),"away_sample":len(ah),"home_venue_sample":len(hv),"away_venue_sample":len(av)}
    }

import math

from api.predict import load_matches


LABELS = ("1", "X", "2")
COMBOS = tuple(f"{ht}/{ft}" for ht in LABELS for ft in LABELS)


def _outcome(a, b, role):
    if a == b:
        return "X"
    won = a > b
    if role == "home":
        return "1" if won else "2"
    return "2" if won else "1"


def _team_distribution(team, before_date, role, venue, limit=20):
    rows = []
    target = team.strip().casefold()
    for match in load_matches():
        if match.get("match_date", "") >= before_date:
            continue
        home = match.get("home_team", "").strip().casefold()
        away = match.get("away_team", "").strip().casefold()
        is_home, is_away = home == target, away == target
        if not (is_home or is_away):
            continue
        if venue == "home" and not is_home:
            continue
        if venue == "away" and not is_away:
            continue
        try:
            hh, ha = float(match["ht_home"]), float(match["ht_away"])
            fh, fa = float(match["ft_home"]), float(match["ft_away"])
        except (KeyError, TypeError, ValueError):
            continue
        if is_home:
            ht = _outcome(hh, ha, role)
            ft = _outcome(fh, fa, role)
        else:
            ht = _outcome(ha, hh, role)
            ft = _outcome(fa, fh, role)
        rows.append((match.get("match_date", ""), ht + "/" + ft))
    rows.sort(key=lambda x: x[0], reverse=True)
    return rows[:limit]


def _distribution(team, before_date, role, venue):
    all_rows = _team_distribution(team, before_date, role, None, 20)
    venue_rows = _team_distribution(team, before_date, role, venue, 20)
    weights = {combo: 0.7 for combo in COMBOS}
    for rows, factor in ((all_rows, 0.65), (venue_rows, 1.35)):
        for index, (match_date, combo) in enumerate(rows):
            # Newer matches receive more weight; venue matches are emphasized.
            recency = 1.0 / (1.0 + index / 12.0)
            weights[combo] += factor * recency
    total = sum(weights.values())
    return ({key: weights[key] / total for key in COMBOS},
            len(all_rows), len(venue_rows))


def predict_htft(home_team, away_team, match_date):
    home_p, home_n, home_venue_n = _distribution(
        home_team, match_date, "home", "home"
    )
    away_p, away_n, away_venue_n = _distribution(
        away_team, match_date, "away", "away"
    )
    # Arithmetic pooling preserves comeback patterns that appear in either
    # team's history. A geometric intersection suppresses 2/1 and 1/2 when
    # only one side has enough examples of those transitions.
    combined = {
        key: 0.5 * home_p[key] + 0.5 * away_p[key] for key in COMBOS
    }
    total = sum(combined.values())
    combined = {key: round(value / total, 6) for key, value in combined.items()}
    best = max(combined, key=combined.get)
    note = None
    if min(home_n, away_n) < 10 or min(home_venue_n, away_venue_n) < 5:
        note = "Tarixçə məhduddur; HT/FT ehtimalı aşağı etibarlılıqla qiymətləndirilməlidir."
    return {
        "probabilities": combined,
        "best": best,
        "home_sample": home_n,
        "home_venue_sample": home_venue_n,
        "away_sample": away_n,
        "away_venue_sample": away_venue_n,
        "note": note,
        "method": "weighted_historical_htft"
    }

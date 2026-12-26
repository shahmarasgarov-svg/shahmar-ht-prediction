import math
from functools import lru_cache

from api.predict import load_matches

LABELS = ("1", "X", "2")
COMBOS = tuple(f"{ht}/{ft}" for ht in LABELS for ft in LABELS)


def _result(home_goals, away_goals):
    if home_goals > away_goals:
        return "1"
    if home_goals < away_goals:
        return "2"
    return "X"


def _poisson_probs(rate, maximum=7):
    rate = max(0.05, min(float(rate), 4.0))
    values = [math.exp(-rate)]
    for goals in range(1, maximum + 1):
        values.append(values[-1] * rate / goals)
    tail = max(0.0, 1.0 - sum(values))
    values[-1] += tail
    return values


def _team_profile(team, before_date, venue, matches):
    target = team.strip().casefold()
    rows = []
    for match in matches:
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
            ht_h, ht_a = float(match["ht_home"]), float(match["ht_away"])
            ft_h, ft_a = float(match["ft_home"]), float(match["ft_away"])
        except (KeyError, TypeError, ValueError):
            continue
        if is_home:
            rows.append((ht_h, ht_a, max(0.0, ft_h-ht_h), max(0.0, ft_a-ht_a)))
        else:
            rows.append((ht_a, ht_h, max(0.0, ft_a-ht_a), max(0.0, ft_h-ht_h)))
    return rows[-20:]


def _rates(rows, league_prior):
    if not rows:
        return league_prior, 0
    # Empirical Bayes shrinkage avoids extreme rates for teams with little history.
    n = len(rows)
    prior_n = 6.0
    cols = list(zip(*rows))
    rates = []
    for idx, prior in enumerate(league_prior):
        observed = sum(cols[idx]) / n
        rates.append((observed*n + prior*prior_n) / (n+prior_n))
    return tuple(rates), n


def _league_priors(matches, before_date):
    total_ht = 0.0
    total_second = 0.0
    count = 0
    for match in matches:
        if match.get("match_date", "") >= before_date:
            continue
        try:
            hh, ha = float(match["ht_home"]), float(match["ht_away"])
            fh, fa = float(match["ft_home"]), float(match["ft_away"])
        except (KeyError, TypeError, ValueError):
            continue
        total_ht += hh + ha
        total_second += max(0.0, fh-hh) + max(0.0, fa-ha)
        count += 1
    if not count:
        return (0.60, 0.60, 0.70, 0.70)
    # Team-centric prior: each match contributes two team observations.
    ht_rate = max(0.05, total_ht / (2.0*count))
    second_rate = max(0.05, total_second / (2.0*count))
    return (ht_rate, ht_rate, second_rate, second_rate)


def predict_htft(home_team, away_team, match_date):
    matches = load_matches()
    prior = _league_priors(matches, match_date)
    home_all, home_n = _rates(_team_profile(home_team, match_date, None, matches), prior)
    away_all, away_n = _rates(_team_profile(away_team, match_date, None, matches), prior)
    home_venue, home_vn = _rates(_team_profile(home_team, match_date, "home", matches), prior)
    away_venue, away_vn = _rates(_team_profile(away_team, match_date, "away", matches), prior)

    # Blend overall and venue-specific attack/defence rates.
    def blend(all_rate, venue_rate):
        return tuple(0.4*a + 0.6*v for a, v in zip(all_rate, venue_rate))

    hr = blend(home_all, home_venue)
    ar = blend(away_all, away_venue)
    # Independent scoring intensities for each half; attack meets opponent defence.
    lambdas = (
        max(0.05, (hr[0] + ar[1]) / 2.0),
        max(0.05, (ar[0] + hr[1]) / 2.0),
        max(0.05, (hr[2] + ar[3]) / 2.0),
        max(0.05, (ar[2] + hr[3]) / 2.0),
    )
    distributions = [_poisson_probs(x) for x in lambdas]
    probabilities = {combo: 0.0 for combo in COMBOS}
    # Enumerate first-half and second-half scorelines, then aggregate into HT/FT.
    for hh, ph in enumerate(distributions[0]):
        for ha, pa in enumerate(distributions[1]):
            ht = _result(hh, ha)
            for sh, psh in enumerate(distributions[2]):
                for sa, psa in enumerate(distributions[3]):
                    ft = _result(hh+sh, ha+sa)
                    probabilities[f"{ht}/{ft}"] += ph*pa*psh*psa

    total = sum(probabilities.values())
    probabilities = {key: round(value/total, 6) for key, value in probabilities.items()}
    best = max(probabilities, key=probabilities.get)
    note = None
    if min(home_n, away_n) < 5 or min(home_vn, away_vn) < 2:
        note = "Tarixçə məhduddur; HT/FT ehtimalı aşağı etibarlılıqla qiymətləndirilməlidir."
    return {
        "probabilities": probabilities,
        "reversal_probabilities": {"1/2": probabilities["1/2"], "2/1": probabilities["2/1"]},
        "reversal_best": max(("1/2", "2/1"), key=lambda key: probabilities[key]),
        "best": best,
        "home_sample": home_n,
        "home_venue_sample": home_vn,
        "away_sample": away_n,
        "away_venue_sample": away_vn,
        "goal_rates": {
            "home_ht": round(lambdas[0], 3), "away_ht": round(lambdas[1], 3),
            "home_second_half": round(lambdas[2], 3), "away_second_half": round(lambdas[3], 3)
        },
        "note": note,
        "method": "poisson_half_by_half_score_simulation"
    }

# Chronological Poisson evaluation is maintained in train/evaluate_poisson_htft.py.

# Factorized team-transition evaluation added for the reversal outcome audit.

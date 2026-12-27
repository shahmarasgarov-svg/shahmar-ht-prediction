from api.predict import load_matches

RESULTS = ("1", "X", "2")
COMBOS = tuple(f"{ht}/{ft}" for ht in RESULTS for ft in RESULTS)
# Cached historical index keeps multi-fixture analysis from rescanning the CSV.
_HISTORY_CACHE = None
_GLOBAL_PRIOR_CACHE = {}

def _history_index():
    global _HISTORY_CACHE
    if _HISTORY_CACHE is not None:
        return _HISTORY_CACHE
    index = {}
    for match in load_matches():
        date = match.get("match_date", "")
        try:
            hh, ha = float(match["ht_home"]), float(match["ht_away"])
            fh, fa = float(match["ft_home"]), float(match["ft_away"])
        except (KeyError, TypeError, ValueError):
            continue
        home = match.get("home_team", "").strip().casefold()
        away = match.get("away_team", "").strip().casefold()
        if home:
            index.setdefault(home, []).append((date, _result(hh, ha) + "/" + _result(fh, fa), "home"))
        if away:
            index.setdefault(away, []).append((date, _result(ha, hh) + "/" + _result(fa, fh), "away"))
    for rows in index.values():
        rows.sort(key=lambda row: row[0], reverse=True)
    _HISTORY_CACHE = index
    return index


def _result(a, b):
    if a > b:
        return "1"
    if a < b:
        return "2"
    return "X"


def _inverse(result):
    return "2" if result == "1" else ("1" if result == "2" else "X")


def _global_joint_prior(before_date):
    cached = _GLOBAL_PRIOR_CACHE.get(before_date)
    if cached is not None:
        return cached
    counts = {combo: 1.0 for combo in COMBOS}
    for match in load_matches():
        day = str(match.get("match_date", ""))
        if not day or day >= before_date:
            continue
        try:
            ht = _result(float(match["ht_home"]), float(match["ht_away"]))
            ft = _result(float(match["ft_home"]), float(match["ft_away"]))
        except (KeyError, TypeError, ValueError):
            continue
        counts[f"{ht}/{ft}"] += 1.0
    total = sum(counts.values())
    prior = {combo: counts[combo] / total for combo in COMBOS}
    _GLOBAL_PRIOR_CACHE[before_date] = prior
    return prior


def _team_rows(team, before_date, venue, limit=20):
    target = team.strip().casefold()
    indexed = _history_index().get(target, ())
    rows = []
    for date, combo, match_venue in indexed:
        if date >= before_date:
            continue
        if venue is not None and match_venue != venue:
            continue
        rows.append((date, combo))
        if len(rows) >= limit:
            break
    return rows


def _profile(rows, smoothing=1.2, decay=12.0):
    # Smooth both the HT result and FT transition conditional on HT.
    ht_counts = {result: smoothing for result in RESULTS}
    transition_counts = {
        ht: {ft: smoothing for ft in RESULTS} for ht in RESULTS
    }
    for index, (_, combo) in enumerate(rows):
        ht, ft = combo.split("/")
        weight = 1.0 / (1.0 + index / decay)
        ht_counts[ht] += weight
        transition_counts[ht][ft] += weight
    total = sum(ht_counts.values())
    ht_prob = {result: ht_counts[result] / total for result in RESULTS}
    conditional = {}
    for ht in RESULTS:
        subtotal = sum(transition_counts[ht].values())
        conditional[ht] = {
            ft: transition_counts[ht][ft] / subtotal for ft in RESULTS
        }
    return ht_prob, conditional


def _team_profile(team, before_date, role, venue, history_limit=20, venue_limit=20, smoothing=1.2, decay=12.0, all_weight=0.4):
    all_rows = _team_rows(team, before_date, None, history_limit)
    venue_rows = _team_rows(team, before_date, venue, venue_limit)
    all_ht, all_cond = _profile(all_rows, smoothing, decay)
    venue_ht, venue_cond = _profile(venue_rows, smoothing, decay)
    ht_prob = {
        result: all_weight * all_ht[result] + (1.0 - all_weight) * venue_ht[result]
        for result in RESULTS
    }
    conditional = {
        ht: {
            ft: all_weight * all_cond[ht][ft] + (1.0 - all_weight) * venue_cond[ht][ft]
            for ft in RESULTS
        }
        for ht in RESULTS
    }
    return ht_prob, conditional, len(all_rows), len(venue_rows)


def predict_ht_goal(home_team, away_team, match_date, limit=10):
    """Estimate probability of at least one first-half goal from strictly prior team results."""
    rows_by_team = {}
    for match in load_matches():
        day = str(match.get("match_date", ""))
        if not day or day >= match_date:
            continue
        try:
            hh, ha = float(match["ht_home"]), float(match["ht_away"])
        except (KeyError, TypeError, ValueError):
            continue
        hn = match.get("home_team", "").strip().casefold()
        an = match.get("away_team", "").strip().casefold()
        if hn:
            rows_by_team.setdefault(hn, []).append((day, hh, ha, "home"))
        if an:
            rows_by_team.setdefault(an, []).append((day, ha, hh, "away"))

    def sample(team, venue):
        rows = rows_by_team.get(team.strip().casefold(), [])
        all_rows = sorted(rows, key=lambda x: x[0], reverse=True)[:limit]
        venue_rows = [x for x in rows if x[3] == venue]
        venue_rows = sorted(venue_rows, key=lambda x: x[0], reverse=True)[:limit]
        return all_rows, venue_rows

    home_all, home_venue = sample(home_team, "home")
    away_all, away_venue = sample(away_team, "away")
    if not home_all or not away_all:
        return {"available": False, "note": "İlk hissə qol statistikası üçün kifayət qədər tarixi oyun yoxdur."}

    def weighted_avg(rows, idx):
        if not rows:
            return None
        weights = [1.0 / (1.0 + i / 6.0) for i in range(len(rows))]
        return sum(row[idx] * weight for row, weight in zip(rows, weights)) / sum(weights)

    def blended(team_rows, venue_rows, idx):
        a = weighted_avg(team_rows, idx)
        v = weighted_avg(venue_rows, idx)
        return a if v is None else 0.4 * a + 0.6 * v

    home_attack = blended(home_all, home_venue, 1)
    home_defence = blended(home_all, home_venue, 2)
    away_attack = blended(away_all, away_venue, 1)
    away_defence = blended(away_all, away_venue, 2)
    home_lambda = max(0.03, (home_attack + away_defence) / 2.0)
    away_lambda = max(0.03, (away_attack + home_defence) / 2.0)
    total_lambda = home_lambda + away_lambda
    any_goal = 1.0 - __import__("math").exp(-total_lambda)
    home_goal = 1.0 - __import__("math").exp(-home_lambda)
    away_goal = 1.0 - __import__("math").exp(-away_lambda)
    return {
        "available": True,
        "probability_any_goal": round(min(0.99, max(0.01, any_goal)), 4),
        "probability_home_goal": round(min(0.99, max(0.01, home_goal)), 4),
        "probability_away_goal": round(min(0.99, max(0.01, away_goal)), 4),
        "expected_home_ht_goals": round(home_lambda, 3),
        "expected_away_ht_goals": round(away_lambda, 3),
        "home_sample": len(home_all), "home_venue_sample": len(home_venue),
        "away_sample": len(away_all), "away_venue_sample": len(away_venue),
        "method": "weighted_recent_ht_goals_poisson"
    }



def predict_ft_goals(home_team, away_team, match_date, limit=10):
    """Estimate full-time goal markets from strictly prior team results using Poisson rates."""
    rows_by_team = {}
    for match in load_matches():
        day = str(match.get("match_date", ""))
        if not day or day >= match_date:
            continue
        try:
            fh, fa = float(match["ft_home"]), float(match["ft_away"])
        except (KeyError, TypeError, ValueError):
            continue
        hn = match.get("home_team", "").strip().casefold()
        an = match.get("away_team", "").strip().casefold()
        if hn:
            rows_by_team.setdefault(hn, []).append((day, fh, fa, "home"))
        if an:
            rows_by_team.setdefault(an, []).append((day, fa, fh, "away"))

    def sample(team, venue):
        rows = rows_by_team.get(team.strip().casefold(), [])
        all_rows = sorted(rows, key=lambda x: x[0], reverse=True)[:limit]
        venue_rows = sorted((x for x in rows if x[3] == venue), key=lambda x: x[0], reverse=True)[:limit]
        return all_rows, venue_rows

    home_all, home_venue = sample(home_team, "home")
    away_all, away_venue = sample(away_team, "away")
    if not home_all or not away_all:
        return {"available": False, "note": "Yekun qol bazarı üçün kifayət qədər tarixi oyun yoxdur."}

    def weighted_avg(rows, idx):
        weights = [1.0 / (1.0 + i / 6.0) for i in range(len(rows))]
        return sum(row[idx] * weight for row, weight in zip(rows, weights)) / sum(weights)

    def blended(all_rows, venue_rows, idx):
        overall = weighted_avg(all_rows, idx)
        venue_value = weighted_avg(venue_rows, idx) if venue_rows else None
        return overall if venue_value is None else 0.4 * overall + 0.6 * venue_value

    home_attack = blended(home_all, home_venue, 1)
    home_defence = blended(home_all, home_venue, 2)
    away_attack = blended(away_all, away_venue, 1)
    away_defence = blended(away_all, away_venue, 2)
    home_lambda = max(0.03, (home_attack + away_defence) / 2.0)
    away_lambda = max(0.03, (away_attack + home_defence) / 2.0)
    total_lambda = home_lambda + away_lambda

    import math
    p0 = math.exp(-total_lambda)
    p1 = p0 * total_lambda
    p2 = p1 * total_lambda / 2.0
    p3 = p2 * total_lambda / 3.0
    over15 = 1.0 - (p0 + p1)
    over25 = 1.0 - (p0 + p1 + p2)
    over35 = 1.0 - (p0 + p1 + p2 + p3)
    home_scores = 1.0 - math.exp(-home_lambda)
    away_scores = 1.0 - math.exp(-away_lambda)
    btts = home_scores * away_scores
    clamp = lambda p: round(min(0.99, max(0.01, p)), 4)
    return {
        "available": True,
        "expected_home_goals": round(home_lambda, 3),
        "expected_away_goals": round(away_lambda, 3),
        "expected_total_goals": round(total_lambda, 3),
        "over_1_5": clamp(over15), "under_1_5": clamp(1.0 - over15),
        "over_2_5": clamp(over25), "under_2_5": clamp(1.0 - over25),
        "over_3_5": clamp(over35), "under_3_5": clamp(1.0 - over35),
        "btts_yes": clamp(btts), "btts_no": clamp(1.0 - btts),
        "home_to_score": clamp(home_scores), "home_no_goal": clamp(1.0 - home_scores),
        "away_to_score": clamp(away_scores), "away_no_goal": clamp(1.0 - away_scores),
        "home_sample": len(home_all), "home_venue_sample": len(home_venue),
        "away_sample": len(away_all), "away_venue_sample": len(away_venue),
        "method": "weighted_recent_ft_goals_poisson_independent"
    }


def predict_htft(home_team, away_team, match_date, ft_probabilities=None, history_limit=20, venue_limit=20, smoothing=1.2, decay=12.0, all_weight=0.4, global_weight=0.0):
    home = _team_profile(home_team, match_date, "home", "home", history_limit, venue_limit, smoothing, decay, all_weight)
    away = _team_profile(away_team, match_date, "away", "away", history_limit, venue_limit, smoothing, decay, all_weight)
    raw_ht = {
        ht: (home[0][ht] * away[0][_inverse(ht)]) ** 0.5
        for ht in RESULTS
    }
    ht_total = sum(raw_ht.values())
    ht_prob = {ht: raw_ht[ht] / ht_total for ht in RESULTS}

    probabilities = {combo: 0.0 for combo in COMBOS}
    for ht in RESULTS:
        raw_ft = {
            ft: (
                home[1][ht][ft]
                * away[1][_inverse(ht)][_inverse(ft)]
            ) ** 0.5
            for ft in RESULTS
        }
        ft_total = sum(raw_ft.values())
        for ft in RESULTS:
            probabilities[f"{ht}/{ft}"] = (
                ht_prob[ht] * raw_ft[ft] / ft_total
            )

    total = sum(probabilities.values())
    probabilities = {combo: value / total for combo, value in probabilities.items()}

    # Team histories are sparse for rare transitions. Blend with the strictly
    # pre-match league-wide HT/FT joint prior, then recalibrate the marginals.
    global_weight = min(0.60, max(0.0, float(global_weight)))
    if global_weight:
        prior = _global_joint_prior(match_date)
        probabilities = {
            combo: (1.0 - global_weight) * probabilities[combo] + global_weight * prior[combo]
            for combo in COMBOS
        }
        total = sum(probabilities.values())
        probabilities = {combo: value / total for combo, value in probabilities.items()}

    # Optional W8 full-time probabilities constrain the FT marginal while
    # preserving team-specific HT-to-FT transition relationships.
    if ft_probabilities:
        target_ft = {
            result: max(0.001, float(ft_probabilities.get(result, 0.0)))
            for result in RESULTS
        }
        target_total = sum(target_ft.values())
        target_ft = {result: target_ft[result] / target_total for result in RESULTS}
        for _ in range(40):
            for ht in RESULTS:
                row_total = sum(probabilities[f"{ht}/{ft}"] for ft in RESULTS)
                scale = ht_prob[ht] / max(row_total, 1e-12)
                for ft in RESULTS:
                    probabilities[f"{ht}/{ft}"] *= scale
            for ft in RESULTS:
                col_total = sum(probabilities[f"{ht}/{ft}"] for ht in RESULTS)
                scale = target_ft[ft] / max(col_total, 1e-12)
                for ht in RESULTS:
                    probabilities[f"{ht}/{ft}"] *= scale

    total = sum(probabilities.values())
    probabilities = {combo: round(value / total, 6) for combo, value in probabilities.items()}
    best = max(probabilities, key=probabilities.get)
    reversal_probabilities = {
        "1/2": probabilities["1/2"],
        "2/1": probabilities["2/1"]
    }
    reversal_best = max(
        ("1/2", "2/1"),
        key=lambda combo: reversal_probabilities[combo]
    )
    # Marginal probabilities make the two stages independently readable.
    ht_marginal = {
        ht: round(sum(probabilities[f"{ht}/{ft}"] for ft in RESULTS), 6)
        for ht in RESULTS
    }
    ft_marginal = {
        ft: round(sum(probabilities[f"{ht}/{ft}"] for ht in RESULTS), 6)
        for ft in RESULTS
    }
    reversal_total = round(
        probabilities["1/2"] + probabilities["2/1"], 6
    )
    note = None
    if min(home[2], away[2]) < 10 or min(home[3], away[3]) < 5:
        note = "Tarixçə məhduddur; HT/FT ehtimalı aşağı etibarlılıqla qiymətləndirilməlidir."
    return {
        "probabilities": probabilities,
        "reversal_probabilities": reversal_probabilities,
        "reversal_best": reversal_best,
        "reversal_total": reversal_total,
        "ht_marginal": ht_marginal,
        "ft_marginal": ft_marginal,
        "best": best,
        "home_sample": home[2],
        "home_venue_sample": home[3],
        "away_sample": away[2],
        "away_venue_sample": away[3],
        "note": note,
        "method": "team_ht_transition_plus_w8_ft" if ft_probabilities else "factorized_team_ht_transition",
        "history_limit": history_limit,
        "venue_limit": venue_limit,
        "smoothing": smoothing,
        "decay": decay,
        "all_weight": all_weight,
        "global_weight": global_weight
    }

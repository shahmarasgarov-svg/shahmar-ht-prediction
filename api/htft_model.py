from api.predict import load_matches

_TEAM_HISTORY_INDEX = None


def _build_team_history_index():
    global _TEAM_HISTORY_INDEX
    if _TEAM_HISTORY_INDEX is not None:
        return _TEAM_HISTORY_INDEX
    index = {}
    for match in load_matches():
        try:
            hh, ha = float(match['ht_home']), float(match['ht_away'])
            fh, fa = float(match['ft_home']), float(match['ft_away'])
        except (KeyError, TypeError, ValueError):
            continue
        date = match.get('match_date', '')
        home = match.get('home_team', '').strip().casefold()
        away = match.get('away_team', '').strip().casefold()
        if home:
            index.setdefault(home, []).append((date, _result(hh, ha) + '/' + _result(fh, fa), 'home'))
        if away:
            index.setdefault(away, []).append((date, _result(ha, hh) + '/' + _result(fa, fh), 'away'))
    for rows in index.values():
        rows.sort(key=lambda row: row[0], reverse=True)
    _TEAM_HISTORY_INDEX = index
    return index

RESULTS = ("1", "X", "2")
COMBOS = tuple(f"{ht}/{ft}" for ht in RESULTS for ft in RESULTS)
# Cached historical index keeps multi-fixture analysis from rescanning the CSV.
_HISTORY_CACHE = None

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


def _team_rows(team, before_date, venue, limit=20):
    target = team.strip().casefold()
    indexed = _build_team_history_index().get(target, ())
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


def _profile(rows):
    # Smooth both the HT result and FT transition conditional on HT.
    ht_counts = {result: 1.2 for result in RESULTS}
    transition_counts = {
        ht: {ft: 1.2 for ft in RESULTS} for ht in RESULTS
    }
    for index, (_, combo) in enumerate(rows):
        ht, ft = combo.split("/")
        weight = 1.0 / (1.0 + index / 12.0)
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


def _team_profile(team, before_date, role, venue):
    all_rows = _team_rows(team, before_date, None, 20)
    venue_rows = _team_rows(team, before_date, venue, 20)
    all_ht, all_cond = _profile(all_rows)
    venue_ht, venue_cond = _profile(venue_rows)
    ht_prob = {
        result: 0.4 * all_ht[result] + 0.6 * venue_ht[result]
        for result in RESULTS
    }
    conditional = {
        ht: {
            ft: 0.4 * all_cond[ht][ft] + 0.6 * venue_cond[ht][ft]
            for ft in RESULTS
        }
        for ht in RESULTS
    }
    return ht_prob, conditional, len(all_rows), len(venue_rows)


def predict_htft(home_team, away_team, match_date, ft_probabilities=None):
    home = _team_profile(home_team, match_date, "home", "home")
    away = _team_profile(away_team, match_date, "away", "away")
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
        "method": "team_ht_transition_plus_w8_ft" if ft_probabilities else "factorized_team_ht_transition"
    }

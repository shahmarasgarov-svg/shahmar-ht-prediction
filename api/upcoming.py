import json
import urllib.request
import urllib.error
import unicodedata
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.server import BaseHTTPRequestHandler

from api.predict import (
    load_matches, build_features, validate_features,
    load_model, probabilities, W8_PATH, W7_PATH
)
from api.htft_model import predict_htft, predict_ht_goal, predict_ft_goals
from api.australia_model import predict_australia

BAKU = ZoneInfo("Asia/Baku")
SUPPORTED_MODEL_LEAGUES = {"premier", "spain1", "italy1", "germany1", "france1"}
_UPCOMING_RESPONSE_CACHE = None
_UPCOMING_RESPONSE_CACHE_AT = 0.0
_UPCOMING_CACHE_TTL_SECONDS = 120
LEAGUE_MAP = {
    "eng.1": ("premier", "İngiltərə", "Premier League"),
    "esp.1": ("spain1", "İspaniya", "La Liga"),
    "ita.1": ("italy1", "İtaliya", "Serie A"),
    "ger.1": ("germany1", "Almaniya", "Bundesliga"),
    "fra.1": ("france1", "Fransa", "Ligue 1"),
    "ned.1": ("netherlands1", "Niderland", "Eredivisie"),
    "por.1": ("portugal1", "Portuqaliya", "Primeira Liga"),
    "tur.1": ("turkey1", "Türkiyə — Süper Lig", "Süper Lig"),
    "sco.1": ("scotland1", "Şotlandiya", "Premiership"),
    "bel.1": ("belgium1", "Belçika", "Pro League"),
    "usa.1": ("usa1", "ABŞ", "MLS"),
    "mex.1": ("mexico1", "Meksika", "Liga MX"),
    "bra.1": ("brazil1", "Braziliya", "Serie A"),
    "arg.1": ("argentina1", "Argentina", "Primera División"),
    "aus.1": ("australia1", "Avstraliya", "A-League Men"),
    "uefa.champions": ("ucl", "Avropa", "UEFA Champions League"),
    "uefa.europa": ("uel", "Avropa", "UEFA Europa League"),
    "uefa.europa.conf": ("uecl", "Avropa", "UEFA Conference League"),
}

def norm(value):
    value = unicodedata.normalize("NFKD", str(value).casefold().replace("&", " and "))
    value = "".join(ch for ch in value if not unicodedata.combining(ch))
    return "".join(ch for ch in value if ch.isalnum())

TEAM_ALIASES = {
    "leeds united": "Leeds",
    "nottingham forest": "Nottingham",
    "manchester united": "Manchester Utd",
    "newcastle united": "Newcastle",
    "tottenham hotspur": "Tottenham",
    "west ham united": "West Ham",
    "wolverhampton wanderers": "Wolves",
    "brighton and hove albion": "Brighton",
    "sheffield united": "Sheffield Utd",
    "sheffield wednesday": "Sheffield Wed",
    "luton town": "Luton",
    "ipswich town": "Ipswich",
    "leicester city": "Leicester",
    "norwich city": "Norwich",
    "coventry city": "Coventry",
    "queens park rangers": "QPR",
    "stoke city": "Stoke",
    "swansea city": "Swansea",
    "cardiff city": "Cardiff",
    "west bromwich albion": "West Brom",
    "manchester city": "Manchester City",
    "aston villa": "Aston Villa",
    "afc bournemouth": "Bournemouth",
    "hull city": "Hull",
    "brighton & hove albion": "Brighton",
    "athletic bilbao": "Ath Bilbao",
    "athletic club": "Ath Bilbao",
    "atletico madrid": "Atl. Madrid",
    "real betis": "Betis",
    "borussia dortmund": "Dortmund",
    "borussia monchengladbach": "B. Monchengladbach",
    "paris saint germain": "PSG",
    "paris saint-germain": "PSG",
    "olympique marseille": "Marseille",
    "olympique lyonnais": "Lyon",
    "stade rennais": "Rennes",
    "internazionale": "Inter",
    "como 1907": "Como",
    "ac monza": "Monza",
    "hellas verona": "Verona",
    "deportivo alaves": "Alaves",
    "rc celta": "Celta Vigo",
    "real valladolid": "Valladolid",
    "angers sco": "Angers",
    "aj auxerre": "Auxerre",
    "as monaco": "Monaco",
    "toulouse fc": "Toulouse",
    "stade brestois 29": "Brest",
    "ogc nice": "Nice",
    "le havre ac": "Le Havre",
    "fc koln": "FC Koln",
    "1 fc koln": "FC Koln",
    "west bromwich": "West Brom",
    "wolverhampton": "Wolves",
    "man utd": "Manchester Utd",
    "spurs": "Tottenham",
    "newcastle utd": "Newcastle",
    "leicester": "Leicester",
    "ipswich": "Ipswich",
    "coventry": "Coventry",
    # Scotland: ESPN uses the full registered name while historical feeds
    # commonly use the short club name. Applied only when present in dataset.
    "heart of midlothian": "Hearts",
    "hearts": "Hearts",
    "hibernian fc": "Hibernian",
    "hibs": "Hibernian"
}

def get_team_index():
    teams = set()
    for row in load_matches():
        teams.add(row.get("home_team", "").strip())
        teams.add(row.get("away_team", "").strip())
    index = {norm(name): name for name in teams if name}
    for source_name, dataset_name in TEAM_ALIASES.items():
        if dataset_name in teams:
            index[norm(source_name)] = dataset_name
    return index

def fetch_league(item):
    slug, (league_code, country_name, league_name), start, end = item
    url = (
        "https://site.api.espn.com/apis/site/v2/sports/soccer/"
        + slug + "/scoreboard?dates=" + start + "-" + end + "&limit=300"
    )
    def request_json(target):
        req = urllib.request.Request(target, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=7) as response:
            return json.loads(response.read().decode("utf-8"))

    try:
        data = request_json(url)
        events = data.get("events", [])
        if not events:
            raise urllib.error.HTTPError(url, 400, "Empty date-range response", None, None)
    except urllib.error.HTTPError:
        # Some ESPN league feeds reject date ranges; retry one date at a time.
        events = []
        days = []
        cursor = datetime.strptime(start, "%Y%m%d").date()
        last = datetime.strptime(end, "%Y%m%d").date()
        while cursor <= last:
            day = cursor.strftime("%Y%m%d")
            days.append(
                "https://site.api.espn.com/apis/site/v2/sports/soccer/"
                + slug + "/scoreboard?dates=" + day + "&limit=300"
            )
            cursor += timedelta(days=1)
        with ThreadPoolExecutor(max_workers=8) as daily_pool:
            daily_jobs = [daily_pool.submit(request_json, target) for target in days]
            for daily_job in as_completed(daily_jobs):
                try:
                    events.extend(daily_job.result().get("events", []))
                except Exception:
                    pass

    output = []
    seen = set()
    for event in events:
        event_id = str(event.get("id") or "")
        if event_id and event_id in seen:
            continue
        if event_id:
            seen.add(event_id)
        competitions = event.get("competitions") or []
        if not competitions:
            continue
        comp = competitions[0]
        status = (comp.get("status") or event.get("status") or {}).get("type", {})
        if status.get("state") != "pre":
            continue
        competitors = comp.get("competitors") or []
        home = next((x for x in competitors if x.get("homeAway") == "home"), None)
        away = next((x for x in competitors if x.get("homeAway") == "away"), None)
        if not home or not away:
            continue
        home_name = (home.get("team") or {}).get("displayName") or (home.get("team") or {}).get("name")
        away_name = (away.get("team") or {}).get("displayName") or (away.get("team") or {}).get("name")
        if not home_name or not away_name:
            continue
        kickoff = event.get("date") or comp.get("date")
        if not kickoff:
            continue
        try:
            utc_dt = datetime.fromisoformat(kickoff.replace("Z", "+00:00"))
            local_dt = utc_dt.astimezone(BAKU)
        except Exception:
            continue
        if local_dt <= datetime.now(BAKU):
            continue
        output.append({
            "id": str(event.get("id") or ""),
            "league": league_code,
            "country": country_name,
            "league_name": league_name,
            "date": local_dt.strftime("%Y-%m-%d"),
            "time": local_dt.strftime("%H:%M"),
            "kickoff_baku": local_dt.isoformat(),
            "home_team": home_name,
            "away_team": away_name,
            "status": "not_started"
        })
    return output

def analyze_fixture(match, team_index):
    if match.get("league") == "australia1":
        try:
            result = predict_australia(match["home_team"], match["away_team"], match["date"])
            if not result.get("available"):
                raise RuntimeError(result.get("note") or "Avstraliya tarixi statistikası kifayət deyil.")
            match["statistics_available"] = True
            match["statistics_note"] = None
            match["matched_home"] = result["matched_home"]
            match["matched_away"] = result["matched_away"]
            match["home_history"] = result["home_history"]
            match["away_history"] = result["away_history"]
            match["history_counts"] = result["history_counts"]
            match["history_warning"] = result["history_warning"]
            match["w8"] = result["one_x_two"]
            match["w7"] = None
            match["model_name"] = "Avstraliya statistik modeli · eksperimental"
            match["htft"] = result["htft"]
            match["ht_goal"] = result["ht_goal"]
            match["ft_goals"] = result["ft_goals"]
            return match
        except Exception as exc:
            match["statistics_available"] = False
            match["statistics_note"] = "Avstraliya statistikası hesablanmadı: " + str(exc)
            match["home_history"] = None
            match["away_history"] = None
            match["w8"] = None
            match["w7"] = None
            return match
    if match.get("league") not in SUPPORTED_MODEL_LEAGUES:
        match["statistics_available"] = False
        match["statistics_note"] = (
            "Bu liqa üçün təsdiqlənmiş tarixi model bazası yoxdur. "
            "W8/W7 və HT/FT ehtimalları hesablanmır; rəqəm uydurulmur."
        )
        match["home_history"] = None
        match["away_history"] = None
        match["w8"] = None
        match["w7"] = None
        return match
    home_key, away_key = norm(match["home_team"]), norm(match["away_team"])
    home = team_index.get(home_key)
    away = team_index.get(away_key)
    if not home or not away:
        match["statistics_available"] = False
        if match.get("league") == "scotland1":
            match["statistics_note"] = (
                "Şotlandiya Premiership komandaları üçün tarixi oyunlar "
                "hazırkı 5 liqalı datasetdə yoxdur; ad aliası əlavə etmək "
                "statistika yaratmır. Şotlandiya tarixi nəticələri əlavə "
                "edilmədən proqnoz hesablanmayacaq."
            )
        else:
            missing = []
            if not home:
                missing.append(match["home_team"])
            if not away:
                missing.append(match["away_team"])
            match["statistics_note"] = (
                "Tarixi bazada uyğun komanda tapılmadı: "
                + ", ".join(missing)
                + ". Ad variantları yoxlanıldı; uyğun tarixi oyun olmadığı üçün proqnoz hesablanmadı."
            )
        match["home_history"] = None
        match["away_history"] = None
        match["w8"] = None
        match["w7"] = None
        return match
    try:
        features, match_date, counts = build_features({
            "league": match["league"],
            "home_team": home,
            "away_team": away,
            "match_date": match["date"]
        })
        if counts["home_all"] == 0 or counts["away_all"] == 0:
            match["statistics_available"] = False
            match["statistics_note"] = "Komandalardan birinin tarixi oyun məlumatı yoxdur; model proqnozu göstərilmir."
            match["home_history"] = None
            match["away_history"] = None
            match["w8"] = None
            match["w7"] = None
            match["history_counts"] = counts
            return match
        match["history_warning"] = (
            counts["home_all"] < 5 or counts["away_all"] < 5
            or counts["home_venue"] < 1 or counts["away_venue"] < 1
        )
        row = validate_features({"features": features})
        w8 = probabilities(load_model("W8_MAIN", W8_PATH), row)
        w7 = probabilities(load_model("W7_BACKUP", W7_PATH), row)
        match["statistics_available"] = True
        match["statistics_note"] = None
        match["matched_home"] = home
        match["matched_away"] = away
        match["history_counts"] = counts
        match["home_history"] = {
            "last5_ht_scored": features["home_last5_ht_gf"],
            "last5_ht_conceded": features["home_last5_ht_ga"],
            "last20_ht_scored": features["home_last20_ht_gf"],
            "last20_ht_conceded": features["home_last20_ht_ga"],
            "home_venue_ht_scored": features["home_venue_ht_gf"],
            "home_venue_ht_conceded": features["home_venue_ht_ga"]
        }
        match["away_history"] = {
            "last5_ht_scored": features["away_last5_ht_gf"],
            "last5_ht_conceded": features["away_last5_ht_ga"],
            "last20_ht_scored": features["away_last20_ht_gf"],
            "last20_ht_conceded": features["away_last20_ht_ga"],
            "away_venue_ht_scored": features["away_venue_ht_gf"],
            "away_venue_ht_conceded": features["away_venue_ht_ga"]
        }
        match["w8"] = w8
        match["w7"] = w7
        match["htft"] = predict_htft(home, away, match_date, w8)
        match["ht_goal"] = predict_ht_goal(home, away, match_date)
        match["ft_goals"] = predict_ft_goals(home, away, match_date)
        match["history_counts"] = counts
    except Exception as exc:
        match["statistics_available"] = False
        match["statistics_note"] = "Statistika hesablanmadı: " + str(exc)
        match["home_history"] = None
        match["away_history"] = None
        match["w8"] = None
        match["w7"] = None
    return match

class handler(BaseHTTPRequestHandler):
    def _send(self, status, data):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self._send(200, {"ok": True})

    def do_GET(self):
        global _UPCOMING_RESPONSE_CACHE, _UPCOMING_RESPONSE_CACHE_AT
        try:
            now_ts = datetime.now(timezone.utc).timestamp()
            if (
                _UPCOMING_RESPONSE_CACHE is not None
                and now_ts - _UPCOMING_RESPONSE_CACHE_AT < _UPCOMING_CACHE_TTL_SECONDS
            ):
                self._send(200, _UPCOMING_RESPONSE_CACHE)
                return

            now = datetime.now(BAKU)
            start = now.strftime("%Y%m%d")
            end = (now + timedelta(days=7)).strftime("%Y%m%d")
            jobs = [(slug, info, start, end) for slug, info in LEAGUE_MAP.items()]
            fixtures = []
            errors = []
            with ThreadPoolExecutor(max_workers=5) as pool:
                futures = [pool.submit(fetch_league, job) for job in jobs]
                for future in as_completed(futures):
                    try:
                        fixtures.extend(future.result())
                    except Exception as exc:
                        errors.append(str(exc))

            team_index = get_team_index()
            analyzed = []
            with ThreadPoolExecutor(max_workers=6) as pool:
                futures = [pool.submit(analyze_fixture, match, team_index) for match in fixtures]
                for future in as_completed(futures):
                    try:
                        analyzed.append(future.result())
                    except Exception as exc:
                        errors.append("Fixture analysis: " + str(exc))
            analyzed.sort(key=lambda x: x["kickoff_baku"])
            response = {
                "ok": True,
                "source": "ESPN fixtures + merged Highlightly/Football Charts historical dataset",
                "dataset_as_of": max(m["match_date"] for m in load_matches()),
                "range": {"from": start, "to": end, "timezone": "Asia/Baku"},
                "count": len(analyzed),
                "countries": sorted({info[1] for info in LEAGUE_MAP.values()}),
                "matches": analyzed,
                "source_errors": errors
            }
            _UPCOMING_RESPONSE_CACHE = response
            _UPCOMING_RESPONSE_CACHE_AT = now_ts
            self._send(200, response)
        except Exception as exc:
            self._send(500, {"ok": False, "error": str(exc)})

    def log_message(self, format, *args):
        return

"""데이터 수집과 팀 이름 통일. 기준 이름은 football-data.co.uk 표기."""
import shutil
import io, json, re, unicodedata, urllib.request
from pathlib import Path

import pandas as pd

import football_value as fv

DIR = Path(__file__).with_name("data")
PLAYERS, SCHEDULE = DIR / "players.csv", DIR / "schedule.csv"
PCOLS = ["Div", "Date", "team", "player", "pos", "minutes", "goals", "assists", "xg", "xa",
         "shots", "key_passes", "saves", "xgc", "bps", "def_actions", "threat", "creativity"]
OF_CODE = {"E0": "en.1", "I1": "it.1", "D1": "de.1", "F1": "fr.1", "SP1": "es.1"}
US_LEAGUE = {"ENG-Premier League": "E0", "ITA-Serie A": "I1", "GER-Bundesliga": "D1",
             "FRA-Ligue 1": "F1", "ESP-La Liga": "SP1"}
RAW = "https://raw.githubusercontent.com/"

ALIAS = {
    "manchesterunited": "Man United", "manutd": "Man United", "manchestercity": "Man City",
    "spurs": "Tottenham", "tottenhamhotspur": "Tottenham", "nottinghamforest": "Nott'm Forest",
    "newcastleunited": "Newcastle", "wolverhamptonwanderers": "Wolves", "leedsunited": "Leeds",
    "brightonhovealbion": "Brighton", "brightonandhovealbion": "Brighton", "westhamunited": "West Ham",
    "coventrycity": "Coventry", "hullcity": "Hull", "ipswichtown": "Ipswich", "leicestercity": "Leicester",
    "atleticomadrid": "Ath Madrid", "clubatleticodemadrid": "Ath Madrid", "athleticclub": "Ath Bilbao",
    "athleticbilbao": "Ath Bilbao", "realsociedad": "Sociedad", "realsociedaddefutbol": "Sociedad",
    "realbetis": "Betis", "realbetisbalompie": "Betis", "celtavigo": "Celta", "rcceltadevigo": "Celta",
    "rayovallecano": "Vallecano", "rayovallecanodemadrid": "Vallecano", "espanyol": "Espanol",
    "rcdespanyoldebarcelona": "Espanol", "deportivoalaves": "Alaves", "realvalladolid": "Valladolid",
    "deportivolacoruna": "La Coruna", "rcdeportivolacoruna": "La Coruna", "realracingclub": "Santander",
    "racingsantander": "Santander", "realoviedo": "Oviedo", "rcdmallorca": "Mallorca",
    "internazionale": "Inter", "fcinternazionalemilano": "Inter", "intermilan": "Inter",
    "acmilan": "Milan", "asroma": "Roma", "hellasverona": "Verona", "parmacalcio1913": "Parma",
    "bayernmunich": "Bayern Munich", "fcbayernmunchen": "Bayern Munich", "borussiadortmund": "Dortmund",
    "bayerleverkusen": "Leverkusen", "bayer04leverkusen": "Leverkusen", "eintrachtfrankfurt": "Ein Frankfurt",
    "borussiamgladbach": "M'gladbach", "borussiamonchengladbach": "M'gladbach", "rbleipzig": "RB Leipzig",
    "rasenballsportleipzig": "RB Leipzig", "fccologne": "FC Koln", "1fckoln": "FC Koln", "1fcunionberlin": "Union Berlin",
    "1fsvmainz05": "Mainz", "mainz05": "Mainz", "vfbstuttgart": "Stuttgart", "scfreiburg": "Freiburg",
    "tsg1899hoffenheim": "Hoffenheim", "tsghoffenheim": "Hoffenheim", "svwerderbremen": "Werder Bremen",
    "vflwolfsburg": "Wolfsburg", "fcaugsburg": "Augsburg", "hamburgersv": "Hamburg", "fcschalke04": "Schalke 04",
    "scpaderborn07": "Paderborn", "svelversberg": "Elversberg", "fcstpauli": "St Pauli",
    "1fcheidenheim1846": "Heidenheim", "fcheidenheim": "Heidenheim",
    "parissaintgermain": "Paris SG", "olympiquedemarseille": "Marseille", "olympiquelyonnais": "Lyon",
    "asmonaco": "Monaco", "lilleosc": "Lille", "losclille": "Lille", "ogcnice": "Nice",
    "rclens": "Lens", "racingclubdelens": "Lens", "rcstrasbourgalsace": "Strasbourg",
    "staderennais": "Rennes", "staderennaisfc1901": "Rennes", "stadebrestois29": "Brest",
    "toulousefc": "Toulouse", "ajauxerre": "Auxerre", "angerssco": "Angers", "lehavreac": "Le Havre",
    "fclorient": "Lorient", "estroyesac": "Troyes", "lemansfc": "Le Mans", "parisfc": "Paris FC",
    "saintetienne": "St Etienne", "realracingclubdesantander": "Santander", "bologna1909": "Bologna",
}


def key(name):
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]", "", s)


def canon(name, known):
    """외부 이름을 기준 이름으로. 못 찾으면 원래 이름."""
    table = {key(k): k for k in known}
    table.update({a.lower(): v for a, v in ALIAS.items()})
    k = key(name)
    if k in table:
        return table[k]
    # 접두·접미어를 하나씩 떼며 찾는다 (한 번에 떼면 Chelsea FC -> chelse 같은 오류)
    stems = [k]
    for x in stems:
        suffixes = [f"{a}$" for a in ("fc", "cf", "afc", "sc", "ac", "bc", "sad", "calcio", "cfc", "ud")]
        prefixes = [f"^{a}" for a in ("afc", "fc", "ac", "as", "ss", "us", "ssc", "ca", "rc", "rcd", "cd", "ud", "sd", "sc", "sv07", "sv", "vfl", "vfb", "aj", "ogc", "acf")]
        for pat in [r"\d{4}$", *suffixes, *prefixes]:
            y = re.sub(pat, "", x)
            if y and y != x and y not in stems:
                stems.append(y)
    return next((table[x] for x in stems if x in table), name)


def known_teams():
    d = fv.load()
    return set(d.Home) | set(d.Away)


def get(url):
    return urllib.request.urlopen(url, timeout=30).read().decode("utf-8-sig", "replace")


# ---------- 일정·결과 (openfootball) ----------
def parse_openfootball(div, obj, known):
    rows = []
    for m in obj["matches"] if isinstance(obj, dict) else obj:
        ft = (m.get("score") or {}).get("ft") if isinstance(m.get("score"), dict) else None
        rows.append(dict(Div=div, Date=m["date"], Time=m.get("time", ""),
                         Home=canon(m["team1"], known), Away=canon(m["team2"], known),
                         HG=ft[0] if ft else None, AG=ft[1] if ft else None))
    return pd.DataFrame(rows)


def merge_results(new):
    """결과가 있는 경기를 matches.csv에 추가. 기존 행(배당 포함)이 우선."""
    old = pd.read_csv(fv.DATA, parse_dates=["Date"])
    new = new.dropna(subset=["HG", "AG"]).copy()
    new["Date"] = pd.to_datetime(new["Date"])
    have = {(r.Div, r.Home, r.Away, r.Date.year - (r.Date.month < 7)) for r in old.itertuples()}
    add = [r for r in new.itertuples() if (r.Div, r.Home, r.Away, r.Date.year - (r.Date.month < 7)) not in have]
    if add:
        a = pd.DataFrame(add).reindex(columns=fv.COLS)
        pd.concat([old, a]).sort_values("Date").to_csv(fv.DATA, index=False)
    return len(add)


# ---------- 선수 ----------
def parse_fpl(gw, players, teams, known):
    """FPL gameweek 파일들 -> 공통 선수 형식 + 부상 정보."""
    g = gw.rename(columns={"name": "player", "position": "pos", "goals_scored": "goals",
                           "expected_goals": "xg", "expected_assists": "xa",
                           "expected_goals_conceded": "xgc", "defensive_contribution": "def_actions"}).copy()
    g["Div"], g["Date"] = "E0", g["kickoff_time"].str[:10]
    g["team"] = g["team"].map(lambda t: canon(t, known))
    g["pos"] = g["pos"].replace({"GKP": "GK"})
    status = players[["id", "status", "news", "chance_of_playing_next_round"]].rename(columns={"id": "element"})
    g = g.merge(status, on="element", how="left")
    return g.reindex(columns=PCOLS + ["status", "news"])


def understat_frames(stats, schedule, known):
    """soccerdata Understat 결과 -> (선수 기록, 경기 결과)."""
    s = schedule.reset_index()
    s["Div"] = s["league"].map(US_LEAGUE)
    s["Date"] = pd.to_datetime(s["date"]).dt.strftime("%Y-%m-%d")
    for c in ("home_team", "away_team"):
        s[c] = s[c].map(lambda t: canon(t, known))
    p = stats.reset_index().merge(s[["game_id", "Date"]], on="game_id", how="left")
    p["Div"] = p["league"].map(US_LEAGUE)
    p["team"] = p["team"].map(lambda t: canon(t, known))
    pos = p["position"].astype(str)
    p["pos"] = pos.map(lambda x: "GK" if x == "GK" else "DEF" if x.startswith("D") else
                       "FWD" if x.startswith("F") else "SUB" if x == "Sub" else "MID")
    main = p[p.pos != "SUB"].groupby("player_id")["pos"].agg(lambda x: x.mode().iat[0])
    p["pos"] = p["player_id"].map(main).fillna("MID")
    res = s[s["is_result"].astype(bool)].rename(columns={"home_team": "Home", "away_team": "Away",
                                                        "home_goals": "HG", "away_goals": "AG"})
    return p.reindex(columns=PCOLS + ["status", "news"]), res[["Div", "Date", "Home", "Away", "HG", "AG"]]


def save_players(new):
    old = pd.read_csv(PLAYERS) if PLAYERS.exists() else pd.DataFrame(columns=PCOLS)
    d = new if old.empty else pd.concat([old, new])
    d.drop_duplicates(["Div", "Date", "team", "player"], keep="last").to_csv(PLAYERS, index=False)


def fpl_official(fetch, known):
    """공식 FPL API -> 공통 선수 형식. 부상·출전 상태는 갱신 시점의 값."""
    boot, fixtures = fetch("bootstrap-static/"), fetch("fixtures/")
    teams = {t["id"]: canon(t["name"], known) for t in boot["teams"]}
    info = {e["id"]: e for e in boot["elements"]}
    pos = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}
    date = {}
    for f in sorted((f for f in fixtures if f.get("event") and f.get("kickoff_time")), key=lambda f: f["kickoff_time"]):
        if f.get("finished"):
            date[(f["event"], f["team_h"])] = date[(f["event"], f["team_a"])] = f["kickoff_time"][:10]
    rows = []
    for gw in sorted({k[0] for k in date}):
        for el in fetch(f"event/{gw}/live/")["elements"]:
            e, s = info.get(el["id"]), el["stats"]
            if not e or e["element_type"] not in pos or (gw, e["team"]) not in date:
                continue
            rows.append(dict(
                Div="E0", Date=date[(gw, e["team"])], team=teams[e["team"]],
                player=f'{e["first_name"]} {e["second_name"]}', pos=pos[e["element_type"]],
                minutes=s["minutes"], goals=s["goals_scored"], assists=s["assists"],
                xg=float(s["expected_goals"]), xa=float(s["expected_assists"]), saves=s["saves"],
                xgc=float(s["expected_goals_conceded"]), bps=s["bps"], def_actions=s.get("defensive_contribution"),
                threat=float(s["threat"]), creativity=float(s["creativity"]), status=e["status"], news=e["news"]))
    return pd.DataFrame(rows).reindex(columns=PCOLS + ["status", "news"])


# ---------- 전체 갱신 ----------
def update_all():
    log = []

    def step(name, fn):
        try:
            log.append(f"{name}: {fn() or '완료'}")
        except Exception as e:  # 소스 하나가 실패해도 나머지는 계속
            log.append(f"{name}: 실패 ({type(e).__name__}: {e})")

    today = pd.Timestamp.today()
    start = today.year - (today.month < 7)
    season, code = f"{start}-{(start + 1) % 100:02d}", f"{start % 100:02d}{(start + 1) % 100:02d}"

    step("결과·배당 (football-data)", fv.update)
    known = known_teams()

    def schedules():
        frames = [parse_openfootball(div, json.loads(get(f"{RAW}openfootball/football.json/master/{season}/{c}.json")), known)
                  for div, c in OF_CODE.items()]
        s = pd.concat(frames)
        s[["Div", "Date", "Time", "Home", "Away"]].to_csv(SCHEDULE, index=False)
        return f"{len(s)}경기, 결과 {merge_results(s)}건 추가"

    def odds():
        x = pd.read_csv(io.StringIO(get("https://www.football-data.co.uk/fixtures.csv")))
        x = x[x.Div.isin(fv.LEAGUES)]
        fv.from_football_data(x.assign(FTHG=None, FTAG=None)).to_csv(DIR / "fixture_odds.csv", index=False)
        return f"{len(x)}경기 배당"

    def fpl():
        api = "https://fantasy.premierleague.com/api/"
        p = fpl_official(lambda path: json.loads(get(api + path)), known)
        save_players(p)
        return f"선수 기록 {len(p)}행"

    def understat():
        import soccerdata as sd
        u = sd.Understat(leagues=[k for k, v in US_LEAGUE.items() if v != "E0"], seasons=code, no_cache=False)
        def read(u):
            schedule = u.read_schedule(include_matches_without_data=False, force_cache=False)
            return schedule, u.read_player_match_stats()
        try:
            schedule, stats = read(u)
        except ValueError:   # 저장해 둔 응답이 깨졌거나 JSON이 아닌 화면을 받은 경우: 지우고 한 번 더
            shutil.rmtree(u.data_dir, ignore_errors=True)
            u = sd.Understat(leagues=[k for k, v in US_LEAGUE.items() if v != "E0"], seasons=code, no_cache=True)
            try:
                schedule, stats = read(u)
            except ValueError:
                raise RuntimeError("Understat가 데이터 대신 다른 화면을 보냄 (서버 접속 차단 가능성)")
        players, results = understat_frames(stats, schedule, known)
        save_players(players)
        return f"선수 {len(players)}행, 결과 {merge_results(results)}건 추가"

    step("일정 (openfootball)", schedules)
    step("예정 경기 배당", odds)
    step("EPL 선수 (FPL)", fpl)
    step("4개 리그 선수 (Understat, 처음엔 오래 걸림)", understat)
    return log

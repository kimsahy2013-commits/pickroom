"""GitHub Actions가 매일 실행: 데이터를 받아 data/*.csv 갱신 후 웹 페이지용 _site/ 생성."""
import json, shutil, sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

import football_value as fv
import sources


def rows(df):
    return [[None if pd.isna(v) else (int(v) if isinstance(v, float) and v.is_integer() else v) for v in r]
            for r in df.itertuples(index=False)]


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")


def export(out, log):
    out.mkdir(exist_ok=True)
    m = pd.read_csv(fv.DATA)
    m = m[m.Date >= str((pd.Timestamp.today() - pd.DateOffset(years=4)).date())].sort_values("Date")
    matches = m[fv.COLS]
    fx = sources.DIR / "fixture_odds.csv"
    if fx.exists():   # 결과가 아직 없는 예정 경기의 배당
        f = pd.read_csv(fx).reindex(columns=fv.COLS)
        f = f[f.Date >= str(pd.Timestamp.today().date())].assign(HG=None, AG=None)
        matches = pd.concat([matches, f])
    dump(out / "matches.json", rows(matches))
    s = pd.read_csv(sources.SCHEDULE).fillna({"Time": ""})
    dump(out / "schedule.json", rows(s[["Div", "Date", "Time", "Home", "Away"]]))
    p = pd.read_csv(sources.PLAYERS)
    cols = ["Date", "team", "player", "pos", "minutes", "goals", "assists", "xg", "xa", "shots",
            "key_passes", "saves", "xgc", "bps", "def_actions", "threat", "creativity", "status", "news"]
    p = p[p.minutes.notna() & (p.Date >= str((pd.Timestamp.today() - pd.DateOffset(months=6)).date()))]
    dump(out / "players.json", rows(p[cols]))
    dump(out / "updated.json", dict(at=datetime.now(timezone.utc).isoformat(), log=log))
    for name in ("index.html", "engine.js"):
        shutil.copy(name, out / name)


if __name__ == "__main__":
    log = [] if "--offline" in sys.argv else sources.update_all()
    print("\n".join(log))
    export(Path("_site"), log)
    if log and all("실패" in x for x in log):
        sys.exit("모든 소스 갱신 실패")

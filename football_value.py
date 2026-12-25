#!/usr/bin/env python3
"""5대 리그 승부예측 + 2~4배당 가치 베팅 필터.

사용법
  python football_value.py update                     # 최신 결과 내려받기 (football-data.co.uk)
  python football_value.py backtest                   # 과거 검증
  python football_value.py predict fixtures.csv --bankroll 100000

필요: pip install numpy scipy pandas
"""
import argparse, io, sys, urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import poisson

LEAGUES = {"E0": "EPL", "I1": "세리에A", "D1": "분데스리가", "F1": "리그앙", "SP1": "라리가"}
DATA = Path(__file__).with_name("data") / "matches.csv"
RENAME = {"Nottm Forest": "Nott'm Forest", "MGladbach": "M'gladbach"}   # 원자료의 표기 혼용
COLS = ["Div", "Date", "Home", "Away", "HG", "AG", "HST", "AST", "OH", "OD", "OA"]

CFG = dict(odds_min=2.0, odds_max=4.0, min_ev=0.05, kelly=0.25, max_stake=0.02,
           window_days=1095, refit_days=7, min_team_matches=10, ridge=1.0)
VALID = range(2019, 2023)   # 설정값을 고르는 시즌 (2019-20 ~ 2022-23)
TEST = range(2023, 2027)    # 한 번도 튜닝에 쓰지 않는 시즌 (2023-24 ~)


# ---------------- 데이터 ----------------
def season_of(d):
    return d.dt.year - (d.dt.month < 7).astype(int)


def load():
    d = pd.read_csv(DATA, parse_dates=["Date"])
    d["season"] = season_of(d["Date"])
    return d.sort_values("Date").reset_index(drop=True)


def drop_near_duplicates(d, days=5):
    """같은 홈/원정 경기가 5일 안에 두 번 있으면 같은 경기로 보고 나중에 받은 행을 남긴다."""
    keys = ["Div", "Home", "Away"]
    d = d.reset_index(drop=True).assign(order=lambda x: range(len(x))).sort_values(keys + ["Date", "order"])
    cluster = (d.groupby(keys)["Date"].diff() > pd.Timedelta(days=days)).cumsum()
    keep = d.assign(c=cluster).groupby(keys + ["c"])["order"].max()
    return d[d.order.isin(keep)].drop(columns="order").sort_values("Date")


def update():
    """football-data.co.uk의 최근 2개 시즌을 받아 기존 파일에 합친다."""
    today = pd.Timestamp.today()
    start = today.year - (today.month < 7)
    frames = [pd.read_csv(DATA, parse_dates=["Date"])] if DATA.exists() else []
    for y in (start - 1, start):
        code = f"{y % 100:02d}{(y + 1) % 100:02d}"
        for div in LEAGUES:
            url = f"https://www.football-data.co.uk/mmz4281/{code}/{div}.csv"
            try:
                raw = urllib.request.urlopen(url, timeout=30).read().decode("utf-8-sig", "replace")
                frames.append(from_football_data(pd.read_csv(io.StringIO(raw))))
                print("받음", code, div)
            except Exception as e:
                print("실패", code, div, e)
    d = pd.concat(frames).dropna(subset=["Home", "Away", "HG"])
    d["Date"] = pd.to_datetime(d["Date"])
    d[["Home", "Away"]] = d[["Home", "Away"]].replace(RENAME)
    d = drop_near_duplicates(d)
    DATA.parent.mkdir(exist_ok=True)
    d.to_csv(DATA, index=False)
    print("마지막 경기일:", d["Date"].max().date(), "/ 총", len(d), "경기")


def from_football_data(x):
    x = x.rename(columns={"HomeTeam": "Home", "AwayTeam": "Away", "FTHG": "HG", "FTAG": "AG",
                          "B365H": "OH", "B365D": "OD", "B365A": "OA"})
    x["Date"] = pd.to_datetime(x["Date"], dayfirst=True, format="mixed")
    x[["Home", "Away"]] = x[["Home", "Away"]].replace(RENAME)
    return x.reindex(columns=COLS)


# ---------------- 모델 ----------------
def fit(train, asof, half_life, sot_w, x0=None):
    """시간 가중 Dixon-Coles. sot_w: 득점 대신 유효슈팅 기반 기대득점을 섞는 비율."""
    teams = sorted(set(train.Home) | set(train.Away))
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    h, a = train.Home.map(idx).to_numpy(), train.Away.map(idx).to_numpy()
    w = 0.5 ** ((asof - train.Date).dt.days.to_numpy() / half_life)
    hg, ag = train.HG.to_numpy(float), train.AG.to_numpy(float)
    hst, ast = train.HST.to_numpy(float), train.AST.to_numpy(float)
    ok = ~(np.isnan(hst) | np.isnan(ast))
    conv = (hg[ok].sum() + ag[ok].sum()) / max(hst[ok].sum() + ast[ok].sum(), 1)
    yh = np.where(ok, (1 - sot_w) * hg + sot_w * conv * hst, hg)
    ya = np.where(ok, (1 - sot_w) * ag + sot_w * conv * ast, ag)

    def nll(p):
        att, dfn, c, home = p[:n], p[n:2 * n], p[-2], p[-1]
        lh = np.exp(c + home + att[h] - dfn[a])
        la = np.exp(c + att[a] - dfn[h])
        f = np.sum(w * (lh - yh * np.log(lh) + la - ya * np.log(la)))
        f += CFG["ridge"] * (att @ att + dfn @ dfn)
        rh, ra = w * (lh - yh), w * (la - ya)
        ga = np.bincount(h, rh, n) + np.bincount(a, ra, n) + 2 * CFG["ridge"] * att
        gd = -np.bincount(a, rh, n) - np.bincount(h, ra, n) + 2 * CFG["ridge"] * dfn
        return f, np.concatenate([ga, gd, [rh.sum() + ra.sum(), rh.sum()]])

    start = np.zeros(2 * n + 2)
    start[-1] = 0.25
    if x0:
        for t, i in idx.items():
            if t in x0["att"]:
                start[i], start[n + i] = x0["att"][t], x0["dfn"][t]
        start[-2], start[-1] = x0["c"], x0["home"]
    p = minimize(nll, start, jac=True, method="L-BFGS-B", options={"maxiter": 200}).x
    m = dict(att=dict(zip(teams, p[:n])), dfn=dict(zip(teams, p[n:2 * n])), c=p[-2], home=p[-1])

    # 저득점 보정(rho)은 실제 득점으로 추정
    lh = np.exp(m["c"] + m["home"] + p[:n][h] - p[n:2 * n][a])
    la = np.exp(m["c"] + p[:n][a] - p[n:2 * n][h])

    def rho_nll(r):
        t = np.ones_like(lh)
        t = np.where((hg == 0) & (ag == 0), 1 - lh * la * r, t)
        t = np.where((hg == 0) & (ag == 1), 1 + lh * r, t)
        t = np.where((hg == 1) & (ag == 0), 1 + la * r, t)
        t = np.where((hg == 1) & (ag == 1), 1 - r, t)
        return -np.sum(w * np.log(np.clip(t, 1e-9, None)))

    m["rho"] = minimize_scalar(rho_nll, bounds=(-0.2, 0.2), method="bounded").x
    m["n"] = pd.concat([train.Home, train.Away]).value_counts().to_dict()
    return m


def probs(m, home, away):
    """(홈, 무, 원정) 확률."""
    lh = np.exp(m["c"] + m["home"] + m["att"][home] - m["dfn"][away])
    la = np.exp(m["c"] + m["att"][away] - m["dfn"][home])
    k = np.arange(11)
    g = np.outer(poisson.pmf(k, lh), poisson.pmf(k, la))
    r = m["rho"]
    g[0, 0] *= 1 - lh * la * r
    g[0, 1] *= 1 + lh * r
    g[1, 0] *= 1 + la * r
    g[1, 1] *= 1 - r
    g /= g.sum()
    return np.array([np.tril(g, -1).sum(), np.trace(g), np.triu(g, 1).sum()])


def devig(odds):
    inv = 1 / np.asarray(odds, float)
    return inv / inv.sum(axis=-1, keepdims=True)


# ---------------- 백테스트 ----------------
def walk_forward(d, half_life, sot_w, seasons):
    """각 경기 예측에 그 경기 이전의 데이터만 사용한다."""
    rows = []
    for div in LEAGUES:
        x = d[d.Div == div]
        model, last = None, None
        for row in x[x.season.isin(seasons)].dropna(subset=["OH", "OD", "OA"]).itertuples():
            if last is None or (row.Date - last).days >= CFG["refit_days"]:
                tr = x[(x.Date < row.Date) & (x.Date >= row.Date - pd.Timedelta(days=CFG["window_days"]))]
                model, last = fit(tr, row.Date, half_life, sot_w, model), row.Date
            if min(model["n"].get(row.Home, 0), model["n"].get(row.Away, 0)) < CFG["min_team_matches"]:
                continue
            y = 0 if row.HG > row.AG else (1 if row.HG == row.AG else 2)
            p = probs(model, row.Home, row.Away)
            rows.append((div, row.season, row.Date, y, *p, row.OH, row.OD, row.OA))
    return pd.DataFrame(rows, columns=["Div", "season", "Date", "y", "pH", "pD", "pA", "OH", "OD", "OA"])


def blended(r, alpha):
    return (1 - alpha) * r[["pH", "pD", "pA"]].to_numpy() + alpha * devig(r[["OH", "OD", "OA"]].to_numpy())


def logloss(p, y):
    return float(-np.mean(np.log(p[np.arange(len(y)), y])))


def bets(r, p, min_ev):
    """경기당 2~4배당 중 기대값이 가장 큰 선택 1개."""
    o = r[["OH", "OD", "OA"]].to_numpy(float)
    ev = np.where((o >= CFG["odds_min"]) & (o <= CFG["odds_max"]), p * o - 1, -np.inf)
    pick = ev.argmax(1)
    i = np.arange(len(r))
    sel = ev[i, pick] >= min_ev
    return pd.DataFrame(dict(Div=r.Div.to_numpy()[sel], season=r.season.to_numpy()[sel],
                             Date=r.Date.to_numpy()[sel], p=p[i, pick][sel], odds=o[i, pick][sel],
                             ev=ev[i, pick][sel], win=(pick == r.y.to_numpy())[sel]))


def stake_fraction(p, odds):
    return float(np.clip((p * odds - 1) / (odds - 1) * CFG["kelly"], 0, CFG["max_stake"]))


def summary(b, rng=np.random.default_rng(0)):
    if len(b) == 0:
        return "베팅 0건"
    pnl = np.where(b.win, b.odds - 1, -1.0)
    # 같은 주의 경기를 묶어 재표본 (신뢰구간)
    wk = pd.Series(pnl).groupby(pd.to_datetime(b.Date).dt.to_period("W").to_numpy()).agg(["sum", "count"]).to_numpy()
    s = wk[rng.integers(0, len(wk), (4000, len(wk)))].sum(1)
    lo, hi = np.percentile(s[:, 0] / s[:, 1], [2.5, 97.5])
    bank = peak = 1.0
    mdd = 0.0
    for _, day in b.sort_values("Date").groupby("Date"):
        f = np.array([stake_fraction(p, o) for p, o in zip(day.p, day.odds)])
        f *= min(1.0, 0.08 / max(f.sum(), 1e-9))      # 하루 총액 8% 상한
        bank *= 1 + np.sum(f * np.where(day.win, day.odds - 1, -1))
        peak = max(peak, bank)
        mdd = max(mdd, 1 - bank / peak)
    return (f"베팅 {len(b):5d}건 | 적중 {b.win.mean():5.1%} | 평균배당 {b.odds.mean():.2f} | "
            f"ROI {pnl.mean():+6.1%} (95% {lo:+.1%}~{hi:+.1%}) | 자금 x{bank:.2f} | 최대낙폭 {mdd:.0%}")


def backtest():
    d = load()
    grid = []
    for hl in (180, 365, 730):
        for sw in (0.0, 0.4, 0.8):
            r = walk_forward(d, hl, sw, VALID)
            for al in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0):
                grid.append((logloss(blended(r, al), r.y.to_numpy()), hl, sw, al))
    best_model = min(g for g in grid if g[3] == 0)
    best_any = min(grid)
    _, hl, sw, _ = best_model
    print(f"데이터 {d.Date.min().date()} ~ {d.Date.max().date()}")
    print(f"검증 시즌에서 고른 값: 반감기 {hl}일, 유효슈팅 비중 {sw}")
    print(f"로그손실 최소 조합(시장 혼합 포함): 반감기 {best_any[1]}일, 유효슈팅 {best_any[2]}, 시장 비중 {best_any[3]}")

    r = walk_forward(d, hl, sw, TEST)
    y = r.y.to_numpy()
    print(f"\n=== 테스트 {len(r)}경기 (2023-24 이후) ===")
    print(f"로그손실(낮을수록 정확)  모델 {logloss(blended(r, 0), y):.4f}  vs  시장 {logloss(blended(r, 1), y):.4f}")
    for alpha, name in ((0.0, "모델 단독"), (0.5, "모델50+시장50")):
        print(f"\n[{name}] 2~4배당")
        for ev in (0.0, 0.05, 0.10, 0.20, 2.00):
            print(f"  기대값≥{ev:>4.0%}: {summary(bets(r, blended(r, alpha), ev))}")
    b = bets(r, blended(r, 0), CFG["min_ev"])
    print(f"\n[리그별] 모델 단독, 기대값≥{CFG['min_ev']:.0%}")
    for div, name in LEAGUES.items():
        print(f"  {name:6s} {summary(b[b.Div == div])}")
    o = r[["OH", "OD", "OA"]].to_numpy()
    m = (o >= CFG["odds_min"]) & (o <= CFG["odds_max"])
    won = np.eye(3, dtype=bool)[y]
    print(f"\n비교: 2~4배당 전부 구매 시 ROI {np.where(won[m], o[m] - 1, -1).mean():+.1%}")
    return hl, sw


# ---------------- 실전 예측 ----------------
def predict(path, bankroll, half_life, sot_w, min_ev):
    d = load()
    fx = pd.read_csv(path, parse_dates=["Date"])
    print(f"학습 데이터 마지막 경기일: {d.Date.max().date()}")
    print("주의: 2023-24 이후 백테스트에서 이 선택 규칙은 손실이었습니다. 모의 베팅 기록용으로만 쓰세요.")
    for row in fx.itertuples():
        x = d[(d.Div == row.Div) & (d.Date < row.Date) & (d.Date >= row.Date - pd.Timedelta(days=CFG["window_days"]))]
        head = f"\n{LEAGUES.get(row.Div, row.Div)} {row.Date.date()} {row.Home} vs {row.Away}"
        if x.empty or (row.Date - x.Date.max()).days > 21:
            print(head, "\n  판정: 패스 (데이터가 3주 넘게 낡음. update를 먼저 실행)")
            continue
        m = fit(x, row.Date, half_life, sot_w)
        short = [t for t in (row.Home, row.Away) if m["n"].get(t, 0) < CFG["min_team_matches"]]
        if short:
            print(head, f"\n  판정: 패스 (팀명 오류 또는 표본 부족: {', '.join(short)})")
            continue
        p = probs(m, row.Home, row.Away)
        o = np.array([row.OH, row.OD, row.OA], float)
        mk = devig(o)
        print(head)
        for label, pi, qi, oi in zip(("홈", "무", "원정"), p, mk, o):
            print(f"  {label:3s} 배당 {oi:5.2f} | 모델 {pi:5.1%} | 시장 {qi:5.1%} | 기대값 {pi * oi - 1:+.1%}")
        ev = np.where((o >= CFG["odds_min"]) & (o <= CFG["odds_max"]), p * o - 1, -np.inf)
        k = int(ev.argmax())
        if ev[k] < min_ev:
            print("  판정: 패스")
        else:
            f = stake_fraction(p[k], o[k])
            print(f"  판정: 후보 {('홈', '무', '원정')[k]} @ {o[k]:.2f}, 금액 {bankroll * f:,.0f}원 (자금의 {f:.1%})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("update")
    sub.add_parser("backtest")
    pr = sub.add_parser("predict")
    pr.add_argument("fixtures")
    pr.add_argument("--bankroll", type=float, default=100000)
    pr.add_argument("--half-life", type=float, default=180)
    pr.add_argument("--sot-weight", type=float, default=0.4)
    pr.add_argument("--min-ev", type=float, default=CFG["min_ev"])
    a = ap.parse_args()
    if a.cmd == "update":
        update()
    elif a.cmd == "backtest":
        backtest()
    else:
        predict(a.fixtures, a.bankroll, a.half_life, a.sot_weight, a.min_ev)

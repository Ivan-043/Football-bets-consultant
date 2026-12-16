"""Voetbalbot: haalt wedstrijden op, berekent de adviezen en zet het dashboard klaar in de map site/."""
import difflib, shutil, sys, time, urllib.request, urllib.error
from collections import Counter, defaultdict
from zoneinfo import ZoneInfo
"""Laad uitslagen uit openfootball/football.json naar één tabel."""
import json, os, re, unicodedata, pandas as pd
SRC = os.environ.get("SRC", "openfootball")
LEAGUES = {"en.1":"Premier League","en.2":"Championship","es.1":"La Liga","it.1":"Serie A",
 "de.1":"Bundesliga","de.2":"2. Bundesliga","fr.1":"Ligue 1","nl.1":"Eredivisie",
 "tr.1":"Süper Lig","pt.1":"Primeira Liga","be.1":"Eerste Klasse A"}
def norm(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii","ignore").decode().lower()
    s = re.sub(r"[^a-z0-9 ]"," ", s.replace("&"," and "))
    drop = {"fc","afc","cf","sc","ac","as","sv","vfl","vfb","fk","sk","cd","ud","rc","rcd","ssc","us","bc","calcio","club","de","the","and","1","04","05","1899","1909","1913","1846","1910"}
    return " ".join(w for w in s.split() if w not in drop)
ALIAS = {'bochum 1848': 'bochum', 'bor monchengladbach': 'borussia monchengladbach', 'spvgg greuther furth 1903': 'spvgg greuther furth', 'tsg hoffenheim': 'hoffenheim', 'alaves': 'deportivo alaves', 'celta': 'celta vigo', 'rayo vallecano madrid': 'rayo vallecano', 'real betis balompie': 'real betis', 'real sociedad futbol': 'real sociedad', 'estac troyes': 'es troyes', 'racing lens': 'lens', 'stade rennais 1901': 'stade rennais', 'strasbourg alsace': 'strasbourg', 'internazionale milano': 'inter', 'lazio roma': 'ss lazio', 'uc sampdoria': 'sampdoria', 'az alkmaar': 'az', 'cambuur leeuwarden': 'cambuur', 'feyenoord rotterdam': 'feyenoord', 'nec nijmegen': 'nec', 'psv eindhoven': 'psv', 'twente 65': 'twente', 'willem ii tilburg': 'willem ii', 'sbv vitesse': 'vitesse', 'gd estoril praia': 'gd estoril', 'sport lisboa e benfica': 'sl benfica', 'sporting clube braga': 'sporting braga', 'sporting clube portugal': 'sporting cp', 'atiker konyaspor': 'konyaspor', 'gazisehir gaziantep': 'gaziantep'}
def load():
    rows = []
    for d in sorted(os.listdir(SRC)):
        if not re.fullmatch(r"\d{4}-\d{2}", d): continue
        for c in LEAGUES:
            p = f"{SRC}/{d}/{c}.json"
            if not os.path.exists(p): continue
            for m in json.load(open(p))["matches"]:
                sc = m.get("score") or {}
                ft = sc.get("ft") if isinstance(sc, dict) else sc
                if not ft or len(ft) != 2 or ft[0] is None: continue
                h, a = norm(m["team1"]), norm(m["team2"])
                rows.append(dict(season=d, code=c, country=c[:2], date=m["date"],
                  home=ALIAS.get(h,h), away=ALIAS.get(a,a), hg=int(ft[0]), ag=int(ft[1])))
    df = pd.DataFrame(rows); df["date"] = pd.to_datetime(df.date)
    return df.drop_duplicates(["code","date","home","away"]).sort_values("date").reset_index(drop=True)

import numpy as np, pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import poisson
MAXG = 12
HC = [k+.5 for k in range(-7,7)]  # -6.5 t/m +6.5; hele lijnen volgen hieruit

def fit(train, asof, half_life, reg):
    teams = sorted(set(train.home) | set(train.away)); ix = {t:i for i,t in enumerate(teams)}
    codes = sorted(set(train.code)); cx = {c:i for i,c in enumerate(codes)}
    n, L = len(teams), len(codes)
    h = train.home.map(ix).values; a = train.away.map(ix).values; l = train.code.map(cx).values
    x = train.hg.values.astype(float); y = train.ag.values.astype(float)
    w = 0.5 ** ((asof - train.date).dt.days.values / half_life)
    def f(p):
        att, dfn, mu, ha = p[:n], p[n:2*n], p[2*n:2*n+L], p[-1]
        lh = mu[l] + ha + att[h] - dfn[a]; la = mu[l] + att[a] - dfn[h]
        eh, ea = np.exp(lh), np.exp(la)
        nll = (w*(eh - x*lh + ea - y*la)).sum() + reg*((att**2).sum() + (dfn**2).sum())
        gh, ga = w*(eh-x), w*(ea-y)
        g = np.zeros_like(p)
        g[:n] = np.bincount(h, gh, n) + np.bincount(a, ga, n) + 2*reg*att
        g[n:2*n] = -np.bincount(a, gh, n) - np.bincount(h, ga, n) + 2*reg*dfn
        g[2*n:2*n+L] = np.bincount(l, gh+ga, L); g[-1] = gh.sum()
        return nll, g
    p0 = np.zeros(2*n+L+1); p0[2*n:2*n+L] = .2; p0[-1] = .2
    p = minimize(f, p0, jac=True, method="L-BFGS-B").x
    att, dfn, mu, ha = p[:n], p[n:2*n], p[2*n:2*n+L], p[-1]
    eh = np.exp(mu[l]+ha+att[h]-dfn[a]); ea = np.exp(mu[l]+att[a]-dfn[h])
    def rho_nll(r):
        t = np.ones_like(x)
        t = np.where((x==0)&(y==0), 1-eh*ea*r, t); t = np.where((x==0)&(y==1), 1+eh*r, t)
        t = np.where((x==1)&(y==0), 1+ea*r, t);   t = np.where((x==1)&(y==1), 1-r, t)
        return -(w*np.log(np.clip(t, 1e-6, None))).sum()
    rho = minimize_scalar(rho_nll, bounds=(-.15,.15), method="bounded").x
    cnt = pd.concat([train.home, train.away]).value_counts()
    return dict(ix=ix, cx=cx, att=att, dfn=dfn, mu=mu, ha=ha, rho=rho, cnt=cnt)

def score_matrix(m, code, home, away):
    h, a, c = m["ix"][home], m["ix"][away], m["cx"][code]
    eh = np.exp(m["mu"][c]+m["ha"]+m["att"][h]-m["dfn"][a]); ea = np.exp(m["mu"][c]+m["att"][a]-m["dfn"][h])
    k = np.arange(MAXG); M = np.outer(poisson.pmf(k,eh), poisson.pmf(k,ea)); r = m["rho"]
    M[0,0] *= 1-eh*ea*r; M[0,1] *= 1+eh*r; M[1,0] *= 1+ea*r; M[1,1] *= 1-r
    M = np.clip(M, 0, None); return M / M.sum()

def markets(M):
    i, j = np.indices(M.shape); t = i+j
    d = {"Thuis wint": M[i>j].sum(), "Uit wint": M[i<j].sum(),
         "Thuis wint of gelijk": M[i>=j].sum(), "Uit wint of gelijk": M[i<=j].sum(),
         "BTTS ja": M[(i>0)&(j>0)].sum(), "BTTS nee": M[(i==0)|(j==0)].sum(),
         "Thuisteam over 1.5": M[i>1].sum(), "Uitteam over 1.5": M[j>1].sum()}
    for l in HC:
        d[f"Thuis {l:+}"] = min(1.0, M[i-j+l>0].sum()); d[f"Uit {l:+}"] = min(1.0, M[j-i+l>0].sum())
    for line in (0.5,1.5,2.5,3.5,4.5,5.5):
        d[f"Over {line}"] = M[t>line].sum(); d[f"Under {line}"] = M[t<line].sum()
    return d

def outcomes(x, y):
    t = x+y
    d = {"Thuis wint": x>y, "Uit wint": x<y, "Thuis wint of gelijk": x>=y, "Uit wint of gelijk": x<=y,
         "BTTS ja": x>0 and y>0, "BTTS nee": x==0 or y==0, "Thuisteam over 1.5": x>1, "Uitteam over 1.5": y>1}
    for l in HC:
        d[f"Thuis {l:+}"] = x-y+l>0; d[f"Uit {l:+}"] = y-x+l>0
    for line in (0.5,1.5,2.5,3.5,4.5,5.5):
        d[f"Over {line}"] = t>line; d[f"Under {line}"] = t<line
    return d

def category(p):
    if p >= .80: return "Zeer zeker"
    if p >= .68: return "Zeker"
    if p >= .56: return "Redelijk"
    if p >= .45: return "Gok"
    return None

def last(team, date, n):
    g = df[((df.home==team)|(df.away==team)) & (df.date<date)].tail(n)
    out = []
    for r in g.itertuples():
        f, a = (r.hg, r.ag) if r.home==team else (r.ag, r.hg)
        out.append((f, a))
    return out
def stats(team, date):
    t = last(team, date, 10); k = len(t)
    return dict(vorm=["W" if f>a else "G" if f==a else "V" for f,a in t[-5:]], n=k,
      voor=round(sum(f for f,a in t)/k,1), tegen=round(sum(a for f,a in t)/k,1),
      btts=sum(f>0 and a>0 for f,a in t), o15=sum(f+a>1 for f,a in t), o25=sum(f+a>2 for f,a in t),
      u25=sum(f+a<3 for f,a in t), u35=sum(f+a<4 for f,a in t),
      nietverloren=sum(f>=a for f,a in t), gewonnen=sum(f>a for f,a in t), gescoord=sum(f>0 for f,a in t))

# ---------- live data ----------
FD = {"PL":"en.1","ELC":"en.2","PD":"es.1","SA":"it.1","BL1":"de.1","FL1":"fr.1","DED":"nl.1","PPL":"pt.1"}
TZ = ZoneInfo("Europe/Amsterdam")

def haal(comp):
    req = urllib.request.Request(f"https://api.football-data.org/v4/competitions/{comp}/matches",
                                 headers={"X-Auth-Token": os.environ["FOOTBALL_DATA_KEY"].strip()})
    for poging in range(3):
        try:
            with urllib.request.urlopen(req, timeout=40) as r: return json.load(r)["matches"]
        except urllib.error.HTTPError as e:
            if e.code in (400, 401, 403):
                sys.exit(f"football-data.org weigert de aanvraag ({e.code}) voor {comp}. Controleer het secret FOOTBALL_DATA_KEY.")
            fout = e
        except Exception as e:
            fout = e
        time.sleep(65)
    sys.exit(f"football-data.org is niet bereikbaar: {fout}")

def koppel(code, matches, hist, namen):
    """Koppel teams van football-data.org aan de namen in de historie: eerst op gespeelde duels, dan op naam."""
    h = hist[hist.code==code]; stem = defaultdict(Counter); teams = {}
    idx = defaultdict(list)
    for x in h[h.date >= h.date.max()-pd.Timedelta(days=120)].itertuples(): idx[(x.date.date(), x.hg, x.ag)].append((x.home, x.away))
    for m in matches:
        for s in ("homeTeam","awayTeam"):
            if m[s].get("id"): teams[m[s]["id"]] = m[s]
        ft = m["score"]["fullTime"]
        if m["status"]=="FINISHED":
            c = idx.get((pd.Timestamp(m["utcDate"]).date(), ft["home"], ft["away"]), [])
            if len(c)==1:
                stem[m["homeTeam"]["id"]][c[0][0]] += 1; stem[m["awayTeam"]["id"]][c[0][1]] += 1
    bekend = set(hist[hist.country==code[:2]].home); uit = {}
    for i,t in teams.items():
        if stem[i]:
            k,n = stem[i].most_common(1)[0]
            if n >= 2 and n >= .7*sum(stem[i].values()): uit[i]=k; continue
        for v in (t.get("name"), t.get("shortName")):
            if not v: continue
            n_ = ALIAS.get(norm(v), norm(v))
            if n_ in bekend: uit[i]=n_; break
            g = difflib.get_close_matches(n_, bekend, 1, .87)
            if g: uit[i]=g[0]; break
        else:
            uit[i] = "nieuw:"+str(i); print("  let op, geen historie gekoppeld voor", t.get("name"))
        namen.setdefault(uit[i], t.get("shortName") or t.get("name"))
    for i,k in uit.items(): namen[k] = teams[i].get("shortName") or teams[i].get("name")
    return uit

def kans_hc(p, s, l):
    e = l if l % 1 else l-.5
    if e < -6.5: return 0
    if e > 6.5: return 1
    return p[f"{s} {e:+}"]

def kaart(p, h, a, H, A):
    sh, sa = stats(h, NU), stats(a, NU)
    def label(k): return k.replace("Thuisteam",H).replace("Uitteam",A).replace("Thuis",H).replace("Uit",A)
    adv = []
    home = p["Thuis wint"] >= p["Uit wint"]
    s, team = (sh, H) if home else (sa, A); side = "Thuis" if home else "Uit"
    win, dc = f"{side} wint", f"{side} wint of gelijk"
    if p[win] >= .56: adv.append((win, f"{team} won {s['gewonnen']} van de laatste {s['n']} wedstrijden."))
    elif p[dc] >= .45: adv.append((dc, f"{team} verloor {s['n']-s['nietverloren']} van de laatste {s['n']} wedstrijden."))
    goal = max(["Over 1.5","Over 2.5","Under 2.5","Under 3.5"], key=lambda k: p[k])
    if p["Over 2.5"] >= .56: goal = "Over 2.5"
    elif p["Under 2.5"] >= .56: goal = "Under 2.5"
    if p[goal] >= .45:
        key = {"Over 1.5":"o15","Over 2.5":"o25","Under 2.5":"u25","Under 3.5":"u35"}[goal]
        txt = {"o15":"minstens 2 goals","o25":"minstens 3 goals","u25":"hooguit 2 goals","u35":"hooguit 3 goals"}[key]
        adv.append((goal, f"Er vielen {txt} in {sh[key]} van de laatste {sh['n']} duels van {H} en {sa[key]} van de {sa['n']} van {A}."))
    fav, dog = ("Thuis","Uit") if home else ("Uit","Thuis"); ft, dt = (H, A) if home else (A, H)
    if p[f"{fav} -1.5"] >= .45: adv.append((f"{fav} -1.5", f"Handicap. {ft} moet met minstens 2 goals verschil winnen."))
    elif p[f"{dog} +1.5"] >= .56: adv.append((f"{dog} +1.5", f"Handicap. {dt} mag met 1 goal verschil verliezen."))
    if p["BTTS ja"] >= .45:
        adv.append(("BTTS ja", f"Beide teams scoorden in {sh['btts']} van de laatste {sh['n']} duels van {H} en {sa['btts']} van de {sa['n']} van {A}."))
    alle = [[label(k), category(v)] for k,v in p.items() if category(v) and not k.startswith(("Thuis +","Thuis -","Uit +","Uit -"))
            and k not in ("BTTS nee","Over 0.5","Under 1.5","Under 4.5","Under 5.5")]
    hc = [[t, [[f"{l/2:+g}", category(kans_hc(p,x,l/2))] for l in range(-14,15) if l]] for x,t in (("Thuis",H),("Uit",A))]
    return sh, sa, adv, alle, hc, label

if __name__ == "__main__":
    hist = load(); namen = {}
    for d in sorted(os.listdir(SRC)):
        for c in LEAGUES:
            p_ = f"{SRC}/{d}/{c}.json"
            if re.fullmatch(r"\d{4}-\d{2}", d) and os.path.exists(p_):
                for m in json.load(open(p_))["matches"]:
                    for t in (m["team1"], m["team2"]):
                        namen[ALIAS.get(norm(t),norm(t))] = t
    live, nieuw = {}, []
    for comp, code in FD.items():
        ms = haal(comp); ids = koppel(code, ms, hist, namen); live[code] = (ms, ids)
        for m in ms:
            ft = m["score"]["fullTime"]
            if m["status"]=="FINISHED" and ft["home"] is not None:
                if m["score"].get("duration","REGULAR") != "REGULAR": continue
                nieuw.append(dict(season="live", code=code, country=code[:2], date=pd.Timestamp(m["utcDate"]).tz_localize(None).normalize(),
                  home=ids[m["homeTeam"]["id"]], away=ids[m["awayTeam"]["id"]], hg=ft["home"], ag=ft["away"]))
        print(comp, "opgehaald:", len(ms)); time.sleep(float(os.environ.get("PAUZE", "7")))
    nieuw = pd.DataFrame(nieuw)
    if len(nieuw):
        start = nieuw.groupby("code").date.min()
        oud = hist[[not (c in start and d >= start[c]-pd.Timedelta(days=2)) for c,d in zip(hist.code, hist.date)]]
        df = pd.concat([oud, nieuw]).sort_values("date").reset_index(drop=True)
    else: df = hist
    nu = pd.Timestamp.now(tz="UTC"); res = []; modellen = {}
    NU = nu.tz_localize(None).normalize()
    for code,(ms,ids) in live.items():
        land = code[:2]
        if land not in modellen:
            tr = df[(df.country==land) & (df.date < NU) & (df.date >= NU-pd.Timedelta(days=1460))]
            modellen[land] = fit(tr, NU, 420, 3.0)
        mod = modellen[land]
        for m in ms:
            t = pd.Timestamp(m["utcDate"])
            if m["status"] not in ("TIMED","SCHEDULED") or not (nu < t < nu+pd.Timedelta(days=10)): continue
            if not m["homeTeam"].get("id") or not m["awayTeam"].get("id"): continue
            h, a = ids[m["homeTeam"]["id"]], ids[m["awayTeam"]["id"]]; H, A = namen[h], namen[a]
            lok = t.tz_convert(TZ); basis = dict(c=LEAGUES[code], d=lok.strftime("%Y-%m-%d"), tijd=lok.strftime("%H:%M") if m["status"]=="TIMED" else "", h=H, a=A)
            if mod["cnt"].get(h,0) < 10 or mod["cnt"].get(a,0) < 10 or code not in mod["cx"]:
                res.append(dict(**basis, weinig=True)); continue
            p = markets(score_matrix(mod, code, h, a))
            sh, sa, adv, alle, hc, label = kaart(p, h, a, H, A)
            hh = df[(((df.home==h)&(df.away==a))|((df.home==a)&(df.away==h)))].tail(5)
            res.append(dict(**basis, sh=sh, sa=sa, hc=hc, alle=alle,
              onderling=[[x.date.strftime("%d-%m-%Y"), namen[x.home], f"{x.hg}-{x.ag}", namen[x.away]] for x in hh.itertuples()][::-1],
              adv=[dict(t=label(k), cat=category(p[k]), why=w, zwak=k=="BTTS ja") for k,w in adv]))
    res.sort(key=lambda x:(x["d"], x["tijd"]))
    os.makedirs("site", exist_ok=True)
    json.dump(res, open("site/wedstrijden.json","w"), ensure_ascii=False, separators=(",",":"))
    shutil.copy("index.html", "site/index.html")
    print("klaar:", len(res), "wedstrijden")

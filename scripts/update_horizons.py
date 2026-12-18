#!/usr/bin/env python3
"""
Recession Monitor — probabilidad de recesión en EE. UU. por plazos (pestaña «Por plazos»)

Sale del estudio «Probabilidad de recesión y sectores» (13-dic-2026). No entra en
ningún score: los scores son puntuaciones de 0 a 100; esto son probabilidades.

Qué predice: que EMPIECE una recesión del NBER en los próximos 12, 24 y 36 meses, y
en 5 años. Un logit por plazo, con pocas variables elegidas por teoría (curva, subidas
de la Fed, tipo real, crédito, petróleo, paro, vivienda, bolsa) y penalización L2 suave:
solo hay 9 recesiones desde 1960.

Lectura central = media de dos versiones: la ajustada con todo el histórico (1960 en
adelante) y la recalibrada a 1985 en adelante. Los 5 años salen de componer los tres
primeros (modelo) con el riesgo histórico anual en los años 4 y 5.

Reglas
  * El mes en curso (y el anterior, si FRED aún no ha publicado la media mensual) se
    rellena con datos diarios: la lectura se mueve a diario.
  * «Fuera de muestra» = lo que el modelo habría dicho en cada mes con lo que se sabía
    entonces de las recesiones. Usa datos revisados, no los publicados en su día.
  * Si falla una fuente necesaria, el script sale con error y la web conserva el
    horizons.json anterior. El JSON se escribe con allow_nan=False.

Salida: docs/horizons.json
"""

import io, os, json, sys, zipfile
import datetime as dt

import numpy as np
import pandas as pd

from update_tech import http_get, retry, fred, yf_batch, clean, rnd, spans

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get('RM_OUT') or os.path.join(HERE, '..', 'docs')
PREV = os.path.join(HERE, '..', 'docs', 'horizons.json')
NOW = dt.datetime.now(dt.timezone.utc)

FRENCH = 'https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip'
INICIO = '1960-01-01'
RETRASO_NBER = 12        # el NBER fecha con retraso: etiquetas cerradas hasta 12 meses antes del último dato
FFILL_MAX = 3            # meses que se arrastra un dato mensual aún no publicado (paro, IPC, permisos)

MODELOS = {
    12: ['spread', 'ff_var12', 'credito_var6', 'petroleo_shock12', 'paro_brecha12', 'bolsa_6m'],
    24: ['spread_med12', 'tipo_real', 'ff_var24', 'petroleo_shock12', 'permisos_a'],
    36: ['spread_min24', 'tipo_real', 'paro_vs_10a', 'permisos_a'],
}
L2 = 2.0

# nombre, unidad, decimales, factor para mostrar (los logaritmos, en %)
VARS = {
    'spread': ('Curva 10 años − 3 meses', ' pp', 2, 1),
    'spread_med12': ('Curva 10 años − 3 meses, media de 12 meses', ' pp', 2, 1),
    'spread_min24': ('Curva 10 años − 3 meses, mínimo de 24 meses', ' pp', 2, 1),
    'ff_var12': ('Subidas de la Fed en 12 meses', ' pp', 2, 1),
    'ff_var24': ('Subidas de la Fed en 24 meses', ' pp', 2, 1),
    'tipo_real': ('Tipo real de la Fed (menos IPC subyacente)', ' pp', 2, 1),
    'credito_var6': ('Diferencial de crédito Baa, cambio en 6 meses', ' pp', 2, 1),
    'petroleo_shock12': ('Petróleo por encima de su máximo de 3 años', '%', 1, 'log'),
    'paro_brecha12': ('Paro sobre su mínimo de 12 meses', ' pp', 2, 1),
    'paro_vs_10a': ('Paro frente a su media de 10 años', ' pp', 2, 1),
    'permisos_a': ('Permisos de vivienda, interanual', '%', 1, 'log'),
    'bolsa_6m': ('Bolsa de EE. UU. en 6 meses', '%', 1, 'log'),
}


# ══════════════════════════════════════════════════════════════════════════════
# DATOS
# ══════════════════════════════════════════════════════════════════════════════

def need(s, what):
    if s is None or len(s) == 0:
        raise RuntimeError(f'falta {what}')
    return s


def french():
    """Rentabilidad mensual de la bolsa de EE. UU. con dividendos (CRSP, Kenneth French), o None."""
    def get():
        z = zipfile.ZipFile(io.BytesIO(http_get(FRENCH, timeout=90)))
        rows = {}
        for ln in z.read(z.namelist()[0]).decode('latin-1').splitlines():
            p = [x.strip() for x in ln.split(',')]
            if len(p) == 5 and len(p[0]) == 6 and p[0].isdigit():      # 6 cifras = mes (las de 4 son años)
                rows[pd.to_datetime(p[0], format='%Y%m')] = (float(p[1]) + float(p[4])) / 100
        if len(rows) < 600:
            raise ValueError(f'solo {len(rows)} meses')
        return pd.Series(rows).sort_index()
    return retry(get, 'Kenneth French')


def market():
    """Índice mensual de la bolsa: CRSP prolongado con el S&P 500. Sin CRSP, S&P 500 solo."""
    C, _ = yf_batch(['^GSPC'], 'max')
    spx = need(C, 'S&P 500 (Yahoo)')['^GSPC'].dropna()
    m = spx.resample('MS').last()
    ry = m.pct_change().dropna()
    r = french()
    src = 'CRSP (Kenneth French) y S&P 500'
    if r is None:
        r, src = ry, 'S&P 500 (sin CRSP)'
    else:
        r = pd.concat([r, ry[ry.index > r.index[-1]]])
    return (1 + r).cumprod(), spx.index[-1], src


def load():
    monthly = {'usrec': 'USREC', 'gs10': 'GS10', 'tb3': 'TB3MS', 'ff': 'FEDFUNDS', 'core': 'CPILFESL',
               'baa': 'BAA', 'unrate': 'UNRATE', 'permit': 'PERMIT', 'wti': 'WTISPLC'}
    p = pd.DataFrame({k: need(fred(sid, '1945-01-01'), sid) for k, sid in monthly.items()})
    desde = str((NOW - dt.timedelta(days=200)).date())
    daily = {k: need(fred(sid, desde), sid) for k, sid in
             {'gs10': 'DGS10', 'tb3': 'DTB3', 'ff': 'DFF', 'wti': 'DCOILWTICO', 'baa10': 'BAA10Y'}.items()}
    mkt, mkt_date, mkt_src = market()
    return p, daily, mkt, mkt_date, mkt_src


def fill_tail(p, daily, mkt, today):
    """Añade los meses que faltan hasta hoy y los rellena con la media de los datos diarios."""
    cur = pd.Timestamp(today.year, today.month, 1)
    p = p.reindex(pd.date_range(p.index[0], max(cur, p.index[-1]), freq='MS'))
    p['mkt'] = mkt.reindex(p.index)

    def month_mean(s, m):
        x = s[(s.index >= m) & (s.index < m + pd.DateOffset(months=1))]
        if len(x):
            return float(x.mean())
        # primer día del mes sin dato todavía: vale el último, si es reciente
        prev = s[s.index < m]
        return float(prev.iloc[-1]) if m == cur and len(prev) and (pd.Timestamp(today) - prev.index[-1]).days <= 15 else np.nan

    for m in p.index[-4:]:
        for c in ('gs10', 'tb3', 'ff', 'wti'):
            if pd.isna(p.at[m, c]):
                p.at[m, c] = month_mean(daily[c], m)
        if pd.isna(p.at[m, 'baa']):
            p.at[m, 'baa'] = p.at[m, 'gs10'] + month_mean(daily['baa10'], m)
    for c in ('unrate', 'core', 'permit'):
        p[c] = p[c].ffill(limit=FFILL_MAX)
    return p


def features(p):
    x = pd.DataFrame(index=p.index)
    x['spread'] = p['gs10'] - p['tb3']
    x['spread_med12'] = x['spread'].rolling(12).mean()
    x['spread_min24'] = x['spread'].rolling(24).min()
    x['ff_var12'] = p['ff'] - p['ff'].shift(12)
    x['ff_var24'] = p['ff'] - p['ff'].shift(24)
    x['tipo_real'] = p['ff'] - 100 * (p['core'] / p['core'].shift(12) - 1)
    cr = p['baa'] - p['gs10']
    x['credito_var6'] = cr - cr.shift(6)
    x['paro_brecha12'] = p['unrate'] - p['unrate'].rolling(12).min()
    x['paro_vs_10a'] = p['unrate'] - p['unrate'].rolling(120).mean()
    x['permisos_a'] = np.log(p['permit'] / p['permit'].shift(12))
    lw = np.log(p['wti'])
    x['petroleo_shock12'] = (lw - lw.shift(1).rolling(36).max()).clip(lower=0).rolling(12).max()
    x['bolsa_6m'] = np.log(p['mkt'] / p['mkt'].shift(6))
    x['usrec'] = p['usrec']
    return x[x.index >= INICIO]


# ══════════════════════════════════════════════════════════════════════════════
# MODELO
# ══════════════════════════════════════════════════════════════════════════════

def starts(u):
    u = u.dropna()
    return u.index[(u == 1) & (u.shift(1) == 0)]


def labels(u, h):
    """1 si empieza una recesión en t+1..t+h. NaN si la ventana no está cerrada o si t ya es recesión."""
    ini, last_ok = starts(u), u.dropna().index[-1] - pd.DateOffset(months=RETRASO_NBER)
    y = pd.Series(np.nan, index=u.index)
    for t, v in u.items():
        end = t + pd.DateOffset(months=h)
        if v == 0 and end <= last_ok:
            y[t] = float(((ini > t) & (ini <= end)).any())
    return y


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -35, 35)))


def fit(X, y, l2):
    """Logit con penalización L2 (sin penalizar la constante), por Newton. Variables estandarizadas."""
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd == 0, 1, sd)
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    R = np.diag([0.0] + [l2] * X.shape[1])
    nll = lambda b: np.logaddexp(0, Z @ b).sum() - y @ (Z @ b) + 0.5 * b @ R @ b
    b = np.zeros(Z.shape[1])
    b[0] = np.log((y.mean() + 1e-3) / (1 - y.mean() + 1e-3))
    for _ in range(100):
        p = sigmoid(Z @ b)
        g = Z.T @ (p - y) + R @ b
        H = (Z * (p * (1 - p))[:, None]).T @ Z + R + 1e-9 * np.eye(len(b))
        step, k = np.linalg.solve(H, g), 1.0
        while nll(b - k * step) > nll(b) + 1e-12 and k > 1e-6:
            k /= 2
        b = b - k * step
        if np.abs(k * step).max() < 1e-9:
            return b, mu, sd
    raise RuntimeError('el logit no converge')


def predict(m, X):
    b, mu, sd = m
    return sigmoid(b[0] + ((X - mu) / sd) @ b[1:])


def auc(p, y):
    r = pd.Series(p).rank().values
    n1, n0 = int(y.sum()), int((1 - y).sum())
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def horizon(x, h):
    vs = MODELOS[h]
    y = labels(x['usrec'], h)
    tr = x[vs].assign(y=y).dropna()
    full = fit(tr[vs].values, tr['y'].values, L2)

    # fuera de muestra desde 1985: se reajusta cada enero solo con ventanas ya cerradas
    oos, m = pd.Series(np.nan, index=x.index), None
    for t in x.index[x.index >= '1985-01-01']:
        if m is None or t.month == 1:
            ent = tr[tr.index <= t - pd.DateOffset(months=h)]
            if ent['y'].sum() >= 3:
                m = fit(ent[vs].values, ent['y'].values, L2)
        row = x.loc[t, vs]
        if m is not None and not row.isna().any():
            oos[t] = predict(m, row.values.astype(float)[None, :])[0]
    ev = pd.DataFrame({'p': oos, 'y': y}).dropna()

    # recalibración a 1985 en adelante (Platt)
    cal = fit(logit(ev['p'].values)[:, None], ev['y'].values, 0.0)
    calibrate = lambda p: predict(cal, logit(np.asarray(p))[:, None])

    ok = x[vs].dropna()
    p_full = pd.Series(predict(full, ok.values), index=ok.index)
    p_cal = pd.Series(calibrate(p_full.values), index=ok.index)
    last = ok.index[-1]
    z = (ok.loc[last].values - full[1]) / full[2]
    e, base = ev['p'].values, ev['y'].mean()
    return {
        'full': p_full, 'cal': p_cal, 'central': (p_full + p_cal) / 2, 'oos': oos.dropna(),
        'month': last,
        'drivers': [{'key': v, 'value': float(ok.at[last, v]), 'contrib': float(full[0][i + 1] * z[i])}
                    for i, v in enumerate(vs)],
        'stats': {'auc': rnd(auc(e, ev['y'].values), 2),
                  'brier': rnd(((e - ev['y'].values) ** 2).mean(), 3),
                  'brier_base': rnd(((base - ev['y'].values) ** 2).mean(), 3),
                  'brier_cal': rnd(((calibrate(e) - ev['y'].values) ** 2).mean(), 3),
                  'n': len(tr), 'starts_in_window': int(tr['y'].sum())},
    }


def base_rate(u):
    """Riesgo de que empiece una recesión en un año cualquiera: media de 1960+ y 1985+."""
    end = pd.Timestamp(u.dropna().index[-1].year - 1, 12, 1)
    ini, out = starts(u), []
    for a in ('1960-01-01', '1985-01-01'):
        a = pd.Timestamp(a)
        n = ((ini >= a) & (ini <= end)).sum()
        out.append(1 - np.exp(-n / ((end - a).days / 365.25)))
    return float(np.mean(out))


def build(p, daily, mkt, mkt_date, mkt_src, today=None):
    today = today or NOW.date()
    x = features(fill_tail(p, daily, mkt, today))
    R = {h: horizon(x, h) for h in MODELOS}
    months = {r['month'] for r in R.values()}
    if len(months) > 1:
        raise RuntimeError(f'los plazos no acaban en el mismo mes: {sorted(str(m.date()) for m in months)}')

    ha = base_rate(x['usrec'])
    C = pd.DataFrame({h: R[h]['central'] for h in MODELOS}).dropna().cummax(axis=1)   # el plazo largo no puede ser menor
    C[60] = 1 - (1 - C[36]) * (1 - ha) ** 2
    now = C.iloc[-1]
    exp = C[x['usrec'].reindex(C.index).fillna(0) == 0]       # en recesión la pregunta no tiene sentido

    res = {'schema': 1, 'timestamp': NOW.strftime('%Y-%m-%dT%H:%M:%SZ'), 'as_of': str(mkt_date.date()),
           'month': str(C.index[-1].date()), 'market_source': mkt_src,
           'base': {'annual': rnd(ha * 100, 1), 'p60': rnd((1 - (1 - ha) ** 5) * 100, 1)},
           'recessions': spans(x['usrec'].dropna()), 'horizons': {}}
    for h in (12, 24, 36, 60):
        back = lambda n: rnd(C[h].iloc[-1 - n] * 100, 1)
        o = {'prob': rnd(now[h] * 100, 1), 'm3': back(3), 'm6': back(6), 'm12': back(12),
             'history': [[str(d.date()), rnd(v * 100, 1)] for d, v in exp[h].items()]}
        if h in R:
            r = R[h]
            lo, hi = sorted([r['full'].iloc[-1], r['cal'].iloc[-1]])
            o.update(low=rnd(lo * 100, 1), high=rnd(hi * 100, 1), stats=r['stats'],
                     oos=[[str(d.date()), rnd(v * 100, 1)] for d, v in r['oos'].items()
                          if x.at[d, 'usrec'] != 1],
                     drivers=[])
            for d in sorted(r['drivers'], key=lambda d: -d['contrib']):
                name, unit, dec, f = VARS[d['key']]
                val = (np.exp(d['value']) - 1) * 100 if f == 'log' else d['value']
                o['drivers'].append({'key': d['key'], 'name': name, 'unit': unit, 'decimals': dec,
                                     'value': rnd(val, dec), 'contrib': rnd(d['contrib'], 2)})
        res['horizons'][str(h)] = o
    return res


def main():
    print('Modelo por plazos: descarga')
    res = build(*load())
    try:
        with open(PREV, encoding='utf-8') as fh:
            days = json.load(fh).get('daily', [])
    except (OSError, ValueError):
        days = []
    row = [res['as_of']] + [res['horizons'][h]['prob'] for h in ('12', '24', '36', '60')]
    res['daily'] = sorted([d for d in days if d[0] != row[0]] + [row])
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, 'horizons.json')
    with open(path + '.tmp', 'w', encoding='utf-8') as fh:
        json.dump(clean(res), fh, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    os.replace(path + '.tmp', path)
    print('  ✓', os.path.normpath(path), '·', res['as_of'], '·',
          ' · '.join(f"{h} m {o['prob']}%" for h, o in res['horizons'].items()))


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print(f'✗ modelo por plazos: {type(e).__name__}: {e}')
        sys.exit(1)

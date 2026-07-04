import pandas as pd, numpy as np, warnings, glob
warnings.filterwarnings('ignore')

returns    = pd.read_csv('returns_clean.csv', index_col=0, parse_dates=True)
TRAIN_END='2019-12-31'; TEST_START='2020-01-01'; ANN=252
FAST=63; SLOW=126; DON=20; VOL_W=60; TV=0.15; ML=2.0; SPX_VOL_W=21; COST=0.0025

aux_file = sorted(glob.glob('DataTables Updated thru *.xlsx'))[-1]
aux = pd.read_excel(aux_file,
                    sheet_name='EQUITY INDICES', index_col=0, parse_dates=True)
spx_ret = np.log(aux['SPX INDEX'].dropna() / aux['SPX INDEX'].dropna().shift(1)).dropna()

# Build final pre-TC weights (trend strength + vol filter)
p = returns.cumsum()
es = np.sign(p.ewm(span=FAST,adjust=False).mean() - p.ewm(span=SLOW,adjust=False).mean())
mx = p.rolling(DON,min_periods=DON).max().shift(1)
mn = p.rolling(DON,min_periods=DON).min().shift(1)
raw = pd.DataFrame(np.nan, index=p.index, columns=p.columns)
raw[p>mx]=1.; raw[p<mn]=-1.
ds = raw.ffill().fillna(0.)
diff = p.ewm(span=FAST,adjust=False).mean() - p.ewm(span=SLOW,adjust=False).mean()
vn = (returns.rolling(SLOW,min_periods=SLOW//2).std()
             .mul(np.sqrt(SLOW)).replace(0,np.nan).ffill())
ets = np.tanh(diff/vn)
comb = (ets+ds)/2
v = returns.rolling(VOL_W).std()*np.sqrt(ANN); v=v.replace(0,np.nan)
w = comb*TV/v; w=w.clip(-ML,ML)
w = w.div(np.sqrt(returns.notna().sum(axis=1).clip(lower=1)), axis=0)
spx_v = spx_ret.rolling(SPX_VOL_W).std()*np.sqrt(ANN)
sv = spx_v.shift(1).reindex(w.index).ffill().fillna(TV)
scale = (TV/sv).clip(upper=1.)
w_final = w.mul(scale, axis=0)

def run_backtest(weights_raw, freq='ME', threshold=0.0):
    rebal = weights_raw.resample(freq).last()
    if threshold > 0:
        rows=[]; prev=pd.Series(0.0, index=weights_raw.columns)
        for date in rebal.index:
            target = rebal.loc[date]
            chg = (target - prev).abs()
            new = prev.copy(); new[chg > threshold] = target[chg > threshold]
            rows.append(new); prev = new
        rebal = pd.DataFrame(rows, index=rebal.index)
    rebal_s = rebal.copy()
    rebal_s.index = rebal.index + pd.offsets.BDay(1)
    wd = rebal_s.reindex(returns.index, method='ffill').fillna(0.)
    strat = (wd * returns).sum(axis=1)
    to = wd.diff().abs().sum(axis=1)
    avg_monthly_to = to.resample('ME').sum().mean()
    ann_cost = avg_monthly_to * 12 * COST
    return strat, avg_monthly_to, ann_cost

def sh(s):
    s=s.dropna(); r=s.mean()*ANN; v=s.std()*np.sqrt(ANN)
    return r/v if v>0 else 0

def sh_net(s, ann_cost):
    s=s.dropna(); r=s.mean()*ANN - ann_cost; v=s.std()*np.sqrt(ANN)
    return r/v if v>0 else 0

def maxdd(s):
    s=s.dropna(); cum=np.exp(s.cumsum())
    return (cum/cum.cummax()-1).min()

# ── Rebalancing frequency ──────────────────────────────────────────────────────
print('='*95)
print('REBALANCING FREQUENCY  (threshold=0, cost=25bps)')
print('='*95)
hdr = '{:<22}  {:>12}  {:>11}  {:>13}  {:>12}  {:>10}  {:>9}'
print(hdr.format('Frequency','Sh Train(G)','Sh Test(G)','Sh Train(Net)','Sh Test(Net)','Mo. TO','Ann Cost'))
print('-'*95)

freqs = [
    ('Weekly',          'W-FRI'),
    ('Bi-weekly',       '2W-FRI'),
    ('Monthly (now)',   'ME'),
    ('Bi-monthly',      '2ME'),
    ('Quarterly',       'QE'),
    ('Semi-annual',     '2QE'),
]
row = '{:<22}  {:>12.3f}  {:>11.3f}  {:>13.3f}  {:>12.3f}  {:>10.1%}  {:>9.2%}'
for label, freq in freqs:
    try:
        strat, avg_to, ann_cost = run_backtest(w_final, freq, 0.0)
        tr = strat.loc[:TRAIN_END]; te = strat.loc[TEST_START:]
        print(row.format(label, sh(tr), sh(te), sh_net(tr,ann_cost), sh_net(te,ann_cost), avg_to, ann_cost))
    except Exception as e:
        print(f'{label:<22}  ERROR: {e}')

# ── Rebalancing buffer / threshold ────────────────────────────────────────────
print()
print('='*95)
print('REBALANCING BUFFER  (monthly frequency, cost=25bps)')
print('='*95)
print(hdr.format('Threshold','Sh Train(G)','Sh Test(G)','Sh Train(Net)','Sh Test(Net)','Mo. TO','Ann Cost'))
print('-'*95)

for thr in [0.0, 0.01, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20]:
    strat, avg_to, ann_cost = run_backtest(w_final, 'ME', thr)
    tr = strat.loc[:TRAIN_END]; te = strat.loc[TEST_START:]
    label = f'{thr:.0%}'
    print(row.format(label, sh(tr), sh(te), sh_net(tr,ann_cost), sh_net(te,ann_cost), avg_to, ann_cost))

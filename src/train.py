"""Compare short-term CPU forecasts on strictly separated chronological blocks."""
import argparse
import csv
import json
from pathlib import Path
import sqlite3
import time
import random

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ('cpu_pct', 'cpu_mhz', 'package_c', 'ram_pct', 'processes',
            'ctx_per_s', 'read_Bps', 'write_Bps', 'rx_Bps', 'tx_Bps', 'load_1m')
HISTORY = 60
SEED = 42


def read_raw(db, cutoff):
    conn = sqlite3.connect(db.resolve().as_uri()+'?mode=ro', uri=True)
    try:
        rows = conn.execute(f"SELECT utc_ms, session, {','.join(FEATURES)} FROM samples "
                            "WHERE utc_ms <= ? ORDER BY utc_ms", (cutoff,)).fetchall()
    finally:
        conn.close()
    return np.asarray(rows, dtype=np.float64)


def read_splits(folder):
    blocks = []
    keys = ('utc_ms','session',*FEATURES)
    for name in ('train','valid','test'):
        with (folder/(name+'.csv')).open(newline='', encoding='utf-8-sig') as f:
            rows = csv.DictReader(f)
            block = np.array([[float(r[k]) if r[k] else np.nan for k in keys] for r in rows])
        if not len(block) or not np.isfinite(block[:,:2]).all() or np.any(np.diff(block[:,0])<=0):
            raise ValueError(f'Empty, invalid or unordered split: {name}')
        if blocks and block[0,0] <= blocks[-1][-1,0]:
            raise ValueError(f'Overlapping split: {name}')
        blocks.append(block)
    return blocks


def windows(rows, horizon):
    # A valid window includes the complete prediction gap, even though only the
    # target is read from the future. All indices below refer to one split.
    length = HISTORY + horizon
    if len(rows) < length:
        raise ValueError("Insufficient raw rows in split")
    dt = np.diff(rows[:, 0])
    bad = (np.diff(rows[:, 1]) != 0) | (dt < 750) | (dt > 1250)
    breaks = np.r_[0, np.cumsum(bad)]
    start = np.arange(len(rows)-length+1)
    origin = start + HISTORY-1
    target = origin + horizon
    valid = ((breaks[target] == breaks[start]) &
             (np.abs(rows[target,0]-rows[origin,0]-horizon*1000) <= 300) &
             np.isfinite(rows[target,2]))
    if not valid.any():
        raise ValueError("No continuous windows in this split")
    return start[valid], origin[valid], target[valid]


def split_raw(rows, test_start):
    n = len(rows)
    if test_start:
        boundary = np.searchsorted(rows[:,0], test_start)
        return np.split(rows, [int(.8*boundary),boundary])
    return np.split(rows, [int(.70*n),int(.85*n)])


def prepare(blocks, horizon):
    with np.errstate(invalid='ignore'):
        med = np.array([np.median(x[np.isfinite(x)]) if np.isfinite(x).any() else 0
                        for x in blocks[0][:,2:].T])
    batches = []
    for rows in blocks:
        start, origin, target = windows(rows, horizon)
        data = np.where(np.isfinite(rows[:,2:]),rows[:,2:],med)
        data[:,5:10] = np.log1p(np.maximum(data[:,5:10],0))
        # Tabular features are computed at the forecast origin.
        cols = [data[origin-lag] for lag in (0,1,4,9,29,59)]
        for width in (5,15,60):
            hist = np.lib.stride_tricks.sliding_window_view(data,width,axis=0)[origin-width+1]
            cols.extend([hist.mean(axis=2),hist.std(axis=2)])
        if not batches:
            mu = data.mean(axis=0)
            scale = data.std(axis=0)
            scale[scale < 1e-6] = 1
        seq = ((data-mu)/scale).clip(-8,8).astype('float32')
        batches.append(dict(x=np.column_stack(cols), y=rows[target,2],
                            seq=seq, starts=start, times=rows[target,0].astype('int64'),
                            last=data[origin,0], rolling=cols[6][:,0]))
    return batches


def lstm(batches, epochs):
    import torch
    from torch import nn
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    train, val, test = batches
    mean, sd = train['y'].mean(), max(train['y'].std(),1e-6)
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = nn.LSTM(len(FEATURES),32,batch_first=True)
            self.out = nn.Linear(32,1)
        def forward(self,x):
            return self.out(self.rnn(x)[0][:,-1])[:,0]
    net = Net()
    optimizer = torch.optim.AdamW(net.parameters(),lr=.003)
    def inputs(b, idx):
        return torch.from_numpy(b['seq'][b['starts'][idx,None]+np.arange(HISTORY)])
    @torch.no_grad()
    def predict(b):
        net.eval()
        return np.clip(np.concatenate([net(inputs(b,idx)).numpy() for idx in
                       np.array_split(np.arange(len(b['y'])),1+len(b['y'])//512)])*sd+mean,0,100)
    best, step, state = float('inf'),0,None
    y = torch.tensor((train['y']-mean)/sd,dtype=torch.float32)
    rng = np.random.default_rng(SEED)
    for ep in range(1,epochs+1):
        net.train()
        order = rng.permutation(len(y))
        for pos in range(0,len(y),64):
            ix=order[pos:pos+64]
            optimizer.zero_grad()
            loss=nn.functional.smooth_l1_loss(net(inputs(train,ix)),y[ix])
            loss.backward()
            optimizer.step()
        mae = np.abs(predict(val)-val['y']).mean()
        if mae < best:
            best, step = mae, ep
            state = {k:v.detach().clone() for k,v in net.state_dict().items()}
        elif ep-step >= 4:
            break
    net.load_state_dict(state)
    return [predict(val),predict(test)],step


def fit(batches,epochs):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBRegressor
    train, val, test = batches
    preds = {'Train mean':[np.full_like(b['y'], train['y'].mean()) for b in (val,test)],
             'Train median':[np.full_like(b['y'], np.median(train['y'])) for b in (val,test)],
             'Persistence':[b['last'] for b in (val,test)],
             'Moving average (5s)':[b['rolling'] for b in (val,test)]}
    models = {
        'Linear regression':make_pipeline(StandardScaler(),LinearRegression()),
        'Random forest':RandomForestRegressor(n_estimators=100,min_samples_leaf=6,
                                               max_depth=10,n_jobs=2,random_state=SEED),
        'XGBoost':XGBRegressor(n_estimators=100,max_depth=3,learning_rate=.05,
                               subsample=.9,n_jobs=2,random_state=SEED)}
    for name, model in models.items():
        model.fit(train['x'],train['y'])
        preds[name]=[np.clip(model.predict(b['x']),0,100) for b in (val,test)]
    preds['LSTM'],step=lstm(batches,epochs)
    return preds,step


def run(args):
    random.seed(SEED)
    np.random.seed(SEED)
    if args.csv_dir is not None:
        blocks = read_splits(args.csv_dir)
        rows = np.concatenate(blocks)
        args.test_start = int(blocks[2][0,0])
    else:
        rows = read_raw(args.db,args.cutoff or int(time.time()*1000))
        blocks = split_raw(rows,args.test_start)
    batches=prepare(blocks,args.horizon)
    print('Training on',len(batches[0]['y']),'windows. Horizon:',args.horizon,'seconds.',flush=True)
    preds,step=fit(batches,args.epochs)
    args.out.mkdir(exist_ok=False,parents=True)
    info = dict(raw=len(rows),sessions=len(np.unique(rows[:,1])),history=HISTORY,
                horizon=args.horizon,cutoff=int(rows[-1,0]),test_start=args.test_start,
                split_rows=list(map(len,blocks)),windows=[len(b['y']) for b in batches],
                lstm_epoch=step,seed=SEED,features=FEATURES)
    print('Raw rows:', info['split_rows'], 'Windows:',info['windows'], 'Best LSTM epoch:',step)
    print('Split      Model                   MAE    RMSE      R2')
    (args.out/'run.json').write_text(json.dumps(info,indent=2)+'\n')
    with (args.out/'metrics.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['split','model','n','mae_pp','rmse_pp','r2'])
        for j,(split,b) in enumerate(zip(('validation','test'),batches[1:])):
            y=b['y']
            for name,p in preds.items():
                diff = np.asarray(p[j],float)-y
                if not np.isfinite(diff).all():
                    raise ValueError(name)
                mae,rmse = np.abs(diff).mean(),np.sqrt(np.mean(diff**2))
                r2=1-rmse**2/y.var() if y.var()>0 else float('nan')
                writer.writerow([split,name,len(y),round(mae,6),round(rmse,6),round(r2,6)])
                print(f'{split:10} {name:20} {mae:6.2f} {rmse:6.2f} {r2:7.3f}')
            with (args.out/f'{split}_predictions.csv').open('w',newline='') as g:
                w=csv.writer(g)
                w.writerow(['target_utc_ms','actual',*preds])
                w.writerows(zip(b['times'],y,*(p[j] for p in preds.values())))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    source=p.add_mutually_exclusive_group()
    source.add_argument('--db',type=Path,help='Optional SQLite source instead of CSVs')
    source.add_argument('--csv-dir',type=Path,help='Read train.csv, valid.csv and test.csv (default: data/processed)')
    p.add_argument('--cutoff',type=int)
    p.add_argument('--test-start',type=int)
    p.add_argument('--horizon',type=int,choices=(1,5,10,30),default=5)
    p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--out',type=Path,default=ROOT/'results'/time.strftime('run-%Y%m%d-%H%M%S'))
    args=p.parse_args()
    if args.epochs<1 or args.out.exists():
        p.error('Use positive epochs and a fresh output directory.')
    if args.csv_dir and (args.test_start is not None or args.cutoff is not None):
        p.error('CSV files already define split boundaries and cutoff.')
    if args.csv_dir is None and args.db is None:
        if args.cutoff is not None or args.test_start is not None:
            args.db = ROOT/'data/raw/cpu.sqlite3'
        else:
            args.csv_dir = ROOT/'data/processed'
    run(args)
    print('Results:',args.out)

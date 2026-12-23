"""Export complete CPU rows in chronological order. The collector can stay online."""
import argparse
import csv
import json
from pathlib import Path
import sqlite3
import tempfile
import os

ROOT = Path(__file__).resolve().parents[1]
NAMES = ('train', 'valid', 'test')


def export(db, out, cutoff=None, test_start=None, sizes=None, refresh=False):
    con = sqlite3.connect(db.resolve().as_uri()+'?mode=ro', uri=True)
    try:
        con.execute('BEGIN')
        if cutoff is None:
            cutoff = con.execute('SELECT max(utc_ms) FROM samples').fetchone()[0]
        n = con.execute('SELECT count(*) FROM samples WHERE utc_ms<=?',(cutoff,)).fetchone()[0]
        if sizes is not None:
            if len(sizes)!=3 or sum(sizes)!=n:
                raise ValueError("Recorded split sizes differ from available data")
            a,b=sizes[0],sizes[0]+sizes[1]
        elif test_start is None:
            a,b = int(.70*n),int(.85*n)
        else:
            b = con.execute('SELECT count(*) FROM samples WHERE utc_ms<=? AND utc_ms<?',
                            (cutoff,test_start)).fetchone()[0]
            a = int(.80*b)
        if not 0 < a < b < n:
            raise ValueError('More samples or a different split boundary are required.')
        cur = con.execute('SELECT * FROM samples WHERE utc_ms<=? ORDER BY utc_ms', (cutoff,))
        header = [c[0] for c in cur.description]
        out.parent.mkdir(parents=True,exist_ok=True)
        if out.is_symlink():
            raise ValueError('Refusing symlink output')
        if out.exists():
            if not refresh:
                raise FileExistsError(f'{out} exists. Use --refresh to replace the three CSVs.')
            expected={name+'.csv' for name in NAMES}
            if any(p.is_symlink() or not p.is_file() or p.name not in expected for p in out.iterdir()):
                raise ValueError('Unexpected files in output folder. No changes made.')
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            folder=Path(tmp)
            last=-1
            for name,size in zip(NAMES,(a,b-a,n-b)):
                with (folder/(name+'.csv')).open('x',newline='',encoding='utf-8') as f:
                    w=csv.writer(f)
                    w.writerow(header)
                    for _ in range(size):
                        row=next(cur)
                        if row[0]<=last:
                            raise ValueError('Duplicate timestamp')
                        last=row[0]
                        w.writerow(row)
                print(name,size)
            if cur.fetchone() is not None:
                raise ValueError('Unexpected trailing samples')
            if out.exists():
                # All three outputs are complete before touching the previous snapshot.
                with tempfile.TemporaryDirectory(dir=out.parent) as backup:
                    previous = Path(backup)
                    for path in out.iterdir():
                        os.link(path, previous/path.name)
                    try:
                        for name in NAMES:
                            filename=name+'.csv'
                            (folder/filename).replace(out/filename)
                    except BaseException:
                        for path in previous.iterdir():
                            path.replace(out/path.name)
                        raise
            else:
                folder.rename(out)
        print('Rows:', n, 'Columns:', len(header), 'Cutoff:', last, 'Folder:', out)
    finally:
        con.close()


if __name__ == '__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db',type=Path,default=ROOT/'data/raw/cpu.sqlite3')
    p.add_argument('--out',type=Path,default=ROOT/'data/processed')
    p.add_argument('--refresh',action='store_true',help='Replace existing train, valid and test files')
    p.add_argument('--run',type=Path,help='Reuse cutoff and split of an existing run.json')
    args=p.parse_args()
    meta=json.loads(args.run.read_text()) if args.run else {}
    export(args.db,args.out,meta.get('cutoff'),meta.get('test_start'),meta.get("split_rows"),args.refresh)

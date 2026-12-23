from pathlib import Path
import sqlite3
import tempfile
import unittest

from src.collection.collect import setup
from src.export_csv import export
from src.train import read_splits, prepare


class TestCSV(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/'processed'
            db = Path(tmp)/'db'
            con = sqlite3.connect(db)
            sql = setup(con, 8)
            con.executemany(sql, ((i*1000,1,1,i%100,*([0]*20)) for i in range(1000)))
            con.commit()
            con.close()
            export(db,folder)
            self.assertEqual({p.name for p in folder.iterdir()}, {'train.csv','valid.csv','test.csv'})
            parts=read_splits(folder)
            self.assertEqual(list(map(len,parts)),[700,150,150])
            self.assertEqual([len(b['y']) for b in prepare(parts,5)],[636,86,86])
            with self.assertRaises(FileExistsError):
                export(db,folder)
            export(db,folder,refresh=True)
            with (folder/'valid.csv').open('wb') as f:
                f.write((folder/'train.csv').read_bytes())
            with self.assertRaises(ValueError):
                read_splits(folder)

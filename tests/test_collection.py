import unittest
import sqlite3
from src.collection.collect import gap,rate,setup
from src.status import compare


class TestCPU(unittest.TestCase):
    def test_breaks(self):
        self.assertFalse(gap(1,1.01))
        self.assertTrue(gap(8,8))
        self.assertTrue(gap(1,300))

    def test_counter_reset(self):
        self.assertIsNone(rate(0,10,1))
        self.assertEqual(rate(12,8,2),2)

    def test_sessions(self):
        rows = [(i*1000,i//10,i) for i in range(20)]
        n, metrics = compare(rows,5)
        self.assertEqual(n,2)
        self.assertEqual(metrics, [(5,5),(7,7)])
        self.assertEqual(compare(rows,10)[0],0)

    def test_schema(self):
        db=sqlite3.connect(':memory:')
        setup(db,8)
        with self.assertRaises(ValueError):
            setup(db,4)
        db.close()

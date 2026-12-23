import unittest
import numpy as np
from src.train import FEATURES, HISTORY, windows, prepare, split_raw


def sample(n):
    a = np.zeros((n,len(FEATURES)+2))
    a[:,0] = np.arange(n)*1000
    a[:,2] = np.arange(n)%100
    return a


class TestWindows(unittest.TestCase):
    def test_no_cross_session(self):
        a = sample(140)
        a[70:,1] = 2
        start, orig, target = windows(a,5)
        self.assertEqual(len(start),12)
        self.assertTrue((target-orig==5).all())
        self.assertTrue((orig-start==HISTORY-1).all())
        self.assertTrue((a[start,1]==a[target,1]).all())

    def test_split_by_time(self):
        blocks = split_raw(sample(1000),850000)
        self.assertEqual(list(map(len,blocks)),[680,170,150])
        self.assertTrue(blocks[0][-1,0]<blocks[1][0,0]<blocks[2][0,0])

    def test_predictors_stop_at_origin(self):
        a = sample(100)
        b = a.copy()
        b[60:,2:] = 99
        x,y = prepare([a,a,b],5)[1:]
        np.testing.assert_equal(x['x'][0],y['x'][0])
        np.testing.assert_equal(x['seq'][:60],y['seq'][:60])
        self.assertEqual(x['rolling'][0],57)
        self.assertEqual(x['y'][0],64)
        self.assertEqual(y['y'][0],99)

    def test_missing_interval(self):
        a = sample(140)
        a[70:,0] += 2000
        self.assertEqual(len(windows(a,5)[0]),12)

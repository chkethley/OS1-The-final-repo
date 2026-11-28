import tempfile
import unittest
from pathlib import Path
from habitat import Habitat

class HabitatTests(unittest.TestCase):
    def test_consolidation_gate(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'memory.sqlite'
            h = Habitat(path)
            for source in ('dawn','noon','dusk'):
                h.observe('fern','jade',source)
                h.observe('reed','red',source)
            for _ in range(3): h.observe('ash','gold','dawn')
            h.observe('reed','blue','night')
            h = Habitat(path)
            plan = h.dream_plan()
            self.assertEqual(set(plan['candidates']),{'fern'})
            self.assertEqual(plan['deferred']['ash']['reason'],'insufficient distinct sources')
            self.assertEqual(plan['deferred']['reed']['reason'],'conflict')
            h.observe('fern','amber','night')
            self.assertNotIn('fern',h.dream_plan()['candidates'])

if __name__ == '__main__': unittest.main()

"""A delayed filesystem free-space report must not abort safe rotation."""
from types import SimpleNamespace
from unittest.mock import patch
import unittest
from scripts.pbs_direct_checkpoint import checkpoint_free_space


class CheckpointSpaceTest(unittest.TestCase):
    def test_delayed_reclamation(self):
        events=[]
        with patch('scripts.pbs_direct_checkpoint.shutil.disk_usage',side_effect=[SimpleNamespace(free=n) for n in (5,5,100)]),patch('scripts.pbs_direct_checkpoint.time.sleep'):
            self.assertEqual(checkpoint_free_space('.',80,rotation=True,progress=lambda **kw:events.append(kw)),100)
        self.assertEqual(len(events),1)

    def test_real_shortage_still_fails(self):
        with patch('scripts.pbs_direct_checkpoint.shutil.disk_usage',return_value=SimpleNamespace(free=5)):
            with self.assertRaises(OSError):checkpoint_free_space('.',80,rotation=True,wait_seconds=0)


if __name__=='__main__':unittest.main()

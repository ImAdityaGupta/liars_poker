import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from scripts import topup_pbs_frozen_matrix as m


class StopLoop(Exception): pass


class TopupTests(unittest.TestCase):
    def test_only_g0_budget_increases(self):
        s=m.extended_schedule()
        self.assertEqual(s['focus_targets'],[32,64,128])
        self.assertEqual(s['g0_targets'],[16,32,64,128,192,256])
        self.assertEqual(s['g0_pairs'],[('G0',p) for p in ('C4','G100','G50','H152')])

    def test_missing_interior_record_is_not_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);(folder/'records').mkdir()
            for s in (0,1):
                for i in range(3):
                    (folder/'records'/f'p{s+1}_{i:07d}.json').write_text('{}')
            self.assertTrue(m.panel_complete(folder,3))
            (folder/'records'/'p2_0000001.json').unlink()
            self.assertFalse(m.panel_complete(folder,3))

    def test_recovery_does_not_hide_recipe_or_numeric_assertions(self):
        self.assertTrue(m.recoverable('torch.OutOfMemoryError: CUDA out of memory'))
        self.assertTrue(m.recoverable('worker exited without completion'))
        self.assertFalse(m.recoverable('AssertionError: nonfinite policy'))
        self.assertFalse(m.recoverable('Frozen G0 recipe changed'))
        self.assertFalse(m.recoverable('FileNotFoundError: missing policy'))

    @unittest.skipUnless(__import__('sys').platform=='linux','Linux worker process locks')
    def test_supervisor_transitions_and_retry_limits(self):
        import contextlib
        child=dict(pid=123,start='42',command=['worker'])
        for complete,retries,error,expected_spawn,expected_state in [
            (True,0,'',True,'watching'),
            (False,0,'CUDA out of memory',True,'watching'),
            (False,2,'CUDA out of memory',False,'blocked'),
            (False,0,'AssertionError: bad strategy',False,'blocked')]:
            with self.subTest(complete=complete,retries=retries,error=error), tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
                folder=Path(tmp);state=folder/'state.json'
                state.write_text(json.dumps(dict(child=child,phase='focus',retries=retries)))
                (folder/'status.json').write_text(json.dumps(dict(error=error)))
                stack.enter_context(patch.object(m,'OUT',folder));stack.enter_context(patch.object(m,'STATE',state))
                stack.enter_context(patch.object(m,'identity',return_value=child))
                stack.enter_context(patch.object(m,'same',side_effect=[False,True]))
                stack.enter_context(patch.object(m,'stage_complete',return_value=complete))
                stack.enter_context(patch.object(m.shutil,'disk_usage',return_value=type('D',(),{'free':8*2**30})()))
                sleeper=stack.enter_context(patch.object(m.time,'sleep',side_effect=([None,StopLoop()] if error and expected_spawn else StopLoop())))
                spawn=stack.enter_context(patch.object(m,'spawn',return_value=child))
                if expected_spawn:
                    with self.assertRaises(StopLoop):m.supervise()
                    self.assertEqual(spawn.call_args.args,('topup' if complete else 'focus',))
                else:m.supervise()
                self.assertEqual(spawn.called,expected_spawn)
                self.assertEqual(json.loads(state.read_text())['state'],expected_state)


if __name__=='__main__':unittest.main()

"""Frozen game loads identically without reusing the original loader."""
import tempfile
import shutil
from pathlib import Path
from unittest.mock import patch
import torch
from scripts.pbs_six_common import OUT,atomic
from scripts.pbs_six_frozen_game import frozen_game


def main():
    torch.set_num_threads(4);folder=Path(tempfile.mkdtemp(prefix='frozen_game_check_',dir=OUT))
    a=frozen_game(folder,12)
    with patch('scripts.run_pbs_continuation_policy.load',side_effect=AssertionError('External dependency used')):
        b=frozen_game(folder,12)
    for i in range(3):torch.testing.assert_close(a[i],b[i],atol=0,rtol=0)
    torch.testing.assert_close(a[3].experts,b[3].experts,atol=0,rtol=0)
    assert a[-1]==b[-1]
    atomic(OUT/'frozen_game_check.json',dict(passed=True,matrix_sha256=a[-1]['matrix_sha256']))
    shutil.rmtree(folder);print('Frozen game reload is identical and self-contained')


if __name__=='__main__':main()

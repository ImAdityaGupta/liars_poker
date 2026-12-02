"""Check launched workers across the short fork/exec empty-cmdline window."""
from scripts.control_pbs_leaf_study import identity, same


def running(saved, module):
    if not saved:
        return False
    if saved.get('command'):
        return same(saved)
    # Popen can return while /proc/cmdline is still empty. Match the original
    # start tick AND the exact requested Python module; never just reuse a PID.
    try:
        current = identity(saved['pid'])
    except OSError:
        return False
    cmd = current['command']
    return (current['start'] == saved['start'] and current['state'] != 'Z'
            and '-m' in cmd and cmd[cmd.index('-m')+1:cmd.index('-m')+2] == [module])

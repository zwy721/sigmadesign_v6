"""Serialize access to a prepared structure when two CPU queues meet."""
from safety import *
import runpy,fcntl
folder=Path(sys.argv[1]).resolve()
check(not os.environ['CUDA_VISIBLE_DEVICES'] and folder.parent==TMP/'energy','CPU path')
with (folder/'.vina.lock').open('a') as guard:
    fcntl.flock(guard,fcntl.LOCK_EX)
    # The worker itself checks score.json and dock/mol/result.json under the lock.
    runpy.run_path(str(REF/'code/worker71.py'),run_name='__main__')

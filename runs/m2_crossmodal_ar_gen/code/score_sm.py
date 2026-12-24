"""U1 worker protocol, with the M2 audit guard active in the CPU scoring process."""
from safety import *
import runpy
check(not os.environ['CUDA_VISIBLE_DEVICES'] and LOCK.is_file(),'scoring scope')
folder=Path(sys.argv[1])
check(folder.is_relative_to(W/'scoring'),'Vina path')
runpy.run_path(str(REF/'code/worker71.py'),run_name='__main__')

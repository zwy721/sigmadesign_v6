from safety import *
import runpy
check(not os.environ['CUDA_VISIBLE_DEVICES'] and Path(sys.argv[1]).resolve().parent==TMP/'energy','CPU path')
runpy.run_path(str(REF/'code/worker71.py'),run_name='__main__')

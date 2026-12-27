from cards28 import *
from concurrent.futures import ThreadPoolExecutor
from backend import diag,audit
def run(i):
    with acquire([2,7][i],'diagnose') as env:
        subprocess.run([sys.executable,'-Bu',__file__,str(i)],check=True,env=env)
if __name__=='__main__':
    if len(sys.argv)>1:diag(int(sys.argv[1]))
    else:
        with ThreadPoolExecutor(2) as ex:list(ex.map(run,range(2)))
        audit()

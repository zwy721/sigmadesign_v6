from safety import *
import runpy
assert not os.environ['CUDA_VISIBLE_DEVICES']
if sys.argv[1]=='receptor':
    assert Path.cwd().parent==TMP/'receptors'
    sys.argv=[str(Path(sys.executable).parent/'mk_prepare_receptor.py'),'--read_pdb','protein.pdb','-a',
        '--default_altloc','A','--charge_model','gasteiger','-o','receptor','-p']
    if (Path.cwd()/'cyx.json').exists():
        sys.argv+=['--set_template',read(Path.cwd()/'cyx.json')['template']]
    runpy.run_path(sys.argv[0],run_name='__main__')
else:
    assert Path(sys.argv[1]).resolve().parent==TMP/'energy'
    runpy.run_path(str(REF/'code/worker71.py'),run_name='__main__')

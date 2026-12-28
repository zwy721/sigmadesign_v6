"""Only tracked public files, with a byte cap and no working data."""
from panel30 import *
import re
def build():
    q=read('FINAL_CHECKS.json')
    check(q['passed'] and q['weights']['changed']==0 and q['device']==CARD,'release check')
    locked()
    for n in ['REPORT_B2A_LINKER_ZH.md','GATE0.json','SPLIT_AUDIT.json','SUMMARY_B2A.csv','PAIRED_CI_B2A.csv','VALIDATION.json','DECISION_LOCK.json','SLOTS_B2A.csv']:
        check((R/n).stat().st_size>0,n)
    files=[]
    for d in [R,R/'code']:
        for p in sorted(d.iterdir()):
            name=str(p.relative_to(R))
            if not re.fullmatch(r'(code/[a-z0-9_]+\.(py|sh|sha256)|[A-Z0-9_]+\.(json|csv|md)|\.gitignore)',name):continue
            check(p.is_file() and not p.is_symlink() and p.stat().st_size<1000000,name)
            files.append(sha(p)+'  '+name+'\n')
    write('ARTIFACTS.sha256',''.join(files))
if __name__=='__main__':build()

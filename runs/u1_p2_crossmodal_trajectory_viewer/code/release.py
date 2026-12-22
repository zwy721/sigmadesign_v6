"""Join independent SHA-bound offline checks and whitelist the light deliverables."""
from build import CODE,ROOT,W,html,sha,load,store,verify
import ast,subprocess

def main():
    static=verify(html.read_text())
    browser=load(W/'browser.json')
    assert static==load(W/'static.json') and browser['sha256']==static['sha256']
    assert browser['offline'] and browser['local_file'] and not (browser['network_requests'] or browser['errors'])
    assert [x['frames'] for x in browser['cases']]==[51,18,18,18,18]
    assert all(x['distinct_canvas']==x['frames'] for x in browser['cases'][1:])
    assert browser['cases'][0]['distinct_canvas']==50 # post-refinement state is also the pre-D2 state
    assert all(a==b for a,b in browser['viewport_and_document_widths'])
    assert static['trajectory_frames']==123
    store(ROOT/'VERIFY_HTML.json',dict(passed=True,**static,browser_test=browser))
    files=[ROOT/k for k in ['.gitignore','README_ZH.md','PARITY_CHECK.json','VERIFY_HTML.json']]+[html]
    for p in CODE.rglob('*'):
        if not p.is_file() or '__pycache__' in p.parts:continue
        assert p.suffix in ('.sh','.py','.js','.cjs','.html','.css')
        if p.suffix=='.py':ast.parse(p.read_text())
        if p.suffix=='.sh':subprocess.run(['bash','-n',str(p)],check=True)
        if p.suffix in ('.js','.cjs'):subprocess.run(['node','--check',str(p)],check=True)
        files.append(p)
    rows=[]
    for p in sorted(files):
        name=str(p.relative_to(ROOT))
        assert not p.is_symlink() and p.is_file() and p.stat().st_size<1000000
        assert not any(t in name for t in ('.work','..','.pt','logs/'))
        assert all(line==line.rstrip() for line in p.read_text().splitlines()),name
        rows.append(sha(p)+'  '+name+'\n')
    (ROOT/'ARTIFACTS.sha256').write_text(''.join(rows))
    print(len(rows),'checked files, excluding this manifest')
if __name__=='__main__':main()

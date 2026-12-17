"""Recreate the Chinese comparison tables from the paired records only."""
from sigmadesign6.common import *
R=path('R')
data=read(R/'PAIRED_COMPARE_V6_1A_VS_V6_2A.json')
groups=data['groups']
cases=data['unlocked_ids']
order={'subset':'全部','2-3':'2–3','4-6':'4–6','7+':'≥7','strict':'双未见','old_unreachable':'原不可达','old_reachable':'原可达','recovered':'新增可达','still_unreachable':'仍不可达'}
def fmt(x):return '—' if x is None else f'{x:.3f}'
def pair(a,b):return f'{a} → {b}'
def triple(g):return '/'.join(map(str,[g['connected'],g['physical'],g['success'],g['pass3']]))
def head(row):return '/'.join(map(str,[row['raw']['success'],row['gated']['success'],row['raw']['pass3'],row['gated']['pass3']]))
def seq(s):return [s['v6_1a'],s['v6_2a']]
def ratio(g,f):return f"{g[f]}/{g['scored']}"
def quality(g):
    c=g['gated']['chemistry']
    return ' / '.join(fmt(c[k]) for k in ['tanimoto','qed','sa'])
def line(*x):return '|'+'|'.join(map(str,x))+'|'
def tab(names,values):
    return '\n'.join([line(*names),line(*(['---']+['---:']*(len(names)-1))),*values])
def show():
    named=[('unlocked','7 例'), *order.items()]
    sections=[]
    sections.append(tab(['ID','候选边','参考边 / 树','连通 / physical / 裸成功 / Pass@3','端到端 raw / gated / 各自 Pass@3'],[
        line(i,pair(v['reachability']['old_edges'],v['reachability']['union_edges']),
             '单片段' if i=='8' else '/'.join(str(v['reachability']['union_true_'+k]) for k in ['pairs_available','tree_assignable']),
             pair(*(triple(x['W1']) for x in seq(v))),pair(*(head(x) for x in seq(v)))) for i,v in cases.items()]))
    sections.append(tab(['ID','输出数','Tanimoto / QED / SA（gated）','新增蛋白 / 内碰撞（raw）','新增蛋白 / 内碰撞（gated）'],[
        line(i,pair(*(x['scored'] for x in seq(v))),pair(*(quality(x) for x in seq(v))),
             *[pair(*(str(x[tag]['new_protein_clash'])+'/'+str(x[tag]['new_intra_clash']) for x in seq(v))) for tag in ('raw','gated')])
        for i,v in cases.items()]))
    sections.append(tab(['组别','轨迹 / 例','v5 完整片段','v6-1a 裸核','v6-2a 裸核','端到端 raw / gated / 各自 Pass@3（旧 → 新）'],[
        line(name,str(v['trajectories'])+' / '+str(v['complexes']),triple(v['v5']['W1']),*(triple(x['W1']) for x in seq(v)),
             pair(*(head(x) for x in seq(v)))) for k,name in order.items() for v in [groups[k]]]))
    sections.append(tab(['组别','裸核二维正确 / 有输出','Tanimoto','含立体精确数','新增蛋白 / 内碰撞（raw）','新增蛋白 / 内碰撞（gated）'],[
        line(name,pair(*(ratio(x,'topology_2d') for x in seq(v))),pair(*(fmt(x['gated']['chemistry']['tanimoto']) for x in seq(v))),
             pair(*(x['gated']['chemistry']['exact'] for x in seq(v))),
             *[pair(*(str(x[tag]['new_protein_clash'])+'/'+str(x[tag]['new_intra_clash']) for x in seq(v))) for tag in ('raw','gated')])
        for k,name in named for v in [groups[k]]]))
    sections.append(tab(['模板','主程秒','续跑秒','总秒','秒/轨迹','DP 次数','DP 秒','DP 占比','触发 / 采纳'],[
        line(name,fmt(t['phase_s']['M2_OPEN_BASE']),fmt(t['phase_s']['M2_OPEN_W1_SPARSE']),fmt(t['wall_s']),
             fmt(t['mean_s']),t['dp_calls'],fmt(t['dp_s']),f"{100*t['dp_wall_fraction']:.2f}%",
             str(t['triggered'])+' / '+str(sum(groups[u][old]['adopted'] for u in ['subset','unlocked'])))
        for k,name,old in [('control','v6-1a','v6_1a'),('union','v6-2a','v6_2a')] for t in [data['timing'][k]]]))
    return sections
if __name__=='__main__':
    write(R/'tmp/tables.json',show())

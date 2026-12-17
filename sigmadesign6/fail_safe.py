from .common import *
from .report import report
import sys
p=T/'STATE.json'
state=read(p) if p.exists() else dict(stage='GPU 启动',step=0)
if state['stage']!='已停止':
    reason=f"{state['stage']}，已完成 {state['step']} 步。进程退出码 {sys.argv[1]}，详见 logs/gpu.log 末尾。"
    state.update(stage='已停止',detail=reason,time=now())
    write(p,state)
    write(T/'LIVE_PROGRESS.md','# 已停止\n\n'+reason+'\n')
    report('已停止',reason)

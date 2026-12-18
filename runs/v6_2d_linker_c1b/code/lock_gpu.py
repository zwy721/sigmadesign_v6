"""Identify CUDA ordinals with libcuda only, without creating any contexts."""
import ctypes as ct
import os, sys, subprocess, json, uuid, datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
TARGET=os.environ["EXPECTED_GPU_UUID"]
VISIBLE="4"
def query():
    assert os.environ['CUDA_VISIBLE_DEVICES']==VISIBLE
    driver=ct.CDLL('libcuda.so.1')
    def call(fn,*args):
        rc=getattr(driver,fn)(*args)
        if rc: raise RuntimeError((fn,rc))
    call('cuInit',0)
    n=ct.c_int()
    call('cuDeviceGetCount',ct.byref(n))
    assert n.value==1,n.value
    dev=ct.c_int()
    call('cuDeviceGet',ct.byref(dev),0)
    data=ct.create_string_buffer(16)
    call('cuDeviceGetUuid',ct.byref(data),dev)
    return "GPU-"+str(uuid.UUID(bytes=data.raw))

def check():
    info=subprocess.check_output(['nvidia-smi','-i','4','--query-gpu=index,name,uuid,pci.bus_id','--format=csv,noheader'],text=True).strip().split(', ')
    assert info[:3]==['4','NVIDIA A100-SXM4-80GB',TARGET]
    orders={o:subprocess.check_output([sys.executable,'-B',__file__,'query'],env=dict(os.environ,CUDA_DEVICE_ORDER=o,CUDA_VISIBLE_DEVICES=VISIBLE),text=True).strip() for o in ['PCI_BUS_ID']}
    matches=[o for o,v in orders.items() if v==TARGET]
    out=dict(timestamp=datetime.datetime.now().astimezone().isoformat(),physical_index=4,model=info[1],uuid=TARGET,pci=info[3],CUDA_VISIBLE_DEVICES=VISIBLE,ordinals=orders,matching_orders=matches)
    (ROOT/'DEVICE.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out,flush=True)
    if not matches: raise SystemExit('STOP: ordinal/UUID mismatch, no CUDA context created')
if __name__=='__main__':
    if sys.argv[1:]==['query']: print(query())
    else: check()

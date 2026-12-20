from guard72 import *
def main():
    stage=sys.argv[1]
    depend={'1.5':'1a','1':'1.5','2_gpu':'1'}
    if (R/f'DONE_{stage}.json').is_file():return
    if not (R/f'DONE_{depend[stage]}.json').is_file():raise RuntimeError('unmet dependency')
    with exclusive():
        state(stage,'检查阶段前置条件与 GPU 4')
        check_inputs();rs=split()
        from train72 import Source,FragmentCriticEditor,encoder,frozen,train
        src=Source(rs)
        dev=gpu()
        if stage=='1.5':
            from mine72 import mine
            mine(src,dev)
        elif stage=='1':
            from mine72 import real_bank
            enc=encoder(dev);frozen(enc)
            net=FragmentCriticEditor(src.arr).to(dev)
            train(src,enc,net,16000,real_bank(src))
        else:
            from edit72 import run_panel
            run_panel(src,dev)
if __name__=='__main__':run(main)

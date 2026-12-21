"""Model development was restricted to training instruments. No access to confirmation data."""
from train import *
MODELS=['selection','moments','blend','flat','direct','self','relative','nodrift','fast','linear','onlyhist',
        'plain','nogate','joint','joint0','jointconst','jointself','jointdrift','jointmap','jointgru',
        'hybrid','raw','aligned','tcn','linoss','attention','misspec','jointwrong','noamp','jointphase']
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--resume',action='store_true')
    p.add_argument('--seeds',type=int,nargs='+',default=[273])
    p.add_argument('--kinds',nargs='+',default=MODELS)
    args=p.parse_args()
    args.width=64;args.epochs=60;args.lr=.003;args.batch=256;args.wd=.01;args.prefix='';args.smoke=False
    run(args)
if __name__=='__main__':main()

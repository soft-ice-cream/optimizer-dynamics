"""Reproduce finite phase path contrasts from per-acquisition scores."""
from rotorx_rate_report import *
CONTROL_PATH=('base','white','split','linear','white_linear','constant','bridge',
              'uniform','uniform_rate','uniform_white_rate','local_half','source_half')
if __name__=='__main__':
    for key in sys.argv[1:]or GAPS:rate_reports(key,'path','brown',CONTROL_PATH)

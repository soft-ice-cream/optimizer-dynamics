"""Rebuild the nonuniform prior result tables from compact record scores."""
from rotorx_rate_report import *
CONTROL_PRIOR=CONTROL_RATE+('uniform','uniform_rate','uniform_white_rate','broad','bridge')
if __name__=='__main__':
    for key in sys.argv[1:]or GAPS:rate_reports(key,'prior','rate',CONTROL_PRIOR)

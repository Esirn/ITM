"""Generate design slots (not participant records) for counterbalanced piloting."""
import csv,itertools,sys
from pathlib import Path
exp=Path(__file__).resolve().parents[1]
writer=csv.writer(sys.stdout)
writer.writerow(['slot','trial_order','family','brief','condition'])
orders=list(itertools.permutations(['text','imu','both']))
for slot in range(18):
    order=orders[slot%6];tasks='ABC'
    for block in range(3):
        task=tasks[(block+slot//6)%3]
        for period in range(3):
            cond=order[(period+block)%3]
            brief=1+(('text','imu','both').index(cond)+slot//6)%3
            writer.writerow([slot+1,block*3+period+1,task,task+str(brief),cond])

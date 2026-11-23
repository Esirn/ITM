import argparse,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'metrics'))
from device import check_stream
p=argparse.ArgumentParser(description='Check calibrated single-head capture for offline evaluation')
p.add_argument('capture_npz');p.add_argument('metadata_json');args=p.parse_args()
meta=json.loads(Path(args.metadata_json).read_text())
for k in ['device','session','mount_calibration_id','clock_alignment_id','world_frame','raw_file_sha256']:
    if not isinstance(meta.get(k),str) or not meta[k].strip():raise ValueError(k)
if meta.get('rotation_direction')!='segment_to_world' or meta.get('acceleration_units')!='m/s^2' or meta.get('gravity_removed') is not True:raise ValueError('Calibration/units contract')
with np.load(args.capture_npz,allow_pickle=False) as z:print(json.dumps(check_stream(z)))

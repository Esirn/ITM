#!/usr/bin/env python3
"""Optional immutable-source analysis export; separate from HTTP read requests."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from core import VIEW_ROOT,folder_for,load_record,list_recordings,render_player

def export(record_id):
    record=load_record(record_id);folder=folder_for(record_id);out=VIEW_ROOT/'results'/record_id;out.mkdir(parents=True,exist_ok=True)
    (out/'analysis.json').write_text(json.dumps(record['analysis'],ensure_ascii=False,indent=2,allow_nan=False))
    (out/'player.html').write_text(render_player(record))
    np.savez_compressed(out/'decoded_imu.npz',**record['arrays'])
    for name,a in record['analysis']['raw_sources'].items():assert hashlib.sha256((folder/name).read_bytes()).hexdigest()==a['sha256'],name
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('record',help='Directory ID, or all');args=p.parse_args()
    ids=[r['id'] for r in list_recordings() if r['ready']] if args.record=='all' else [args.record]
    for record_id in ids:print(export(record_id))

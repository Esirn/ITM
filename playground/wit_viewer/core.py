"""Read-only WIT recordings, explicit clock joins, and inertial diagnostics.

Raw source files are immutable. Position estimates use declared assumptions;
no endpoint position constraint or amplitude rescaling is applied.
"""
from __future__ import annotations
import csv,hashlib,io,json,re,threading
from collections import OrderedDict
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[2]
DATA_ROOT=ROOT/'playground/data_wit'
VIEW_ROOT=Path(__file__).resolve().parent
G0=9.80665
RECORD_ID=re.compile(r'\d{8}T\d{9}')
CONFIGS={
 '20261106T143350594':dict(baseline=(3060.,3110.),focus=(3120.,3180.),focus_label='52–53分钟',anchor_scope=(3120.,3180.)),
 '20261106T173826710':dict(baseline=(0.,10.)),
 '20261106T181211325':dict(baseline=(0.,4.)),
}
_CACHE=OrderedDict();_LOCK=threading.RLock()


def folder_for(record_id):
    if not RECORD_ID.fullmatch(record_id):raise ValueError('录制目录名不合法')
    folder=(DATA_ROOT/record_id).resolve()
    if folder.parent!=DATA_ROOT.resolve() or not folder.is_dir():raise FileNotFoundError(record_id)
    return folder


def read_binary(path):
    blob=Path(path).read_bytes();header,body=blob.split(b'\r\n',1)
    if not body or len(body)%54:raise ValueError('BIN不是完整54字节帧；可能仍在写入或格式不同')
    packet=np.frombuffer(body,dtype=np.uint8).reshape(-1,54)
    if not np.all(packet[:,-2:]==[13,10]):raise ValueError('BIN帧尾无效')
    ids=[bytes(x[:12]).decode('ascii') for x in packet]
    if len(set(ids))!=1:raise ValueError('当前播放器不将多设备混为同一轨迹')
    stamps=[]
    for x in packet:
        ms=int(x[18])+256*int(x[19])
        if ms>999:raise ValueError('设备毫秒超出范围')
        stamps.append(pd.Timestamp(year=2000+int(x[12]),month=int(x[13]),day=int(x[14]),hour=int(x[15]),minute=int(x[16]),second=int(x[17]))+pd.Timedelta(milliseconds=ms))
    time=pd.DatetimeIndex(stamps)
    if len(time)<2 or np.any(np.diff(time.asi8)<=0):raise ValueError('需要至少两帧、严格递增的设备时间')
    ints=packet[:,20:52].copy().view('<i2').reshape(-1,16);v=ints.astype(float)
    return dict(header=header.decode('ascii',errors='replace'),device_id=ids[0],time=time,raw_i16=ints,
        acc_g=v[:,:3]*16/32768,gyro_dps=v[:,3:6]*2000/32768,
        mag_uT=v[:,6:9]*100/1024,euler_deg=v[:,9:12]*180/32768,temperature_C=v[:,12]/100)


def parse_device_clock(text):
    # WIT prints integer milliseconds without left zero padding, e.g. .67=67ms.
    m=re.fullmatch(r'\s*(\d{4})-(\d{1,2})-(\d{1,2}) (\d{1,2}):(\d{1,2}):(\d{1,2})\.(\d{1,3})\s*',text)
    if not m:raise ValueError('未识别的WIT设备时间文本')
    yy,mm,dd,hh,mi,ss,ms=map(int,m.groups())
    return pd.Timestamp(year=yy,month=mm,day=dd,hour=hh,minute=mi,second=ss)+pd.Timedelta(milliseconds=ms)


def read_csv(path):
    rows=list(csv.reader(io.StringIO(Path(path).read_text(encoding='utf-8-sig'))))
    headers=[s.strip() for s in rows[0]]
    if len(headers)!=19:raise ValueError('未识别的CSV列结构')
    cleaned=[]
    for row in rows[1:]:
        if len(row)==20 and row[-1]=='':row=row[:-1]
        if len(row)!=19:raise ValueError('CSV字段数量不一致')
        cleaned.append([s.strip() for s in row])
    df=pd.DataFrame(cleaned,columns=headers)
    stamps=pd.DatetimeIndex([parse_device_clock(s) for s in df.iloc[:,2]])
    if np.any(np.diff(stamps.asi8)<=0):raise ValueError('CSV设备时间重复或倒退，拒绝无声排序')
    host=[]
    for device_stamp,text in zip(stamps,df.iloc[:,0]):
        h=pd.Timestamp(device_stamp.strftime('%Y-%m-%d ')+text)
        # Choose the same/adjacent calendar day nearest to the device clock.
        host.append(min((h-pd.Timedelta(days=1),h,h+pd.Timedelta(days=1)),key=lambda x:abs((x-device_stamp).total_seconds())))
    values=df.iloc[:,3:16].astype(float).to_numpy()
    if not np.isfinite(values).all():raise ValueError('CSV物理量含缺失或非有限值')
    return dict(headers=headers,values=values,time=stamps,
        host=pd.DatetimeIndex(host),text_times=df.iloc[:,2].tolist())


def clock_join(bin_ns,csv_ns,shift_ns=0):
    lookup={int(ns):i for i,ns in enumerate(csv_ns)}
    return np.array([lookup.get(int(ns)+int(shift_ns),-1) for ns in bin_ns],dtype=int)


def compare_csv(binary,csv_data,dt):
    values=np.c_[binary['acc_g'],binary['gyro_dps'],binary['euler_deg'],binary['mag_uT'],binary['temperature_C']]
    cv=csv_data['values'];bn=binary['time'].asi8;cn=csv_data['time'].asi8
    base=clock_join(bn,cn);raw_on_bin=np.full_like(values,np.nan)
    good=base>=0;raw_on_bin[good]=cv[base[good]]
    aligned=np.full_like(values,np.nan);rows=[];shift_ns=int(round(dt*1e9))
    for j,name in enumerate(csv_data['headers'][3:16]):
        choices=[]
        for lag in (0,1,-1,2,-2):
            ix=clock_join(bn,cn,lag*shift_ns);valid=ix>=0
            if not valid.any():continue
            error=values[valid,j]-cv[ix[valid],j]
            choices.append((float(np.sqrt(np.mean(error**2))),abs(lag),lag,ix,float(np.abs(error).max())))
        if not choices:continue
        rms,_,lag,ix,maxerr=min(choices,key=lambda x:(x[0],x[1]))
        valid=ix>=0;aligned[valid,j]=cv[ix[valid],j]
        same=values[good,j]-raw_on_bin[good,j]
        rows.append(dict(field=name,CSV_clock_shift_frames_for_BIN_frame=lag,CSV_clock_shift_seconds=lag*dt,
            matched_BIN_frames=int(valid.sum()),same_clock_RMSE=float(np.sqrt(np.mean(same**2))) if len(same) else None,
            aligned_RMSE=rms,aligned_max_abs_error=maxerr,
            phase_identification='温度舍入较粗，最佳相移仅供诊断' if j==12 else '按设备时间匹配后比较候选相移'))
    try:
        naive=pd.DatetimeIndex(pd.to_datetime(csv_data['text_times'],format='mixed'))
        naive_bad=int((np.diff(naive.asi8)<=0).sum())
        naive_error=float(np.abs((naive-csv_data['time']).total_seconds()).max())
    except Exception:
        naive_bad=None;naive_error=None
    offsets=(csv_data['host']-csv_data['time']).total_seconds().to_numpy()
    notes=dict(available=True,rows=len(cv),same_clock_matched_BIN_frames=int(good.sum()),
        complete_aligned_BIN_frames=int(np.isfinite(aligned).all(-1).sum()),
        CSV_start_minus_BIN_start_seconds=float((csv_data['time'][0]-binary['time'][0]).total_seconds()),
        CSV_end_minus_BIN_end_seconds=float((csv_data['time'][-1]-binary['time'][-1]).total_seconds()),
        host_minus_device_median_seconds=float(np.median(offsets)),
        naive_timestamp_non_increasing_steps=naive_bad,naive_timestamp_max_error_seconds=naive_error,
        matching='device time join; never assume equal row indices',alignment=rows)
    return raw_on_bin,aligned,notes,base


def integrate(acc,t,zero_end=False):
    tt=np.asarray(t)-t[0];v=cumulative_trapezoid(acc,tt,axis=0,initial=0)
    if zero_end:v-=tt[:,None]/tt[-1]*v[-1]
    return v,cumulative_trapezoid(v,tt,axis=0,initial=0)


def finite_json_array(array,digits=9):
    a=np.round(np.asarray(array,dtype=float),digits)
    if np.isfinite(a).all():return a.tolist()
    obj=a.astype(object);obj[~np.isfinite(a)]=None
    return obj.tolist()


def build_record(record_id):
    folder=folder_for(record_id);binary=read_binary(folder/'data_0.bin');time=binary['time']
    t=(time-time[0]).total_seconds().to_numpy();dt=float(np.median(np.diff(t)));duration=float(t[-1]);rate=1/dt
    config=CONFIGS.get(record_id,{})
    baseline=config.get('baseline',(0.,min(2.,duration*.2)))
    pre=(t>=baseline[0]-1e-9)&(t<=baseline[1]+1e-9)
    if pre.sum()<2:raise ValueError('静置基准段不足两帧，不能沿用不受支持的基准')
    rot=Rotation.from_euler('xyz',binary['euler_deg'],degrees=True);R=rot.as_matrix()
    f=binary['acc_g']*G0;up=np.array([0.,0.,G0])
    world=rot.apply(f)-up;bias=np.median((f-rot.inv().apply(np.broadcast_to(up,f.shape)))[pre],axis=0)
    proxy=rot.apply(f-bias)-up
    gaps=np.flatnonzero(np.diff(t)>1.5*dt)
    # Never integrate across missing support. Current recordings have no gaps.
    integration_allowed=not len(gaps)
    scope=config.get('anchor_scope',(0.,duration));in_scope=(t>=scope[0]-1e-9)&(t<=scope[1]+1e-9)
    activity=in_scope&((np.linalg.norm(proxy,axis=-1)>.15)|(np.linalg.norm(binary['gyro_dps'],axis=-1)>5))
    active=np.flatnonzero(activity);paths={};velocities={};position_stats=[];anchor_span=None
    labels=dict(raw='全程仅去重力积分',proxy='全程偏置代理积分',endzero='全程终速度约束',anchored='静置锚定＋运动段末速度约束')
    if integration_allowed:
        for key,aa,end in [('raw',world,False),('proxy',proxy,False),('endzero',proxy,True)]:velocities[key],paths[key]=integrate(aa,t,end)
        paths['anchored']=np.zeros_like(proxy);velocities['anchored']=np.zeros_like(proxy)
        if len(active):
            start=max(scope[0],float(t[active[0]])-1);end=min(scope[1],float(t[active[-1]])+1)
            anchor=(t>=start-1e-9)&(t<=end+1e-9);ix=np.flatnonzero(anchor)
            if len(ix)>=2:
                vv,pp=integrate(proxy[anchor],t[anchor],True)
                velocities['anchored'][anchor]=vv;paths['anchored'][anchor]=pp;paths['anchored'][ix[-1]+1:]=pp[-1]
                anchor_span=[float(t[ix[0]]),float(t[ix[-1]])]
        for key,p in paths.items():
            position_stats.append(dict(method=key,label=labels[key],end_position_m=p[-1].tolist(),range_m=np.ptp(p,axis=0).tolist(),
                Z_min_m=float(p[:,2].min()),Z_max_m=float(p[:,2].max()),endpoint_distance_m=float(np.linalg.norm(p[-1])),
                end_speed_m_s=float(np.linalg.norm(velocities[key][-1]))))
    norm=np.linalg.norm(binary['acc_g'],axis=-1)
    static=[]
    for name,mask in [('基准静置段',pre),('末尾3秒',t>=duration-3)]:
        static.append(dict(window=name,frames=int(mask.sum()),norm_median_g=float(np.median(norm[mask])),
            world_acc_RMS_m_s2=float(np.sqrt(np.mean(np.sum(world[mask]**2,axis=-1)))),
            proxy_acc_RMS_m_s2=float(np.sqrt(np.mean(np.sum(proxy[mask]**2,axis=-1)))),
            gyro_max_deg_s=float(np.linalg.norm(binary['gyro_dps'][mask],axis=-1).max())))
    csv_raw=np.full((len(t),13),np.nan);csv_aligned=csv_raw.copy();csv_notes=dict(available=False);host_text=['无CSV接收时刻']*len(t)
    csv_path=folder/'data_0.csv'
    if csv_path.exists():
        try:
            csv_data=read_csv(csv_path);csv_raw,csv_aligned,csv_notes,base=compare_csv(binary,csv_data,dt)
            for i,j in enumerate(base):
                if j>=0:host_text[i]=csv_data['host'][j].strftime('%H:%M:%S.%f')[:-3]
        except (ValueError,IndexError,UnicodeError) as exc:csv_notes=dict(available=False,error=str(exc))
    cw=np.full_like(proxy,np.nan);cp=cw.copy();good=np.isfinite(csv_raw[:,:3]).all(-1)&np.isfinite(csv_raw[:,6:9]).all(-1)
    if good.any():
        cr=Rotation.from_euler('xyz',csv_raw[good,6:9],degrees=True)
        cw[good]=cr.apply(csv_raw[good,:3]*G0)-up;cp[good]=cr.apply(csv_raw[good,:3]*G0-bias)-up
    raw_sources={p.name:dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in [folder/'data_0.bin',csv_path,folder/'info.txt'] if p.exists()}
    summary=dict(id=record_id,frames=len(t),duration_seconds=duration,actual_sample_hz=rate,interval_min_s=float(np.diff(t).min()),interval_max_s=float(np.diff(t).max()),
        missing_support_gaps=len(gaps),device_start=str(time[0]),device_end=str(time[-1]),baseline_seconds=list(baseline),
        baseline_assumption='已登记静置基准' if record_id in CONFIGS else '新目录默认使用开始短段；请核验是否静置',
        activity_span_seconds=[float(t[active[0]]),float(t[active[-1]])] if len(active) else None,
        anchored_integration_span_seconds=anchor_span,initial_norm_g=static[0]['norm_median_g'],initial_world_acc_RMS_m_s2=static[0]['world_acc_RMS_m_s2'],
        initial_gyro_max_deg_s=static[0]['gyro_max_deg_s'],CSV_available=csv_notes['available'],ready=True)
    focus=list(config.get('focus',(0.,duration)))
    data=dict(id=record_id,t=finite_json_array(t),a=finite_json_array(binary['acc_g']),w=finite_json_array(binary['gyro_dps']),e=finite_json_array(binary['euler_deg']),
        mag=finite_json_array(binary['mag_uT']),temperature=finite_json_array(binary['temperature_C']),world=finite_json_array(world),proxy=finite_json_array(proxy),
        q=finite_json_array(rot.as_quat()),reference_q=finite_json_array(rot[np.searchsorted(t,focus[0])].as_quat()),
        device_time=time.strftime('%H:%M:%S.%f').str[:-3].tolist(),host_time=host_text,
        trajectory_t=finite_json_array(t),paths={k:finite_json_array(v) for k,v in paths.items()},actual_sample_hz=rate,
        focus=focus,focus_label=config.get('focus_label','全程'),baseline=list(baseline),activity=summary['activity_span_seconds'],
        csv_meta=csv_notes,csv=dict(a=finite_json_array(csv_raw[:,:3]),w=finite_json_array(csv_raw[:,3:6]),e=finite_json_array(csv_raw[:,6:9]),world=finite_json_array(cw),proxy=finite_json_array(cp)))
    analysis=dict(version='wit-directory-viewer-v1',summary=summary,CSV=csv_notes,static_windows=static,bias_proxy_m_s2=bias.tolist(),position_diagnostics=position_stats,
        raw_sources=raw_sources,interpretation=dict(world_axis='Z up',rotation='Rz(yaw) Ry(pitch) Rx(roll)',
            position_ground_truth_available=False,endpoint_position_forced=False,relative_heading_independently_calibrated=False,
            CSV_missing_matches_are_null=True,CSV_alignment_not_rowwise=True,raw_files_unchanged=True))
    arrays=dict(timestamps=t,sensor_to_world=R,specific_force_g=binary['acc_g'],gyro_deg_s=binary['gyro_dps'],euler_deg=binary['euler_deg'],
        world_acceleration_m_s2=world,proxy_world_acceleration_m_s2=proxy,CSV_original_on_BIN_times=csv_raw,CSV_aligned_on_BIN_times=csv_aligned,
        CSV_valid=np.isfinite(csv_raw).all(-1),CSV_aligned_valid=np.isfinite(csv_aligned).all(-1),raw_i16=binary['raw_i16'],
        **{'position_'+key:v for key,v in paths.items()})
    return dict(summary=summary,analysis=analysis,data=data,arrays=arrays,notes=(folder/'info.txt').read_text(encoding='utf-8') if (folder/'info.txt').exists() else '无info.txt')


def load_record(record_id):
    folder=folder_for(record_id)
    fingerprint=tuple((name,(folder/name).stat().st_size,(folder/name).stat().st_mtime_ns) for name in ['data_0.bin','data_0.csv','info.txt'] if (folder/name).exists())
    with _LOCK:
        entry=_CACHE.get(record_id)
        if entry and entry[0]==fingerprint:_CACHE.move_to_end(record_id);return entry[1]
        result=build_record(record_id);_CACHE[record_id]=(fingerprint,result);_CACHE.move_to_end(record_id)
        while len(_CACHE)>8:_CACHE.popitem(last=False)
        return result


def list_recordings():
    result=[]
    for folder in sorted(DATA_ROOT.iterdir(),key=lambda p:p.name,reverse=True):
        if not folder.is_dir() or not RECORD_ID.fullmatch(folder.name):continue
        try:result.append(dict(load_record(folder.name)['summary']))
        except (ValueError,OSError,IndexError,UnicodeError) as exc:result.append(dict(id=folder.name,ready=False,error=str(exc)))
    return result


def render_player(record):
    template=(VIEW_ROOT/'player_template.html').read_text()
    s=record['summary'];data=record['data'];notes=record['analysis']['CSV'];start,end=data['focus']
    payload=json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<','\\u003c')
    return template.replace('__PAYLOAD__',payload)

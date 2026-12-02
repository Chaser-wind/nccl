"""Rebuild warmed PACE slot phases (one host, four ranks) from Nsight Systems' SQLite export.
Use activity intervals on a single time base, not cudaMemcpyAsync API durations.
"""
import argparse
import collections as C
import csv
import json
from pathlib import Path
import sqlite3
import statistics as st


def main(root):
    conn=sqlite3.connect(f'file:{root}/idle4.sqlite?mode=ro',uri=True); conn.row_factory=sqlite3.Row
    windows=list(conn.execute("select text as name, start,end,globalTid, (globalTid & -16777216) as pid from NVTX_EVENTS where text glob 'detail/*' order by start"))
    if len(windows)!=20: raise RuntimeError(f'{len(windows)} detail ranges, expected 4 x 5')
    slots, calls, api, kernels, copy_bins = [], [], [], [], C.defaultdict(list)
    slot_lookup = {}
    memq='select start,end,bytes,copyKind,streamId,deviceId,srcDeviceId,dstDeviceId,correlationId,graphNodeId from CUPTI_ACTIVITY_KIND_MEMCPY where globalPid=? and start>=? and end<=? order by start'
    sym='select r.start,r.end,s.value as name from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on r.nameId=s.id where r.globalTid=? and r.start>=? and r.end<=? order by r.start'
    kq='select k.start,k.end,s.value name,deviceId,gridX,blockX,streamId from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.demangledName=s.id where k.globalPid=? and k.start>=? and k.end<=? order by k.start'
    for w in windows:
        _,case,tag,_=w['name'].split('/');rank=int(tag[1:]); num=5; on=case=='on16'; bs=128<<20 if case=='recommended' else 16<<20
        params=(w['pid'],w['start'],w['end']);
        ks=list(conn.execute(kq,params))
        for k in ks: kernels.append(dict(case=case,rank=rank,**dict(k)))
        issue=list(conn.execute("select start,end,text from NVTX_EVENTS where globalTid=? and text glob ? order by start",(w['globalTid'],f'issue/{case}/r{rank}/*')))
        assert len(issue)==num,(case,rank,len(issue))
        for call,u in enumerate(issue):
            hs=list(conn.execute(sym,(w['globalTid'],u['start'],u['end'])))
            hist=C.Counter(h['name'] for h in hs)
            api.append(dict(case=case,rank=rank,call=call,host_start=u['start'],host_end=u['end'],host_issue_ms=(u['end']-u['start'])/1e6,api_counts=dict(hist)))
        if case=='nccl': continue
        sizes=C.Counter(c['bytes'] for c in conn.execute(memq,params));
        copies=[c for c in conn.execute(memq,params) if c['bytes']==bs]
        nper=6 if on else 5; nslots=(1<<30)//bs
        assert len(copies)==nper*nslots*num,(case,rank,len(copies),sizes)
        # Graph execution may use internal stream IDs for local vs peer nodes;
        # dependencies (and the chronological non-overlap check below) still hold.
        if case!='graph16': assert len({c['streamId'] for c in copies})==1
        assert all(copies[i]['end']<=copies[i+1]['start'] for i in range(len(copies)-1))
        for call in range(num):
            sl=[]
            for i in range(nslots):
                off=(call*nslots+i)*nper
                cc=copies[off:off+nper]; phases=(['push','stage_pull_ring','stage_pull_out'] if on else ['d2d_ring','d2d_out'])+['pull1','pull2','pull3']
                assert [c['copyKind'] for c in cc]==([10]*6 if on else [8,8,10,10,10]),(case,rank,call,i)
                for c,p in zip(cc,phases):
                    if p.startswith('pull'):
                        assert c['dstDeviceId']==rank and c['srcDeviceId']==(rank+int(p[-1]))%4,(case,rank,dict(c))
                    elif p=='push': assert c['srcDeviceId']==rank and c['dstDeviceId']==(rank+1)%4
                    elif p.startswith('stage_'): assert c['srcDeviceId']==(rank+1)%4 and c['dstDeviceId']==rank
                    if 1<=call<=3: copy_bins[case,p].append(c['end']-c['start'])
                terms=[c['end']-c['start'] for c in cc]; div=nper-3
                row=dict(case=case,rank=rank,call=call,slot=i,slot_bytes=bs,start=cc[0]['start'],c1_end=cc[div-1]['end'],c2_start=cc[div]['start'],end=cc[-1]['end'],c1_active=sum(terms[:div]),c2_active=sum(terms[div:]),to_c2=cc[div]['start']-cc[div-1]['end'],to_c1=cc[0]['start']-copies[off-1]['end'] if off else 0)
                row['intra_c1']=row['c1_end']-row['start']-row['c1_active']; row['intra_c2']=row['end']-row['c2_start']-row['c2_active']
                for c,p in zip(cc,phases): row[p+'_start']=c['start'];row[p+'_end']=c['end']
                sl.append(row);slots.append(row);slot_lookup[case,rank,call,i]=row
            calls.append(dict(case=case,rank=rank,call=call,start=sl[0]['start'],end=sl[-1]['end'],
                              host_issue_end=issue[call]['end'],host_issue_start=issue[call]['start'],
                              sum={k:sum(t[k] for t in sl) for k in ['c1_active','c2_active','to_c1','to_c2','intra_c1','intra_c2']}))
    for s in slots:
        case,r,q,i=s['case'],s['rank'],s['call'],s['slot'];ns=(1<<30)//s['slot_bytes'];depth=2 if case=='recommended' else 4
        # Readiness lower bounds (not wait-operation spans); reuse of physical slot is g-depth.
        s['ready_skew']=max(slot_lookup[case,j,q,i]['c1_end'] for j in range(4))-s['c1_end']
        if q*ns+i>=depth:
            pq,pi=divmod(q*ns+i-depth,ns);lq,li=divmod(q*ns+i-1,ns)
            s['reuse_skew']=max(0,max(slot_lookup[case,j,pq,pi]['end'] for j in range(4))-slot_lookup[case,r,lq,li]['end'])
        else: s['reuse_skew']=0
    def csvout(name,rows):
        fields=list(dict.fromkeys(k for r in rows for k in r))
        with (root/name).open('w') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    csvout('slots.csv',slots);csvout('kernels.csv',kernels); (root/'api.json').write_text(json.dumps(api,indent=1))
    per=[]; table=[]
    for case in ['off16','on16','graph16','recommended']:
        cc=[c for c in calls if c['case']==case and 1<=c['call']<=3]
        for c in cc:
            dur=sum(c['sum'].values())/1e6
            # Interval from preceding call's last copy end to current call's last copy end.
            prev=next(z for z in calls if (z['case'],z['rank'],z['call'])==(case,c['rank'],c['call']-1))
            assert abs(dur-(c['end']-prev['end'])/1e6)<1e-8
            per.append(dict(case=case,rank=c['rank'],call=c['call'],gpu_period_ms=dur,**{k:v/1e6 for k,v in c['sum'].items()},host_issue_ms=(c['host_issue_end']-c['host_issue_start'])/1e6,host_end_lead_ms=(c['end']-c['host_issue_end'])/1e6))
        rr=[r for r in per if r['case']==case];z=[s for s in slots if s['case']==case and 1<=s['call']<=3];n=len(rr)
        row={k:sum(r[k] for r in rr)/n for k in rr[0] if k not in ['case','rank','call']}
        row['c2_payload_GBps']=3*(1<<30)/(1e6*row['c2_active']); row['c1_payload_GBps']=(3 if case=='on16' else 2)*(1<<30)/(1e6*row['c1_active']);row['ready_skew_ms']=sum(s['ready_skew'] for s in z)/(1e6*n);row['reuse_skew_ms']=sum(s['reuse_skew'] for s in z)/(1e6*n)
        row['p2p_busy_pct']=100*row['c2_active']/row['gpu_period_ms'];table.append(dict(case=case,**row))
    csvout('periods.csv',per);csvout('breakdown.csv',table)
    bins=[]
    for (case,p),ns in copy_bins.items():
        bs=128<<20 if case=='recommended' else 16<<20;bins.append(dict(case=case,phase=p,count=len(ns),GBps=len(ns)*bs/sum(ns),p50_us=st.median(ns)/1e3,p10_us=st.quantiles(ns,n=10)[0]/1e3,p90_us=st.quantiles(ns,n=10)[-1]/1e3))
    csvout('phase_rates.csv',bins)
    for r in table:print(r['case'],{k:round(v,3) for k,v in r.items() if k!='case'})
    print('kernel counts:',C.Counter((k['case'],k['name']) for k in kernels));print('API examples:',[e for e in api if e['rank']==0 and e['call']==2])
    print('ranges, slots, incl all 5 calls:',len(windows),len(slots));conn.close()

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory',type=Path);main(parser.parse_args().directory.resolve())

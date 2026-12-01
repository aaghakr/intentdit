"""Diagnosis of the SPLA misses that remain after test-time projection: request not read by the parser, clipping
moves the centre, or other.

Analysis code first run as an inline script on 2026-11-26, kept unchanged here.
Only two things differ from the original code: the manual-reference CSV path is taken from --audit-template
(default = the original data/prompts/manual_references/fixed_parser_audit_{ds}.csv; relative paths are resolved
against the repository root) and the output path from --out.
Replaying the original code against the original references reproduced the original JSON byte for byte (2026-11-30).

Original output : experiments/paper_results/revision/mdpi_review/projection_miss_diagnosis.json
Adjudicated     : experiments/paper_results/adjudicated/revision/mdpi_review/projection_miss_diagnosis.json
Reproduce:
  python code/scripts/adjudicated_reruns/projection_miss_diagnosis.py --out <scratch>.json                       # original references
  python code/scripts/adjudicated_reruns/projection_miss_diagnosis.py --audit-template data/prompts/manual_references/fixed_parser_audit_{ds}_adjudicated.csv \
      --out experiments/paper_results/adjudicated/revision/mdpi_review/projection_miss_diagnosis.json
"""
import os as _os
import argparse as _argparse
_ap = _argparse.ArgumentParser(description=__doc__, formatter_class=_argparse.RawDescriptionHelpFormatter)
_ap.add_argument("--audit-template", default="data/prompts/manual_references/fixed_parser_audit_{ds}.csv",
                 help="manual-reference CSV, {ds} = pku/cgl; default = original pre-adjudication file")
_ap.add_argument("--out", required=True, help="output JSON (never point it at the original result file)")
_args = _ap.parse_args()
_out_abs = _os.path.abspath(_args.out)
_os.chdir(_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))  # code/, as originally
import torch, pandas as pd, numpy as np, sys, os, json
from collections import Counter
sys.path.insert(0,'.')
from cgbdm.text_spatial import parse_positions_from_prompt, get_class_map
F='../experiments/paper_figures/'
def cell(x,y): return (min(2,max(0,int(y*3))), min(2,max(0,int(x*3))))
N={'top':0,'middle':1,'bottom':2,'left':0,'center':1,'right':2}
def ce(c): r,cc=c.split('-'); return (N[r],N[cc])
res={}
for ds,nc in [('pku',4),('cgl',5)]:
    cmap=get_class_map(nc)
    P=pd.read_csv(f'../data/dataset/{ds}/split/csv/test_with_prompts_spatial.csv'); col='text_prompt' if 'text_prompt' in P else 'prompt'
    sp=P.groupby('poster_path')[col].first().to_dict()
    A=pd.read_csv(_os.path.join("..", _args.audit_template.format(ds=ds)))
    man={r.poster_path:(json.loads(r.manual_positions_json),str(r.text_prompt)) for _,r in A.iterrows()}
    for fam,model,tag in [('spatial','both_text_gated_scaled','spatial_proj'),('spatial','both_text_gated_scaled','spatial_noparser_proj'),('spatial','saliency_text','spatial_noparser_proj'),
                          ('freeform','both_text_gated_scaled','freeform_proj'),('freeform','both_text_gated_scaled','freeform_noparser_proj'),('freeform','saliency_text','freeform_noparser_proj')]:
        seeds=[1,2,3] if (ds=='pku' or model=='saliency_text') else [1,3,4]
        T=Counter()
        for s in seeds:
            f=F+f'rev_prompt_{ds}_vit_{model}_{tag}_trainseed{s}_inferseed1_test_output.pt'
            if not os.path.exists(f): T['missing_file']+=1; continue
            d=torch.load(f,weights_only=False)
            for name,rows in zip(d['img_names'],d['test_output'].numpy()):
                b=os.path.basename(name)
                if fam=='spatial': exp=parse_positions_from_prompt(str(sp.get(b,''))); parsed=exp
                else:
                    if b not in man: continue
                    exp,prompt=man[b]; parsed=parse_positions_from_prompt(prompt)
                cls=rows[:,0].astype(int); cx,cy,w,h=rows[:,1:].T
                x1=np.clip(cx-w/2,0,1);x2=np.clip(cx+w/2,0,1);y1=np.clip(cy-h/2,0,1);y2=np.clip(cy+h/2,0,1)
                for cname,cells in exp.items():
                    k=cmap.get(cname); ec=Counter(ce(c) for c in cells); pc_par=Counter(ce(c) for c in parsed.get(cname,[]))
                    pc=Counter(cell((x1[i]+x2[i])/2,(y1[i]+y2[i])/2) for i in range(16) if cls[i]==k)
                    rc=Counter(cell(cx[i],cy[i]) for i in range(16) if cls[i]==k)
                    for c,n in ec.items():
                        hit=min(n,pc.get(c,0)); miss=n-hit; T['req']+=n; T['hit']+=hit
                        if miss:
                            notparsed=max(0,n-pc_par.get(c,0)); np_=min(miss,notparsed)
                            T['miss_request_not_parsed']+=np_; rest=miss-np_
                            clip=min(rest,max(0,min(n,rc.get(c,0))-hit)); T['miss_clip_moves_center']+=clip; T['miss_other']+=rest-clip
        T=dict(T); m=T['req']-T['hit']
        T['share_clip']=T.get('miss_clip_moves_center',0)/m if m else 0; T['share_not_parsed']=T.get('miss_request_not_parsed',0)/m if m else 0
        res[f'{ds}/{model}/{tag}']=T; print(ds,model,tag,T)
json.dump(res,open(_out_abs,'w'),indent=1)

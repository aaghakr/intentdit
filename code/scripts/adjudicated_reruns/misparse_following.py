"""How often IntentDiT (gated, free-form; with and without parser positions) places requests that the parser misses
(manual_only), invents (parsed_only), or reads correctly (both), measured against the manual references.

Analysis code first run as an inline script on 2026-11-19, kept unchanged here.
Only two things differ from the original code: the manual-reference CSV path is taken from --audit-template
(default = the original data/prompts/manual_references/fixed_parser_audit_{ds}.csv; relative paths are resolved
against the repository root) and the output path from --out.
Replaying the original code against the original references reproduced the original JSON byte for byte (2026-11-30).

Original output : experiments/paper_results/revision/mdpi_review/misparse_following.json
Adjudicated     : experiments/paper_results/adjudicated/revision/mdpi_review/misparse_following.json
Reproduce:
  python code/scripts/adjudicated_reruns/misparse_following.py --out <scratch>.json                       # original references
  python code/scripts/adjudicated_reruns/misparse_following.py --audit-template data/prompts/manual_references/fixed_parser_audit_{ds}_adjudicated.csv \
      --out experiments/paper_results/adjudicated/revision/mdpi_review/misparse_following.json
"""
import os as _os
import argparse as _argparse
_ap = _argparse.ArgumentParser(description=__doc__, formatter_class=_argparse.RawDescriptionHelpFormatter)
_ap.add_argument("--audit-template", default="data/prompts/manual_references/fixed_parser_audit_{ds}.csv",
                 help="manual-reference CSV, {ds} = pku/cgl; default = original pre-adjudication file")
_ap.add_argument("--out", required=True, help="output JSON (never point it at the original result file)")
_args = _ap.parse_args()
_out_abs = _os.path.abspath(_args.out)
_os.chdir(_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", "..")))  # repo root, as originally
import json,pandas as pd,torch,numpy as np
from collections import Counter
CELLS=['top-left','top-center','top-right','middle-left','middle-center','middle-right','bottom-left','bottom-center','bottom-right']
CLS={'pku':{'Text':1,'Logo':2,'Underlay':3},'cgl':{'Text':1,'Logo':2,'Underlay':3,'Embellishment':4}}
def cell_of(cx,cy):
    c=min(int(cx*3),2); r=min(int(cy*3),2); return CELLS[r*3+c]
def mset(pos):  # {cls:[cells]} -> Counter of (cls,cell)
    c=Counter()
    for k,v in pos.items():
        for x in v: c[(k,x)]+=1
    return c
out={}
for ds in ['pku','cgl']:
    a=pd.read_csv(_args.audit_template.format(ds=ds))
    seeds=[1,2,3] if ds=='pku' else [1,3,4]
    res={}
    for tag in ['freeform','freeform_noparser']:
        hits={'parsed_only':[0,0],'manual_only':[0,0],'both':[0,0]}
        for s in seeds:
            d=torch.load(f'experiments/paper_figures/rev_prompt_{ds}_vit_both_text_gated_scaled_{tag}_trainseed{s}_inferseed1_test_output.pt',map_location='cpu')
            gen={}
            for n,row in zip(d['img_names'],d['test_output'].numpy()):
                g=Counter()
                inv={v:k for k,v in CLS[ds].items()}
                for r in row:
                    if int(r[0])==0: continue
                    g[(inv.get(int(r[0])),cell_of(r[1],r[2]))]+=1
                gen[str(n).split('/')[-1]]=g
            for _,row in a.iterrows():
                p=mset(json.loads(row.parser_positions_json)); m=mset(json.loads(row.manual_positions_json))
                g=gen.get(row.poster_path)
                if g is None: continue
                for grp,ms in [('parsed_only',p-m),('manual_only',m-p),('both',p&m)]:
                    for k,cnt in ms.items():
                        hits[grp][0]+=min(cnt,g[k]); hits[grp][1]+=cnt
        res[tag]={k:{'hit_rate':round(v[0]/max(v[1],1),3),'requests':v[1]//len(seeds)} for k,v in hits.items()}
    n_mis=sum(1 for _,row in a.iterrows() if mset(json.loads(row.parser_positions_json))!=mset(json.loads(row.manual_positions_json)))
    res['prompts_with_position_error']=n_mis; res['prompts']=len(a)
    out[ds]=res
print(json.dumps(out,indent=1))
json.dump(out,open(_out_abs,'w'),indent=1)

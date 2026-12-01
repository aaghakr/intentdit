"""Share of none/partial/fully positioned prompts (template families, free-form by manual references and by parser).

Analysis code first run as an inline script on 2026-11-19, kept unchanged here.
Only two things differ from the original code: the manual-reference CSV path is taken from --audit-template
(default = the original data/prompts/manual_references/fixed_parser_audit_{ds}.csv; relative paths are resolved
against the repository root) and the output path from --out.
Replaying the original code against the original references reproduced the original JSON byte for byte (2026-11-30).

Original output : experiments/paper_results/revision/mdpi_review/partial_prompt_rates.json
Adjudicated     : experiments/paper_results/adjudicated/revision/mdpi_review/partial_prompt_rates.json
Reproduce:
  python code/scripts/adjudicated_reruns/partial_prompt_rates.py --out <scratch>.json                       # original references
  python code/scripts/adjudicated_reruns/partial_prompt_rates.py --audit-template data/prompts/manual_references/fixed_parser_audit_{ds}_adjudicated.csv \
      --out experiments/paper_results/adjudicated/revision/mdpi_review/partial_prompt_rates.json
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))
import argparse as _argparse
_ap = _argparse.ArgumentParser(description=__doc__, formatter_class=_argparse.RawDescriptionHelpFormatter)
_ap.add_argument("--audit-template", default="data/prompts/manual_references/fixed_parser_audit_{ds}.csv",
                 help="manual-reference CSV, {ds} = pku/cgl; default = original pre-adjudication file")
_ap.add_argument("--out", required=True, help="output JSON (never point it at the original result file)")
_args = _ap.parse_args()
import json, pandas as pd, sys
from cgbdm.text_spatial import parse_positions_from_prompt
from utils.metric import _parse_prompt_counts
root='/home/viplab/Aagha/Archive/intent_aware_layout_generation/'
out={}
for ds in ['pku','cgl']:
    r={}
    # template families (parser-read): requested vs positioned
    for fam,f in [('basic','test_with_prompts_basic.csv'),('enhanced','test_with_prompts_enhanced.csv'),('advanced','test_with_prompts_advanced.csv'),('spatial','test_with_prompts_spatial.csv'),('rich','test_with_rich_prompts.csv')]:
        d=pd.read_csv(f'{root}data/dataset/{ds}/split/csv/{f}')
        col='text_prompt' if 'text_prompt' in d else d.columns[-1]
        stats={'none':0,'partial':0,'full':0}
        for p in d[col].astype(str):
            req=sum(_parse_prompt_counts(p).values()); pos=sum(len(v) for v in parse_positions_from_prompt(p).values())
            stats['none' if pos==0 else ('partial' if req>pos else 'full')]+=1
        n=len(d); r[fam]={k:round(v/n,3) for k,v in stats.items()}|{'n':n}
    # free-form with manual references
    a=pd.read_csv(_os.path.join(root, _args.audit_template.format(ds=ds)))
    stats={'none':0,'partial':0,'full':0}; open_elems=0; tot=0
    for _,row in a.iterrows():
        c=json.loads(row.manual_counts_json); p=json.loads(row.manual_positions_json)
        req=sum(c.values()); pos=sum(min(len(p.get(k,[])),c.get(k,0)) for k in c)
        stats['none' if pos==0 else ('partial' if req>pos else 'full')]+=1; open_elems+=req-pos; tot+=req
    n=len(a); r['freeform_manual']={k:round(v/n,3) for k,v in stats.items()}|{'n':n,'open_element_share':round(open_elems/tot,3)}
    # parser view of free-form
    stats={'none':0,'partial':0,'full':0}
    for p in a.text_prompt:
        req=sum(_parse_prompt_counts(p).values()); pos=sum(len(v) for v in parse_positions_from_prompt(p).values())
        stats['none' if pos==0 else ('partial' if req>pos else 'full')]+=1
    r['freeform_parser']={k:round(v/n,3) for k,v in stats.items()}
    out[ds]=r
print(json.dumps(out,indent=1))
json.dump(out,open(_args.out,'w'),indent=1)

"""Read actual saved Table 1, retain assignment originals, assert exact sequence identity."""
import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.hp_model import expand
from src.logging_utils import atomic_json

class Tables(HTMLParser):
    def __init__(self):
        super().__init__(); self.tables=[]; self.table=None; self.row=None; self.cell=None; self.meta={}
    def handle_starttag(self,tag,attrs):
        attrs=dict(attrs)
        if tag=='meta' and attrs.get('name','').startswith('citation_'):
            self.meta.setdefault(attrs['name'],[]).append(attrs.get('content',''))
        if tag=='table' and self.table is None: self.table=[]
        elif tag=='tr' and self.table is not None: self.row=[]
        elif tag in ('td','th') and self.row is not None: self.cell=[]
    def handle_data(self,data):
        if self.cell is not None: self.cell.append(data)
    def handle_endtag(self,tag):
        if tag in ('td','th') and self.cell is not None:
            self.row.append(''.join(self.cell).strip()); self.cell=None
        elif tag=='tr' and self.row is not None:
            self.table.append(self.row); self.row=None
        elif tag=='table' and self.table is not None:
            self.tables.append(self.table); self.table=None

def main():
    parser=Tables(); parser.feed(Path('references/PMC4030990.html').read_text())
    candidates=[t for t in parser.tables if len(t)==11 and len(t[0])==4 and t[1][0]=='HP1']
    assert len(candidates)==1
    rows=candidates[0]
    assert 'bench' in rows[0][2],rows[0]
    paper={row[0]:{'expanded':row[1].upper(),'reference_energy':int(row[2].replace('−','-'))} for row in rows[1:]}
    assert len(paper)==10 and all(len(v['expanded'])==48 for v in paper.values())
    atomic_json('data/paper_table1.json',{'source':'https://pmc.ncbi.nlm.nih.gov/articles/PMC4030990/#tab1',
                'columns':rows[0],'citation':parser.meta,'benchmarks':paper})
    active=Path('data/benchmarks.json'); original_path=Path('data/benchmarks_original.json')
    if not original_path.exists(): atomic_json(original_path,json.loads(active.read_text()))
    original=json.loads(original_path.read_text()); benchmarks=json.loads(active.read_text()); audit=[]
    corrections={1:'HPH2P2H4PH3P2H2P2HPH3PHPH2P2H2P3HP8H2',
                 10:'PH2P6H2P3H3PHP2HPH2(P2H)2P2H2P2H7P2H2'}
    for i in range(1,11):
        bid=f'hp48_{i:02d}'; b=next(x for x in benchmarks if x['id']==bid)
        orig=next(x for x in original if x['id']==bid); p=paper[f'HP{i}']
        corrected=corrections.get(i,orig['compressed']); expanded=expand(corrected)
        assert expanded==p['expanded'],(bid,'Sequence differs from paper Table 1')
        assert orig['reference_energy']==p['reference_energy'],(bid,'Energy differs')
        if i in corrections:
            b.update(compressed=corrected,expanded=expanded,length=48,enabled=True,
                     reference_status='paper_table1_corrected_assignment_typo',
                     source='https://pmc.ncbi.nlm.nih.gov/articles/PMC4030990/',
                     original_compressed=orig['compressed'],original_expanded=orig['expanded'])
        # Existing 8 benchmark records remain unchanged to preserve completed-run fingerprints.
        audit.append({'id':bid,'paper_id':f'HP{i}','original_compressed':orig['compressed'],
                      'original_expanded':orig['expanded'],'original_length':len(orig['expanded']),
                      'corrected_compressed':corrected,'corrected_expanded':expanded,
                      'paper_expanded':p['expanded'],'corrected_length':len(expanded),
                      'full_sequence_matches_table1':expanded==p['expanded'],
                      'original_matches_table1':orig['expanded']==p['expanded'],
                      'reference_energy':p['reference_energy'],'reference_matches_table1':True,
                      'changed':i in corrections})
    atomic_json(active,benchmarks); atomic_json('data/benchmark_audit.json',audit)
    print(json.dumps(parser.meta,ensure_ascii=False,indent=2))
    for row in audit: print(row['id'],'full sequence match:',row['full_sequence_matches_table1'],'changed:',row['changed'])

if __name__=='__main__': main()

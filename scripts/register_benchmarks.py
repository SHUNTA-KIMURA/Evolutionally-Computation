"""Transcribed from the assignment, retrieved 2026-12-02; no inferred optima."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.hp_model import expand
from src.logging_utils import atomic_json
ROWS=[
('HPH2P2H4PH3P2H2P2HPH2PHPH2P2H2P3HP8H2',-32),
('H4PH2PH5P2HP2H2P2HP6HP2HP3HP2H2P2H3PH',-34),
('PHPH2PH6P2HPHP2HPH2(PH)2P3H(P2H2)2P2HPHP2HP',-34),
('PHPH2P2HPH3P2H2PH2P3H5P2HPH2(PH)2P4HP2(HP)2',-33),
('P2HP3HPH4P2H4PH2PH3P2(HP)2HP2HP6H2PH2PH',-32),
('H3P3H2PH(PH2)3PHP7HPHP2HP3HP2H6PH',-32),
('PHP4HPH3PHPH4PH2PH2P3HPHP3H3(P2H2)2P3H',-32),
('PH2PH3PH4P2H3P6HPH2P2H2PHP3H2(PH)2PH2P3',-31),
('(PH)2P4(HP)2HP2HPH6P2H3PHP2HPH2P2HPH3P4H',-34),
('PH2P6H2P3H3PHP2HPH2(P2H)2P2H2P2H7P2H',-33)]
bench=[]
for i,(compressed,reference) in enumerate(ROWS,1):
    seq=expand(compressed)
    bench.append(dict(id=f'hp48_{i:02d}',compressed=compressed,expanded=seq,length=len(seq),declared_length=48,enabled=len(seq)==48,
                      reference_energy=reference,reference_status='assignment_target' if len(seq)==48 else 'unresolved_length_mismatch',
                      source='https://www.iba.t.u-tokyo.ac.jp/iba/AI/report.html'))
for name,seq,e in [('short4','HPPH',-1),('short6','HHPPHH',-2),('short8','HPPHPPHH',-3)]:
    bench.append(dict(id=name,compressed=seq,expanded=seq,length=len(seq),reference_energy=e,
                      enabled=True,reference_status='to_be_verified_by_enumeration',source='constructed for this baseline'))
atomic_json('data/benchmarks.json',bench)

if Path("references/PMC4030990.html").exists():
    from scripts.audit_benchmarks import main as audit
    audit()

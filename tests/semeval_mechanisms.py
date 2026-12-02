"""CPU/stdlib checks for decision, retrieval, window and scoring edge cases."""
from pathlib import Path
from collections import Counter,defaultdict
import ast,sqlite3,unicodedata

ROOT=Path(__file__).resolve().parents[1]
namespace={'Counter':Counter,'defaultdict':defaultdict,'unicodedata':unicodedata}
names={'lookup_entity','reciprocal_rank_fusion','aer_partial_credit',
       'code_window_starts','cross_variant_consensus',
       'political_evasion_route','narrative_route'}
for year in [2025,2026]:
    source=ast.parse((ROOT/f'examples/semeval{year}/mechanisms.py').read_text())
    selected=[node for node in source.body if isinstance(node,ast.FunctionDef) and node.name in names]
    exec(compile(ast.Module(body=selected,type_ignores=[]),f'mechanisms-{year}','exec'),namespace)

db=sqlite3.connect(':memory:')
db.execute('CREATE TABLE aliases(qid TEXT,alias_norm TEXT,lang TEXT,translation TEXT)')
db.execute('INSERT INTO aliases VALUES (?,?,?,?)',('Q1','les misérables','vi','Những người khốn khổ'))
assert namespace['lookup_entity'](db,' LES  MISÉRABLES ','vi')==[('Q1','Những người khốn khổ')]
assert namespace['lookup_entity'](db,"' OR 1=1 --",'vi')==[]
assert namespace['lookup_entity'](db,'les misérables','de')==[]

rrf=namespace['reciprocal_rank_fusion']
assert rrf([['a','b'],['b','a']])==['a','b']
assert rrf([['a','a','b'],['b','a']])[0]=='a'
assert rrf([[],['x']],top_k=1)==['x']

credit=namespace['aer_partial_credit']
assert credit(['A','B'],['A','B'])==1
assert credit(['A'],['A','B'])==0.5
assert credit([],['A'])==0
assert credit(['A','C'],['A','B'])==0
assert credit(['A','A'],['A'])==1

for length in [1,511,512,513,1025,1537]:
    starts=namespace['code_window_starts'](length)
    covered={position for start in starts for position in range(start,min(start+512,length))}
    assert covered==set(range(length)),(length,starts)
    assert len(starts)==len(set(starts))

rows=[{'question_key':'food from Iran','prediction_text':answer,'choices':['falafel','tacos']}
      for answer in ['falafel','falafel','falafel','falafel','tacos']]
rows.append({'question_key':'food from Mexico','prediction_text':'tacos','choices':['falafel','tacos']})
assert namespace['cross_variant_consensus'](rows)==['falafel']*5+['tacos']

routes=namespace['political_evasion_route']
assert routes({'label':'NR','confidence':'High'},lambda:'review',lambda:'reason',{'NR'})==('NR','accept_gate')
assert routes({'label':'NR','confidence':'Low'},lambda:'review',lambda:'reason',{'NR'})==('review','nine_way_review')
assert routes({'label':'OTHER','confidence':'High'},lambda:'review',lambda:'reason',{'NR'})==('reason','reply_differentiation')
assert namespace['narrative_route'](['A','A','A','B'],lambda:'B')==('A','direct')
assert namespace['narrative_route'](['A','B'],lambda:'B')==('B','decomposed')
print('PASS: SQL parameter binding/normalization, RRF, causal partial credit, complete code-window coverage, cultural grouping and selective routing.')

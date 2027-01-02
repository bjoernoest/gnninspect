import json,sys,statistics as st
A=[]
def p(a,b): return f"{a}/{b}={a/max(b,1):.1%}"
def rep(name,R,acc):
    iso=sum(r['isolated'] for r in R); R=[r for r in R if not r['isolated']]; n=len(R)
    print(f"\n## {name} acc {min(acc):.3f}-{max(acc):.3f} mean {st.mean(acc):.3f}, cases {n}, isolated {iso}")
    print(" message share of subgraph",f"{sum(r['message'] for r in R)/sum(r['subgraph'] for r in R):.1%}", "median message edges",st.median(r['message'] for r in R))
    for t in('t0.2','t0.5'): print(" ",t,"kept every message edge",p(sum(r['sel'][t]['kept_msg']==r['message'] for r in R),n),"share of message edges kept",f"{sum(r['sel'][t]['kept_msg'] for r in R)/sum(r['message'] for r in R):.1%}","non-message kept",sum(r['sel'][t]['kept']-r['sel'][t]['kept_msg'] for r in R))
    al=[r for r in R if r['alone']]; gr=[r for r in R if not r['alone']]
    c=lambda S:p(sum(r['correct'] for r in S),len(S))
    print(" same label without any edges",p(len(al),n),"| correct: alone",c(al),"needs graph",c(gr),"| score>=.9 alone",p(sum(r['alone'] for r in R if r['score']>=.9),sum(r['score']>=.9 for r in R)))
    for k in ('t0.2','t0.5','top0.1','top0.25','top0.5','rnd0.1','rnd0.25','rnd0.5'):
        q=lambda S,f:p(sum(r['sel'][k][f] for r in S),len(S)); z=lambda S:p(sum(not r['sel'][k]['minus'] for r in S),len(S))
        both=[r for r in R if not r['sel'][k]['plus'] and not r['sel'][k]['minus']]
        print(f"  {k:8} removing changes: all {q(R,'plus')} alone {q(al,'plus')} needs-graph {q(gr,'plus')} | keeping suffices: all {z(R)} alone {z(al)} needs-graph {z(gr)} | suff-not-nec {p(len(both),n)}, of which alone {p(sum(r['alone'] for r in both),len(both))}")
T=[];TA=[]
for s in ('Cora','CiteSeer','PubMed'):
    d=json.load(open(f'n_{s}.json')); rep(s,d['rows'],d['accuracy']); T+=d['rows'];TA+=d['accuracy']
rep('ALL',T,TA)

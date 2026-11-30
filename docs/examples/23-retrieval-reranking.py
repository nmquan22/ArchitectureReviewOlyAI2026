from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
corpus=['battery life lasts ten hours','screen brightness is low',
    'food contains toxic metal','fast clean delivery']
v=TfidfVectorizer(ngram_range=(1,2)); docs=v.fit_transform(corpus)
query=v.transform(['battery lasts hours'])
scores=cosine_similarity(query,docs)[0]
rank=scores.argsort()[::-1]
assert rank[0]==0
sparse=[0,1,2]; dense=[1,0,3]
rrf={i:sum(1/(60+r.index(i)+1) for r in (sparse,dense) if i in r)
    for i in set(sparse+dense)}
print('retrieved',rank.tolist(),'RRF',sorted(rrf,key=rrf.get,reverse=True))

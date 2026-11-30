from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
texts=['fresh salad safe','clean water safe','toxic metal detected',
    'poison in food','safe clean meal','metal contamination toxic']
y=[0,0,1,1,0,1]
m=make_pipeline(TfidfVectorizer(analyzer='char',ngram_range=(3,5)),
    LogisticRegression(max_iter=300))
m.fit(texts,y)
p=m.predict_proba(['toxic contamination','fresh clean meal'])
assert p.shape==(2,2)
print(p.tolist())

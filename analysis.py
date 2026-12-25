import pandas as pd, numpy as np, sklearn
from pathlib import Path
from urllib.request import urlretrieve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import confusion_matrix
def load(tag):
    name = 'pml-'+tag+'.csv'
    if not Path(name).exists():
        urlretrieve('https://d396qusza40orc.cloudfront.net/predmachlearn/'+name,name)
    return pd.read_csv(name,low_memory=False)
train,test=load('training'),load('testing')
X=train.filter(regex=r'^(roll|pitch|yaw|total_accel|gyros|accel|magnet)_').select_dtypes('number').dropna(axis=1)
y=train.classe
assert X.shape==(19622,52) and len(test)==20
g=train.num_window
cv=StratifiedGroupKFold(5,shuffle=True,random_state=42)
model=ExtraTreesClassifier(n_estimators=150,random_state=42,n_jobs=4)
pred=y.copy()
for i,(a,b) in enumerate(cv.split(X,y,g)):
    assert not set(g.iloc[a]).intersection(g.iloc[b])
    pred.iloc[b]=model.fit(X.iloc[a],y.iloc[a]).predict(X.iloc[b])
    print(i+1,len(b),round((pred.iloc[b]==y.iloc[b]).mean(),5),flush=True)
print(sklearn.__version__,g.nunique(),(pred!=y).sum(),(pred==y).mean(),confusion_matrix(y,pred))
answers=model.fit(X,y).predict(test[X.columns])
pd.DataFrame(dict(problem_id=test.problem_id,classe=answers)).to_csv('predictions.csv',index=False)
print(answers)

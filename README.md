# Predicting barbell lift technique from wearable sensors

**Nam Nguyen · Practical Machine Learning**

## How well can a model distinguish five lifting styles?

The model classified **18,257 of 19,622 readings correctly (93.04% accuracy)** in grouped cross-validation. For another recording window from the same study population, my estimated error is **6.96%**. This estimate does not establish performance on a new participant.

## Data and predictors

Six participants performed lifts in five ways. The outcome, `classe`, distinguishes correct form (A) from four incorrect variations (B–E). I kept 52 complete numeric measurements from the belt, arm, forearm and dumbbell. These capture orientation, acceleration, rotation and magnetic field readings. The selection excludes sparse window summaries, identifiers, timestamps and participant names. The model never uses the window number as a predictor.

I chose 150 extremely randomized trees (Extra Trees) to capture interactions between body position and movement without requiring a linear relationship or common measurement scale. Each tree uses randomized split thresholds, and the ensemble averages class probabilities. I fixed the model settings before validation. Always predicting A, the most frequent class, would classify only 28.44% of these rows correctly.

## Testing on separate recording windows

Neighboring readings can be nearly identical. A random row split could therefore inflate accuracy. I used five stratified group folds, keeping each of the 858 window IDs in a single fold while aiming for similar class proportions. Each fold served once as validation data while the other four trained the model. The code checks for overlapping windows.

| Fold | Held-out readings | Accuracy |
|---|---:|---:|
| 1 | 3,925 | 93.68% |
| 2 | 3,926 | 92.72% |
| 3 | 3,921 | 90.79% |
| 4 | 3,924 | 93.78% |
| 5 | 3,926 | 94.24% |

The pooled error equals 1,365 incorrect predictions divided by 19,622 held-out predictions. Participants can appear in both training and validation. Before using this model with unfamiliar lifters, I would repeat the evaluation holding out one participant at a time.

## Where the model made mistakes

Rows show observed classes and columns show predicted classes.

| Actual | A | B | C | D | E |
|---|---:|---:|---:|---:|---:|
| A | 5530 | 39 | 8 | 0 | 3 |
| B | 294 | 3306 | 181 | 6 | 10 |
| C | 2 | 237 | 3110 | 66 | 7 |
| D | 15 | 29 | 251 | 2899 | 22 |
| E | 13 | 42 | 74 | 66 | 3412 |

The most common error was calling B correct form (294 readings). For a coaching application, this could falsely reassure a lifter. I would examine B examples before relying on automatic feedback.

## Final predictions and reproducibility

I refit the model on all labeled rows and predicted the 20 test cases in problem ID order. Running the script saves the estimates locally in predictions.csv for the separate course quiz. The course test file has no labels, so its accuracy is unknown.

Run `python -m pip install -r requirements.txt` and then `python analysis.py` in the repository directory. The script downloads both CSVs if absent. The following code reproduces the fold results and predictions.

Data credit: Velloso et al., *Qualitative Activity Recognition of Weight Lifting Exercises* (2013), [Weight Lifting Exercise Dataset](https://web.archive.org/web/20161224072740/http://groupware.les.inf.puc-rio.br/har). Course files: [training](https://d396qusza40orc.cloudfront.net/predmachlearn/pml-training.csv) and [testing](https://d396qusza40orc.cloudfront.net/predmachlearn/pml-testing.csv).

```python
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
```

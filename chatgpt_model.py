"""MLNN 2026A. Run python chatgpt_model.py from the repository root.

The default experiment uses NumPy. Each stage writes intermediate tables to
a temporary folder. Only aggregate PNG images are retained in figures/.
"""
import sys
import shutil
import tempfile
from contextlib import chdir

import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd

SEED=42
COLS=['Pregnancies','Glucose','Pressure','Skin','Insulin','BMI','Pedigree','Age']
SPLITS=['80_20','70_30']

def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-40,40)))

def metrics(y,p):
    assert len(y)==len(p) and np.isfinite(p).all() and np.all((0<=p)&(p<=1))
    tn,fp,fn,tp=np.bincount(2*y.astype(int)+(p>=.5),minlength=4).tolist()
    r=tp/(tp+fn)
    s=tn/(tn+fp)
    q=np.clip(p,1e-12,1-1e-12)
    # Average ranks account for tied scores in the AUC calculation.
    n=tp+fn
    auc=(pd.Series(p).rank().to_numpy()[y==1].sum()-n*(n+1)/2)/(n*(tn+fp))
    return dict(balanced_accuracy=(r+s)/2,recall=r,specificity=s,
                precision=tp/max(1,tp+fp),f1=2*tp/(2*tp+fp+fn),
                accuracy=(tp+tn)/len(y),auc=auc,
                logloss=-np.mean(y*np.log(q)+(1-y)*np.log1p(-q)),
                tn=tn,fp=fp,fn=fn,tp=tp)

def prepare(train,other,flags,scale):
    """Fit transformations on train only. Ignore record_id, fold and label."""
    a,b=train[COLS].copy(),other[COLS].copy()
    med=a.median()
    def design(x):
        z=x.fillna(med)
        if flags:
            z=z.join(x.drop(columns='Pedigree').isna().astype(float).add_suffix('_missing'))
        return z.to_numpy(float)
    x,v=design(a),design(b)
    if scale:
        mu=x.mean(0)
        sd=x.std(0)
        sd[sd==0]=1
        x,v=(x-mu)/sd,(v-mu)/sd
    assert np.isfinite(x).all() and np.isfinite(v).all()
    return x,v

def logistic(x,y,v,ridge):
    """Newton iterations for summed binary cross entropy + ridge/2 * ||w||²."""
    x=np.c_[np.ones(len(x)),x]
    w=np.zeros(x.shape[1])
    penalty=np.diag([0.]+[ridge]*(len(w)-1))
    for _ in range(60):
        p=sigmoid(x@w)
        h=x.T@((p*(1-p))[:,None]*x)+penalty
        delta=np.linalg.solve(h,x.T@(p-y)+penalty@w)
        w-=delta
        if np.max(abs(delta))<1e-9:
            break
    return sigmoid(np.c_[np.ones(len(v)),v]@w)

def tree(x,g,h,depth,rng,forest,minimum,reg):
    """Weighted CART or exact greedy second-order boosting tree.
    Forest: g=label*weight, h=weight. Maximising sum(G²/H) on the
    children is equivalent to minimising weighted binary Gini impurity.
    Boost: g=y-p (negative gradient), h=p*(1-p). Newton leaf = G/(H+lambda).
    """
    G,H=g.sum(),h.sum()
    leaf=G/(H+reg)
    if depth==0 or len(x)<2*minimum or (forest and (G==0 or G==H)):
        return leaf
    features=np.arange(x.shape[1])
    if forest:
        features=rng.choice(features,max(1,int(np.sqrt(len(features)))),replace=False)
    z=x[:,features]
    idx=z.argsort(axis=0,kind='stable')
    z=np.take_along_axis(z,idx,axis=0)
    L=g[idx].cumsum(0)[:-1]
    W=h[idx].cumsum(0)[:-1]
    sizes=np.arange(1,len(x))[:,None]
    valid=(z[:-1]<z[1:])&(sizes>=minimum)&(sizes<=len(x)-minimum)
    if not forest:
        valid &= (W>=1)&(H-W>=1)
    gain=L**2/(W+reg)+(G-L)**2/(H-W+reg)-G**2/(H+reg)
    gain[~valid]=-np.inf
    i,j=np.unravel_index(gain.argmax(),gain.shape)
    if gain[i,j]<=1e-12:
        return leaf
    f=features[j]
    threshold=(z[i,j]+z[i+1,j])/2
    left=x[:,f]<=threshold
    def child(mask):
        return tree(x[mask],g[mask],h[mask],depth-1,rng,forest,minimum,reg)
    return f,threshold,child(left),child(~left)

def predict(t,x):
    if not isinstance(t,tuple):
        return np.full(len(x),t)
    f,cut,a,b=t
    mask=x[:,f]<=cut
    out=np.empty(len(x))
    if mask.any():
        out[mask]=predict(a,x[mask])
    if (~mask).any():
        out[~mask]=predict(b,x[~mask])
    return out

def ensemble(x,y,v,model,c,steps,seed):
    rng=np.random.default_rng(seed)
    forest=model=='RF'
    weights=np.where(y==1,(len(y)-y.sum())/y.sum(),1.) if c['balance'] else np.ones(len(y))
    if forest:
        total=np.zeros(len(v))
    else:
        # A zero margin gives a fixed starting probability of 0.5.
        both=np.vstack([x,v])
        margin=np.zeros(len(both))
    for k in range(1,max(steps)+1):
        if forest:
            ids=rng.integers(0,len(y),len(y))
            t=tree(x[ids],(y*weights)[ids],weights[ids],c['depth'],rng,True,c['leaf'],0.)
            total+=predict(t,v)
        else:
            p=sigmoid(margin[:len(y)])
            t=tree(x,(y-p)*weights,p*(1-p)*weights,c['depth'],rng,False,1,c['reg'])
            margin+=c['lr']*predict(t,both)
        if k in steps:
            yield k,total/k if forest else sigmoid(margin[len(y):])

def official_tree(x,y,v,model,c,steps,seed):
    """Optional independent rerun, not an assertion of numerical equivalence."""
    from sklearn.ensemble import RandomForestClassifier
    from xgboost import XGBClassifier
    for k in steps:
        common=dict(n_estimators=k,max_depth=c['depth'],random_state=seed,n_jobs=1)
        if model=='RF':
            clf=RandomForestClassifier(**common,max_features='sqrt',min_samples_leaf=c['leaf'],
                class_weight='balanced' if c['balance'] else None)
        else:
            clf=XGBClassifier(**common,objective='binary:logistic',eval_metric='logloss',
                tree_method='exact',base_score=.5,learning_rate=c['lr'],reg_lambda=c['reg'],
                min_child_weight=1,scale_pos_weight=(len(y)-y.sum())/y.sum() if c['balance'] else 1.)
        yield k,clf.fit(x,y).predict_proba(v)[:,1]

def network(x,y,v,c,steps,seed):
    """One hidden layer, ReLU, sigmoid, mean BCE + L2/2, mini-batch Adam."""
    rng=np.random.default_rng(seed)
    d,h=x.shape[1],c['width']
    w=[rng.normal(size=(d,h))*np.sqrt(2/d),np.zeros(h),
       rng.normal(size=h)/np.sqrt(h),np.zeros(1)]
    m=[np.zeros_like(a) for a in w]
    u=[np.zeros_like(a) for a in w]
    def forward(a):
        hidden=np.maximum(a@w[0]+w[1],0.)
        return hidden,sigmoid(hidden@w[2]+w[3])
    tick=0
    for epoch in range(1,max(steps)+1):
        ids=rng.permutation(len(x))
        for start in range(0,len(x),32):
            j=ids[start:start+32]
            a=x[j]
            hidden,p=forward(a)
            error=(p-y[j])/len(j)
            dh=error[:,None]*w[2]*(hidden>0)
            grads=[a.T@dh+c['l2']*w[0],dh.sum(0),
                   hidden.T@error+c['l2']*w[2],np.array([error.sum()])]
            tick+=1
            for i,g in enumerate(grads):
                m[i]=.9*m[i]+.1*g
                u[i]=.999*u[i]+.001*g*g
                w[i]-=c['lr']*(m[i]/(1-.9**tick))/(np.sqrt(u[i]/(1-.999**tick))+1e-8)
        if epoch in steps:
            yield epoch,forward(v)[1]

def grid():
    yield 'Prior',dict(flags=False),[1]
    for flags in [False,True]:
        for ridge in [1.,10.,100.]:
            yield 'Logistic',dict(flags=flags,ridge=ridge),[1]
        for balance in [False,True]:
            for depth,leaf in [(4,5),(8,2)]:
                yield 'RF',dict(flags=flags,balance=balance,depth=depth,leaf=leaf),[50,125]
            for depth in [2,3]:
                for lr in [.04,.10]:
                    yield 'XGB',dict(flags=flags,balance=balance,depth=depth,lr=lr,reg=2.),[25,60,100]
        for width in [8,16]:
            for lr in [.001,.005]:
                for l2 in [.0001,.01]:
                    yield 'ANN',dict(flags=flags,width=width,lr=lr,l2=l2),[10,25,50,100]

def run(train,other,model,c,steps,seed,official):
    x,v=prepare(train,other,c['flags'],model in ['Logistic','ANN'])
    y=train.Outcome.to_numpy(float)
    if model=='Prior':
        yield 1,np.full(len(v),y.mean())
    elif model=='Logistic':
        yield 1,logistic(x,y,v,c['ridge'])
    elif model=='ANN':
        yield from network(x,y,v,c,steps,seed)
    else:
        method=official_tree if official else ensemble
        yield from method(x,y,v,model,c,steps,seed)

def tune(t,split,official):
    rows=[]
    assert set(t.fold)=={1,2,3,4,5} and t.record_id.is_unique
    for fold in range(1,6):
        a,b=t[t.fold!=fold],t[t.fold==fold]
        print(split,'fold',fold,flush=True)
        for model,c,steps in grid():
            for k,p in run(a,b,model,c,steps,SEED+fold,official):
                rows.append(dict(split=split,model=model,params=json.dumps(c,sort_keys=True),
                     step=k,fold=fold,**metrics(b.Outcome.to_numpy(),p)))
    return pd.DataFrame(rows)

def fit_models():
    ap=argparse.ArgumentParser()
    ap.add_argument('--official',action='store_true')
    ap.add_argument('--data',type=Path,default=Path('preprocessed'))
    args=ap.parse_args([])
    out=Path('results_official' if args.official else 'results_numpy')
    out.mkdir(exist_ok=True)
    dirs={s:args.data/('split_'+s) for s in SPLITS}
    training={s:pd.read_csv(d/'raw_train.csv') for s,d in dirs.items()}
    # Complete both searches before accessing either holdout.
    folds=pd.concat([tune(training[s],s,args.official) for s in SPLITS],ignore_index=True)
    folds.to_csv(out/'fold_scores.csv',index=False)
    scores=folds.groupby(['split','model','params','step'],as_index=False).agg(
        mean_ba=('balanced_accuracy','mean'),sd_ba=('balanced_accuracy','std'),
        mean_loss=('logloss','mean'),mean_auc=('auc','mean'),mean_recall=('recall','mean'))
    scores=scores.sort_values(['mean_ba','mean_loss','step','params'],ascending=[False,True,True,True])
    scores.to_csv(out/'search.csv',index=False)
    best=scores.drop_duplicates(['split','model']).sort_values(['split','model'])
    best.to_csv(out/'selected.csv',index=False)
    results=[]
    for s,d in dirs.items():
        train=training[s]
        # Test CSV contains imputed values and original missing flags.
        # Recover the missing cells so the same training-only transform is applied.
        test=pd.read_csv(d/'X_test.csv')
        y=pd.read_csv(d/'y_test.csv').Outcome.to_numpy()
        for f in COLS:
            if f+'_missing' in test:
                test.loc[test[f+'_missing']==1,f]=np.nan
        xa,xb=prepare(train,test,True,False)
        assert np.allclose(xa,pd.read_csv(d/'X_train.csv').to_numpy())
        assert np.allclose(xb,pd.read_csv(d/'X_test.csv').to_numpy())
        assert not set(map(tuple,xa)).intersection(map(tuple,xb))
        pred=pd.DataFrame({'observed':y})
        for r in best[best.split==s].itertuples():
            c=json.loads(r.params)
            _,p=next(run(train,test,r.model,c,[r.step],SEED,args.official))
            pred[r.model]=p
            results.append(dict(split=s,model=r.model,**metrics(y,p)))
        pred.to_csv(out/f'probabilities_{s}.csv',index=False)
    result=pd.DataFrame(results)
    result.to_csv(out/'holdout.csv',index=False)
    print(best.to_string(index=False))
    print(result.to_string(index=False))



def prepare_splits(workbook):
    from pathlib import Path
    import argparse
    import numpy as np
    import pandas as pd

    SEED = 42
    FEATURES = ['Pregnancies','Glucose','Pressure','Skin','Insulin','BMI','Pedigree','Age']
    HEADERS = ['Pregnancies','glucose_level (mg/dL)','Blood Pressure','SKIN_THICKNESS',
               'Insulin (mu U/ml)','BMI','Diabetes_Pedigree_Func','Age','Outcome / Target']
    ZERO_CODES = ['Glucose','Pressure','Skin','Insulin','BMI']
    # Fixed a priori so train, validation and test always have the same schema.
    FLAGS = [c for c in FEATURES if c != 'Pedigree']

    def read_sheet(path):
        if path.suffix.lower()=='.tsv':
            raw = pd.read_csv(path, sep='\t', quoting=3, dtype=str, na_filter=False)
        else:
            sheet = pd.read_excel(path, sheet_name='Data', header=None, dtype=str,
                                  na_filter=False, engine='openpyxl')
            start = next(i for i,row in sheet.iterrows() if 'Outcome / Target' in row.str.strip().tolist())
            raw = sheet.iloc[start+1:].copy()
            raw.columns = sheet.iloc[start].tolist()
        raw.columns = raw.columns.str.strip()
        raw = raw[HEADERS]
        raw = raw.loc[raw.ne('').any(axis=1)].reset_index(drop=True)
        raw.index = pd.RangeIndex(1,len(raw)+1,name='record_id')
        return raw

    def clean(raw):
        """Deterministic fixes only. Do not infer values from the target."""
        data = raw.copy()
        data.columns = FEATURES+['Outcome']
        for c in data:
            s = data[c].str.strip().str.strip('"').str.strip().str.lower()
            if c=='Outcome':
                values = s.map({**dict.fromkeys(['1','1.0','pos','positive','true','yes'],1),
                                **dict.fromkeys(['0','0.0','neg','negative','false','no'],0)})
                if values.isna().any():
                    raise ValueError(f'Unknown outcomes: {s[values.isna()].unique()}')
                data[c] = values.astype(int)
            else:
                unit = {'Glucose':'mg/dl','Pressure':'mmhg','BMI':'kg/m2'}.get(c)
                if unit:
                    s = s.str.removesuffix(unit).str.strip()
                s = s.str.replace(',','.',regex=False).replace('zero','0')
                missing = s.isin(['','?','n/a','none','missing','null'])
                data[c] = pd.to_numeric(s.mask(missing),errors='raise').astype(float)
        repeated = raw.duplicated()
        print('Original rows, raw repeats, normalised repeats:',len(raw),repeated.sum(),data.duplicated().sum())
        print('Repeated record numbers:',raw.index[repeated].tolist())
        data = data.loc[~repeated]
        y = data.Outcome.copy()
        x = data[FEATURES].copy()
        markers = x.isna().sum()
        x.loc[x.Age.isin([-25,500]),'Age'] = np.nan
        x.loc[x.Pressure.eq(-999),'Pressure'] = np.nan
        invalid = x.isna().sum()-markers
        x[ZERO_CODES] = x[ZERO_CODES].mask(x[ZERO_CODES].eq(0))
        if x.duplicated().any():
            raise ValueError('Identical predictor profiles remain. Review labels and use grouped splitting.')
        if (x<0).any().any() or np.isinf(x.to_numpy()).any():
            raise ValueError('Unexpected values require review.')
        audit = pd.DataFrame({'markers':markers,'invalid':invalid,
                              'zero_codes':x.isna().sum()-markers-invalid,
                              'missing':x.isna().sum(),'missing_pct':100*x.isna().mean()})
        return x,y,audit

    def describe(x,y,audit,out):
        # Full-sample IQR fences are descriptive only. They never transform inputs.
        q1,q3 = x.quantile(.25),x.quantile(.75)
        lo,hi = q1-1.5*(q3-q1),q3+1.5*(q3-q1)
        flagged = x.lt(lo) | x.gt(hi)
        audit = audit.assign(lower=lo,upper=hi,iqr_flags=flagged.sum())
        for k in [0,1]:
            audit[f'missing_pct_class_{k}'] = 100*x.loc[y.eq(k)].isna().mean()
        audit.to_csv(out/'audit.csv',float_format='%.6f')
        print(audit.round(3).to_string())
        print('Flagged cells and distinct rows:',flagged.sum().sum(),flagged.any(axis=1).sum())
        print('Complete records by class:',y[x.notna().all(axis=1)].value_counts().to_dict())
        print('Distinct predictor profiles:',len(x.drop_duplicates()))

    def fit_medians(train):
        med = train[FEATURES].median()
        if med.isna().any():
            raise ValueError('At least one training feature is entirely missing.')
        return med

    def transform(frame,med,indicators=True):
        """Pass only training medians, including when transforming validation or test."""
        x = frame[FEATURES]
        result = x.fillna(med)
        if indicators:
            result = result.join(x[FLAGS].isna().astype(int).add_suffix('_missing'))
        assert np.isfinite(result.to_numpy()).all()
        return result

    def cv_indices(y,seed=SEED):
        """Five stratified validation folds within a single outer training set."""
        rng = np.random.default_rng(seed)
        parts = [np.array_split(rng.permutation(y.index[y.eq(k)]),5) for k in (0,1)]
        for groups in zip(*parts):
            val = rng.permutation(np.concatenate(groups))
            yield y.index[~y.index.isin(val)],val

    def make_splits(x,y,out):
        # Round total test size upward, allocate in proportion to the class counts.
        # The smaller holdout is a subset of the larger one for a paired comparison.
        rng = np.random.default_rng(SEED)
        order = [rng.permutation(y.index[y.eq(k)]) for k in (0,1)]
        stats = []
        for pct in (20,30):
            n = int(np.ceil(len(y)*pct/100))
            pos = int(round(n*y.mean()))
            test = rng.permutation(np.r_[order[0][:n-pos],order[1][:pos]])
            train = rng.permutation(y.index[~y.index.isin(test)])
            assert set(train).isdisjoint(test) and set(train)|set(test)==set(y.index)
            folder = out/f'split_{100-pct}_{pct}'
            folder.mkdir(exist_ok=True)
            # For tuning, use raw_train and refit imputation in EVERY fold.
            raw_train = x.loc[train].copy()
            fold_ids = pd.Series(0,index=raw_train.index,dtype=int)
            fold_medians = {}
            for fold,(tr,va) in enumerate(cv_indices(y.loc[train]),1):
                assert set(tr).isdisjoint(va) and set(va).isdisjoint(test)
                assert fold_ids.loc[va].eq(0).all()
                fold_ids.loc[va] = fold
                med = fit_medians(x.loc[tr])
                fold_medians[fold] = med
                for ids in (tr,va):
                    transformed = transform(x.loc[ids],med)
                    assert transformed.shape==(len(ids),15)
                    assert y.loc[ids].nunique()==2
            assert fold_ids.gt(0).all()
            pd.DataFrame(fold_medians).T.to_csv(folder/'cv_training_medians.csv',index_label='fold')
            raw_train.assign(Outcome=y.loc[train],fold=fold_ids).to_csv(folder/'raw_train.csv')
            med = fit_medians(raw_train)
            med.to_csv(folder/'training_medians.csv',header=['median'])
            for name,ids in [('train',train),('test',test)]:
                z = transform(x.loc[ids],med)
                # No ID, outcome or fold in the feature matrix. Labels are separate.
                z.to_csv(folder/f'X_{name}.csv',index=False)
                y.loc[ids].to_csv(folder/f'y_{name}.csv',index=False)
                stats.append([pct,name,len(ids),int(y.loc[ids].eq(0).sum()),int(y.loc[ids].sum())])
        report = pd.DataFrame(stats,columns=['test_pct','partition','rows','negative','positive'])
        report.to_csv(out/'splits.csv',index=False)
        print(report.to_string(index=False))


    out = Path('preprocessed')
    out.mkdir(exist_ok=True)
    x,y,audit = clean(read_sheet(workbook))
    describe(x,y,audit,out)
    make_splits(x,y,out)


def explore(path):
    from pathlib import Path
    import sys
    import numpy as np
    import pandas as pd


    out = Path('eda_output')
    out.mkdir(exist_ok=True)
    if path.suffix == '.tsv':  # Unquoted tab-separated worksheet text with literal quote marks
        raw = pd.read_csv(path, sep='\t', quoting=3, dtype=str, na_filter=False)
    else:
        sheet = pd.read_excel(path, sheet_name='Data', header=None, dtype=str, na_filter=False, engine='openpyxl')
        start = next(i for i,row in sheet.iterrows() if 'Outcome / Target' in row.str.strip().tolist())
        raw = sheet.iloc[start+1:].copy()
        raw.columns = sheet.iloc[start].tolist()
    raw.columns = raw.columns.str.strip()
    headers = ['Pregnancies','glucose_level (mg/dL)','Blood Pressure','SKIN_THICKNESS',
               'Insulin (mu U/ml)','BMI','Diabetes_Pedigree_Func','Age','Outcome / Target']
    raw = raw[headers]
    raw = raw.loc[raw.ne('').any(axis=1)]
    cols = ['Pregnancies','Glucose','Pressure','Skin','Insulin','BMI','Pedigree','Age','Outcome']
    features = cols[:-1]
    data = raw.copy()
    data.columns = cols
    for c in cols:
        s = data[c].str.strip().str.strip('"').str.strip().str.lower()
        if c == 'Outcome':
            values = s.map({**dict.fromkeys(['1','1.0','pos','positive','true','yes'],1),
                            **dict.fromkeys(['0','0.0','neg','negative','false','no'],0)})
            if values.isna().any():
                raise ValueError(f'Unrecognised labels: {s[values.isna()].unique()}')
            data[c] = values.astype(int)
        else:
            s = s.str.replace(r'\s*(mg/dl|mmhg|kg/m2)$','',regex=True).str.replace(',','.',regex=False)
            s = s.replace('zero','0')
            data[c] = pd.to_numeric(s.mask(s.isin(['','?','n/a','none','missing','null'])),errors='raise')
    print('Raw shape, repeated rows, normalised repeats:',raw.shape,raw.duplicated().sum(),data.duplicated().sum())
    print('Before deduplication:',data.Outcome.value_counts().to_dict())
    # Remove only exact repeated records. Keep first occurrence before any train/test split.
    d = data.loc[~raw.duplicated()].copy()
    before = d.isna().sum()
    # Explicit sensitivity assumption: zeros in measurements are possible missing codes.
    # Retain zero pregnancies. Do not guess corrections for impossible ages or pressure.
    d.loc[d.Age.isin([-25,500]),'Age'] = np.nan
    d.loc[d.Pressure.eq(-999),'Pressure'] = np.nan
    zero_cols = ['Glucose','Pressure','Skin','Insulin','BMI']
    zero_counts = d.eq(0).sum().where(d.columns.isin(zero_cols),0)
    with_zeros = d.corr().Outcome
    d[zero_cols] = d[zero_cols].mask(d[zero_cols].eq(0))
    counts = d.Outcome.value_counts().sort_index()
    summary = d[features].describe().T
    summary['skew'] = d[features].skew()
    audit = pd.DataFrame({'Markers':before,'Zeros masked':zero_counts,'Invalid':d.isna().sum()-before-zero_counts,
                          'Total':d.isna().sum(),'Missing %':100*d.isna().mean()}).loc[features]
    pearson = d.corr()
    rank = pd.DataFrame(index=cols, columns=cols, dtype=float)
    for a in cols:
        for b in cols:
            if a == b:
                rank.loc[a,b] = 1.
            else:
                pairs_for_rank = d[[a,b]].dropna().rank()
                rank.loc[a,b] = pairs_for_rank[a].corr(pairs_for_rank[b])
    valid = d.notna().astype(int)
    pairs = valid.T @ valid
    medians = d.groupby('Outcome')[features].median().T
    assoc = pd.DataFrame({'n':pairs.Outcome,'Pearson':pearson.Outcome,'Rank':rank.Outcome,
                          'r with zeros':with_zeros,'Median (0)':medians[0],'Median (1)':medians[1]}).loc[features]
    print('Class counts:',counts.to_dict(),'Complete rows:',len(d.dropna()))
    for name,table in [('summary',summary),('missing',audit),('associations',assoc),
                       ('pearson',pearson),('spearman',rank),('pair_counts',pairs)]:
        table.to_csv(out/(name+'.csv'))
        print(name,table.round(4).to_string())

    return d

def evaluate():
    from pathlib import Path
    from time import perf_counter
    import json
    import numpy as np
    import pandas as pd


    root=Path('results_numpy')
    selected=pd.read_csv(root/'selected.csv')
    saved=pd.read_csv(root/'holdout.csv')
    rows=[]
    panels=[]
    colors=['#777777','#bd4b22','#1864a0','#147d69','#8254a3']
    for split in ['80_20','70_30']:
        data=pd.read_csv(root/f'probabilities_{split}.csv')
        labels=data.observed.to_numpy()
        train=pd.read_csv(Path('preprocessed')/f'split_{split}'/'raw_train.csv')
        blocks=[]
        rng=np.random.default_rng(SEED)
        strata=[np.flatnonzero(labels==k) for k in [0,1]]
        resamples=[rng.choice(ids,(5000,len(ids)),replace=True) for ids in strata]
        def bootstrap_ba(p):
            return sum(((p[ids]>=.5)==k).mean(axis=1) for k,ids in enumerate(resamples))/2
        for model in ['Prior','Logistic','RF','XGB','ANN']:
            probability=data[model].to_numpy()
            measured=metrics(labels,probability)
            reference=saved[(saved.split==split)&(saved.model==model)].iloc[0]
            assert all(np.isclose(v,reference[k]) for k,v in measured.items())
            setting=selected[(selected.split==split)&(selected.model==model)].iloc[0]
            timings=[]
            for _ in range(5):
                start=perf_counter()
                _,fit_scores=next(run(train,train,model,json.loads(setting.params),[int(setting.step)],SEED,False))
                timings.append(1000*(perf_counter()-start))
            # Group equal scores before computing average precision and ROC points.
            groups=pd.DataFrame({'score':probability,'y':labels}).groupby('score').y.agg(['sum','size']).sort_index(ascending=False)
            tp=groups['sum'].cumsum().to_numpy()
            fp=groups['size'].cumsum().to_numpy()-tp
            recall=tp/sum(labels)
            precision=tp/(tp+fp)
            ap=np.dot(np.diff(np.r_[0,recall]),precision)
            delta=bootstrap_ba(data.RF.to_numpy())-bootstrap_ba(probability)
            lo,hi=np.quantile(delta,[.025,.975])
            rows.append(dict(split=split,model=model,train_BA=metrics(train.Outcome.to_numpy(),fit_scores)['balanced_accuracy'],
                             CV_BA=setting.mean_ba,CV_SD=setting.sd_ba,average_precision=ap,RF_minus_model_low=lo,
                             RF_minus_model_high=hi,median_fit_and_train_score_ms=np.median(timings),**measured))
            blocks.append((model,np.r_[0,fp/sum(labels==0)],np.r_[0,recall],np.r_[1,precision]))
        for kind in ['ROC','Precision–recall']:
            pr=kind!='ROC'
            svg='<svg viewBox="0 0 400 345" role="img" aria-label="'+kind+' curve">'
            for tick in np.linspace(0,1,6):
                x,y=55+300*tick,285-250*tick
                svg+=f'<path d="M55 {y}H355 M{x} 35V285" stroke="#dee7ec"/><text x="50" y="{y+4}" text-anchor="end">{tick:.1f}</text><text x="{x}" y="303" text-anchor="middle">{tick:.1f}</text>'
            for (model,fpr,tpr,prec),color in zip(blocks,colors):
                pairs=zip(tpr,prec) if pr else zip(fpr,tpr)
                points=' '.join(f'{55+300*x:.2f},{285-250*y:.2f}' for x,y in pairs)
                svg+=f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"><title>{model}</title></polyline>'
            xlab='Recall' if pr else 'False positive rate'
            ylab='Precision' if pr else 'True positive rate'
            svg+=f'<text x="205" y="327" text-anchor="middle">{xlab}</text><text transform="translate(14 160) rotate(-90)" text-anchor="middle">{ylab}</text></svg>'
            panels.append(f'<section><h3>{split.replace("_"," / ")} · {kind}</h3>{svg}</section>')
    result=pd.DataFrame(rows)
    result.to_csv('Evaluation_Metrics.csv',index=False)
    legend=' · '.join(f'<b style="color:{c}">{m}</b>' for m,c in zip(['Majority','Logistic','Random Forest','Custom boosting','ANN'],colors))
    def table(cols):
        return '<div style="overflow:auto">'+result[cols].to_html(index=False,border=0,float_format=lambda x:f'{x:.4f}')+'</div>'
    html='''<!doctype html><html lang="en"><meta charset="utf-8"><title>MLNN Model Evaluation</title>
    <style>body{font:16px/1.55 system-ui;color:#16354b;max-width:1100px;margin:3% auto;padding:0 4%}
    h2{border-top:1px solid #b9cbd6;padding-top:12px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(285px,1fr));gap:16px}
    section{background:#f3f7fa;padding:10px}svg{width:100%;font:11px system-ui;fill:#16354b}
    td,th{padding:6px 9px;border-bottom:1px solid #d5e0e8;text-align:right}th{background:#eef4f7}</style>
    <h1>Diabetes outcome model evaluation</h1>
    <p>All results come from the executed NumPy models. XGB labels the custom exact-split boosting implementation. The official XGBoost library run remains unexecuted.</p>
    <h2>Held-out discrimination</h2>'''+legend+'<div class="grid">'+''.join(panels)+'</div>'
    html+=table(['split','model','balanced_accuracy','accuracy','recall','specificity','precision','f1','auc','average_precision','logloss'])
    html+='<p>Curves group tied scores. Average precision is step-weighted, and the plotted precision–recall points are connected for readability. The decision threshold for classification metrics is 0.50.</p><h2>Confusion counts</h2>'+table(['split','model','tn','fp','fn','tp'])
    html+='<h2>Generalisation and computational cost</h2>'+table(['split','model','train_BA','CV_BA','CV_SD','median_fit_and_train_score_ms'])
    html+='<p>BA means balanced accuracy. Training BA is in-sample. CV uses the selected configuration and can be optimistic after tuning. Time is the local median of five runs, including preprocessing, final fitting and scoring the training partition. It excludes tuning, I/O and package imports.</p>'
    html+='<h2>Paired uncertainty in balanced accuracy</h2>'+table(['split','model','RF_minus_model_low','RF_minus_model_high'])
    html+='<p>Intervals are 95% percentiles from 5,000 stratified paired bootstrap samples of each holdout. They describe fixed predictions conditional on this test set and omit uncertainty from fitting, selection and potential patient dependence. The test sets overlap.</p></html>'
    Path('MLNN_Evaluation.html').write_text(html,encoding='utf-8')
    print(result.round(4).to_string(index=False))


def export_images(figures, data):
    """Draw the measured results and the separately identified Claude transcript values."""
    from PIL import Image, ImageDraw, ImageFont
    from functools import lru_cache
    import re
    from xml.etree import ElementTree as ET
    figures.mkdir(exist_ok=True)
    ink, teal, gold, pale = '#15334A','#007974','#A24B23','#E9F3F4'
    @lru_cache(None)
    def font(size,bold):
        tag = ' Bold' if bold else ''
        for path in ['/System/Library/Fonts/Supplemental/Arial'+tag+'.ttf',
                     'arialbd.ttf' if bold else 'arial.ttf',
                     'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf']:
            try:
                return ImageFont.truetype(path,size)
            except OSError:
                pass
        return ImageFont.load_default(size=size)
    def txt(x,y,s,size=26,b=False,color=ink,anchor='lm',limit=1800):
        while size>12 and draw.textlength(str(s),font=font(size,b))>limit:
            size-=1
        draw.text((x,y),str(s),fill=color,font=font(size,b),anchor=anchor)
    def begin(name,title,subtitle,h):
        nonlocal image,draw
        image=Image.new('RGB',(1800,h),'white')
        draw=ImageDraw.Draw(image)
        draw.rectangle((0,0,1800,10),teal)
        txt(60,56,'MLNN 2026A    /    '+name.upper(),23,True,teal)
        txt(60,118,title,48,True)
        txt(60,176,subtitle,26,False,ink,limit=1680)
    def save(name):
        image.save(figures/(name+'.png'),optimize=True)
    def table(y,cols,rows,heat=False):
        widths=[285]+[(1680-285)/(len(cols)-1)]*(len(cols)-1)
        for i,row in enumerate([cols]+rows):
            x=60
            for j,(v,w) in enumerate(zip(row,widths)):
                bg=ink if i==0 else (pale if i%2 else '#F8FAFC')
                fg='white' if not i else ink
                if heat and i and j:
                    a=float(v)
                    bg=tuple(int(250+(c-250)*abs(a)) for c in ((0,111,108) if a>=0 else (175,73,30)))
                    if abs(a)>.65:fg='white'
                draw.rectangle((x,y,x+w-1,y+58),bg)
                txt(x+15 if not j else x+w/2,y+30,v,25,not i or not j,fg,'lm' if not j else 'mm',w-16)
                x+=w
            y+=60
        return y
    image=draw=None
    scores=pd.read_csv('Evaluation_Metrics.csv')
    selected=pd.read_csv('results_numpy/selected.csv')
    search=pd.read_csv('results_numpy/search.csv')
    def eda(n):return pd.read_csv('eda_output/'+n+'.csv',index_col=0)
    missing=eda('missing')
    begin('01   /   Data quality','Outcome balance and missing measurements','After removing eight repeated rows, 768 records remained.',1050)
    for i,(label,val) in enumerate([('Negative',int((data.Outcome==0).sum())),('Positive',int((data.Outcome==1).sum()))]+list(missing.Total.sort_values(ascending=False).items())):
        y=247+i*72+(60 if i>1 else 0)
        if i==2:txt(60,y-65,'Missing or invalid values after recoding',29,True)
        txt(60,y,label,27,True)
        draw.rectangle((330,y-17,1440,y+17),pale)
        if val:draw.rectangle((330,y-17,330+1110*val/len(data),y+17),gold if i==1 else teal)
        txt(1730,y,f'{int(val)}   ({100*val/len(data):.2f}%)',27,True,ink,'rm')
    save('01_Outcome_and_missingness')
    begin('02   /   Distributions','Observed predictor values','Bar height shows frequency. The orange line marks the median. Missing observations are excluded.',1490)
    for i,c in enumerate(missing.index):
        a=data[c].dropna()
        freq,edges=np.histogram(a,bins=np.arange(-.5,a.max()+1.5) if i==0 else 16)
        x,y=62+850*(i%2),240+310*(i//2)
        txt(x,y,c,29,True);txt(x+780,y,f'n = {len(a)}     •     median {a.median():g}',24,False,teal,'rm')
        draw.line((x,y+234,x+780,y+234),ink,2)
        for k,v in enumerate(freq):
            if v:draw.rectangle((x+k*780/len(freq),y+232-178*v/max(freq),x+(k+1)*780/len(freq)-4,y+232),teal)
        m=x+780*(a.median()-edges[0])/(edges[-1]-edges[0])
        draw.line((m,y+40,m,y+234),'#E06A2C',5)
        txt(x,y+260,f'{edges[0]:g}',23);txt(x+780,y+260,f'{edges[-1]:g}',23,False,ink,'rm')
        txt(x+780,y+65,f'Peak count {max(freq)}',21,False,ink,'rm')
    save('02_Distributions')
    for num,key,title,note in [
        ('03','missing','Missing data audit','Markers, masked zeros and invalid values are counted separately. Percentages use all 768 records.'),
        ('04','summary','Descriptive statistics','Statistics use observed values after cleaning, before imputation. SD is the sample standard deviation.'),
        ('05','pearson','Pearson correlations','Darker teal indicates a stronger positive association. Orange indicates a negative association.'),
        ('06','spearman','Spearman correlations','Ranks were calculated separately for each pair of observed variables.'),
        ('07','pair_counts','Pairwise observation counts','Each cell counts the rows with both measurements available.'),
        ('08','associations','Associations with the outcome','The last two columns give observed medians for outcome classes 0 and 1.')]:
        a=eda(key)
        begin(num+'   /   Exploration',title,note,330+60*len(a))
        cols=[{'std':'SD','count':'Count','skew':'Skew','mean':'Mean','min':'Min','max':'Max','50%':'Median'}.get(c,c) for c in a.columns]
        table(220,['Variable']+cols,[[idx]+[str(int(v)) if key=='pair_counts' or name in ['count','n','Markers','Zeros masked','Invalid','Total'] else f'{v:.3f}' for name,v in row.items()] for idx,row in a.iterrows()],key in ['pearson','spearman'])
        save(num+'_'+key)
    names={'Prior':'Majority','Logistic':'Logistic','RF':'Random Forest','XGB':'Custom boosting','ANN':'Neural network'}
    splits=['80_20','70_30']
    def split_tables(num,title,subtitle,columns,keys,df,counts=False):
        begin(num+'   /   ChatGPT',title,subtitle,1140)
        for i,s in enumerate(splits):
            y=245+i*455
            txt(60,y,s.replace('_',' / ')+'    •    training / test split',28,True,teal)
            frame=df[df.split==s].set_index('model')
            table(y+40,['Model']+columns,[[label]+[str(int(frame.loc[m,k])) if counts else f'{frame.loc[m,k]:.4f}' for k in keys] for m,label in names.items()])
        save(num+'_'+title.replace(' ','_'))
    split_tables('09','Cross-validation','Selected configurations across five stratified training folds. BA denotes balanced accuracy.',['Mean BA','SD of BA','Log loss','ROC-AUC','Recall'],['mean_ba','sd_ba','mean_loss','mean_auc','mean_recall'],selected)
    split_tables('10','Holdout metrics','NumPy implementation. AP denotes average precision. The classification threshold was 0.50.',['Balanced acc.','Accuracy','Recall','Specificity','Precision','F1','ROC-AUC','AP','Log loss'],['balanced_accuracy','accuracy','recall','specificity','precision','f1','auc','average_precision','logloss'],scores)
    split_tables('11','Confusion counts','The positive class is outcome 1. There were 154 test records in the first split and 231 in the second.',['True negatives','False positives','False negatives','True positives'],['tn','fp','fn','tp'],scores,True)
    split_tables('12','Generalisation and timing','Balanced accuracy by partition. Median fit and training-score time excludes tuning and file access.',['Training BA','Validation BA','Test BA','Time (ms)'],['train_BA','CV_BA','balanced_accuracy','median_fit_and_train_score_ms'],scores)
    split_tables('13','Paired uncertainty','95% bootstrap intervals for the forest’s balanced accuracy minus each model’s score, conditional on test predictions.',['Lower limit','Upper limit'],['RF_minus_model_low','RF_minus_model_high'],scores)
    begin('14   /   ChatGPT','Validation log loss','Five-fold means at candidate stopping points for the chosen settings. Each panel has its own scale.',1200)
    for i,s in enumerate(splits):
        for j,m in enumerate(['RF','XGB','ANN']):
            x,y=62+570*j,252+470*i
            txt(x,y,names[m]+'   /   '+s.replace('_','–'),27,True)
            row=selected[(selected.split==s)&(selected.model==m)].iloc[0]
            a=search[(search.split==s)&(search.model==m)&(search.params==row.params)].sort_values('step')
            pts=[]
            for k,r in enumerate(a.itertuples()):
                u=x+60+390*k/(len(a)-1)
                v=y+290-190*(r.mean_loss-a.mean_loss.min())/max(1e-8,a.mean_loss.max()-a.mean_loss.min())
                pts.append((u,v))
                txt(u,v-35,f'{r.mean_loss:.4f}',23,True,ink,'mm')
                txt(u,y+350,int(r.step),24,False,ink,'mm')
            draw.line(pts,teal,5)
            for u,v in pts:draw.ellipse((u-9,v-9,u+9,v+9),teal)
            txt(x+253,y+400,{'RF':'Trees','ANN':'Epochs','XGB':'Boosting rounds'}[m],23,True,teal,'mm')
    save('14_Validation_loss')
    begin('15   /   ChatGPT','ROC and precision–recall curves','Each panel uses held-out probabilities. Both test sets include some of the same records.',1730)
    colors=['#777777','#bd4b22','#1864a0','#147d69','#8254a3']
    for k,(name,col) in enumerate(zip(names.values(),colors)):
        x=65+k*340
        draw.line((x,240,x+45,240),col,7);txt(x+56,240,name,24,True)
    for k,svg in enumerate(re.findall(r'<svg.*?</svg>',Path('MLNN_Evaluation.html').read_text(),re.S)):
        x,y=150+(k%2)*850,410+(k//2)*700
        txt(x-80,y-85,splits[k//2].replace('_',' / ')+('     Precision–recall' if k%2 else '     ROC'),31,True)
        txt(x,y-34,'Precision' if k%2 else 'True positive rate',23,True,teal)
        for t in np.arange(6)/5:
            u=x+680*t;v=y+490*(1-t)
            draw.line((u,y,u,y+490),'#D2E1E6',2);draw.line((x,v,x+680,v),'#D2E1E6',2)
            txt(u,y+524,f'{t:.1f}',22,False,ink,'mm');txt(x-15,v,f'{t:.1f}',22,False,ink,'rm')
        for line in ET.fromstring(svg).findall('polyline'):
            coords=[tuple(map(float,p.split(','))) for p in line.get('points').split()]
            draw.line([(x+680*(u-55)/300,y+490*(v-35)/250) for u,v in coords],line.get('stroke'),4)
        txt(x+340,y+570,'Recall' if k%2 else 'False positive rate',24,True,ink,'mm')
    save('15_ROC_and_PR')
    # Claude scores transcribed from the five-prompt chat. These are not outputs of this run.
    reported=[('80/20','Logistic',.796,.722,.650),('80/20','Random Forest',.804,.778,.672),
              ('80/20','XGBoost',.811,.741,.640),('70/30','Logistic',.824,.704,.675),
              ('70/30','Random Forest',.826,.741,.674),('70/30','XGBoost',.829,.704,.648)]
    begin('16   /   Model comparison','ChatGPT and Claude holdout results','These workflows used different tuning criteria and may have different test records. Compare models within each workflow.',1370)
    for i,title in enumerate(['ChatGPT   /   Reproduced on the original workbook','Claude   /   Reported in the five-prompt chat, independently unverified']):
        y=254+i*535
        txt(60,y,title,30,True,gold if i else teal)
        rows=reported if i else [(s.replace('_','/'),names[r.model],r.auc,r.recall,r.f1) for s in splits for r in scores[scores.split==s].itertuples() if r.model in ['Logistic','RF','XGB']]
        table(y+43,['Train / test','Model','ROC-AUC','Recall','F1'],[[s,m,f'{a:.3f}',f'{b:.3f}',f'{c:.3f}'] for s,m,a,b,c in rows])
    txt(60,1303,'ChatGPT used custom NumPy boosting. Claude reported using the XGBoost package.',26,True)
    save('16_ChatGPT_and_Claude')


def main():
    root = Path(__file__).resolve().parent
    workbook = (Path(sys.argv[1]) if len(sys.argv) > 1 else
                root / 'data/MLNN_assignment_data_2026A.xlsx').resolve(strict=True)
    figures = root / 'figures'
    figures.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as temp, chdir(temp):
        data = explore(workbook)
        prepare_splits(workbook)
        fit_models()
        evaluate()
        export_images(figures, data)


if __name__ == '__main__':
    main()

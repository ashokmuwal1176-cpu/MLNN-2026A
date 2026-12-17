"""MLNN 2026A. Run python chatgpt_model.py from the repository root.

The default experiment uses NumPy. Each stage writes intermediate tables to
a temporary folder. Only aggregate reports are retained in figures/.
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

    # Standalone charts use SVG and HTML so no plotting package or web connection is needed.
    def bars(series, colour):
        rows = ''
        for label,n in series.items():
            pct = 100*n/len(d)
            rows += f'<div class="bar"><b>{label}</b><div class="track"><div style="width:{pct}%;background:{colour}"></div></div><span>{n} ({pct:.1f}%)</span></div>'
        return rows

    def histogram(c):
        x = d[c].dropna()
        edges = np.arange(-.5,18.5) if c=='Pregnancies' else 16
        freq,bins = np.histogram(x,bins=edges)
        top = int(freq.max())
        width = 288/len(freq)
        svg = '<svg viewBox="0 0 350 164" role="img" aria-label="'+c+' histogram">'
        for y,label in [(20,top),(126,0)]:
            svg += f'<path d="M42 {y}h288" stroke="#cbd7de"/><text x="36" y="{y+4}" text-anchor="end">{label}</text>'
        for i,n in enumerate(freq):
            h = 106*int(n)/top
            svg += f'<rect x="{42+i*width}" y="{126-h}" width="{width-1}" height="{h}" fill="#167e83"><title>{bins[i]:.3g} to {bins[i+1]:.3g} · {n} records</title></rect>'
        for value,xpos,anchor in [(bins[0],42,'start'),(bins[-1],330,'end')]:
            svg += f'<text x="{xpos}" y="148" text-anchor="{anchor}">{value:g}</text>'
        mid = 42+288*(x.median()-bins[0])/(bins[-1]-bins[0])
        svg += f'<path d="M{mid} 15V126" stroke="#c7491c" stroke-width="2" stroke-dasharray="4 2"/></svg>'
        return f'<section><b>{c}</b> · n = {len(x)} · median {x.median():.4g}{svg}</section>'

    def matrix(frame):
        result = '<table><tr><th></th>'+''.join(f'<th>{c}</th>' for c in cols)+'</tr>'
        for c,row in frame.iterrows():
            result += f'<tr><th>{c}</th>'
            for k,v in row.items():
                rgb = '15,106,116' if v>=0 else '204,78,40'
                ink = 'white' if abs(v)>.64 else '#102a40'
                result += f'<td title="n = {pairs.loc[c,k]}" style="background:rgba({rgb},{abs(v)});color:{ink}">{v:.2f}</td>'
            result += '</tr>'
        return result+'</table>'

    def table(frame):
        return '<div class="scroll">'+frame.to_html(border=0,float_format=lambda v:f'{v:.3f}')+'</div>'

    # Interpretation below is specific to the attached sample.
    assert len(raw)==776 and counts.to_dict()=={0:500,1:268}
    assert len(d.dropna())==300 and audit.Total.sum()==796
    assert np.isclose(pearson.loc['Glucose','Outcome'],.5035,atol=.00006)
    summary['count'] = summary['count'].astype(int)
    html = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Diabetes outcome | Exploratory analysis</title>
    <style>
    body{font:16px/1.55 system-ui,sans-serif;color:#18364a;max-width:1060px;margin:4% auto;padding:0 3%}
    h1,h2{line-height:1.2;letter-spacing:-.025em}h1{font-size:2.35em}h2{margin-top:2em;border-top:1px solid #bed0da;padding-top:.7em}
    p{max-width:86ch}small{font-weight:bold;color:#126f73;letter-spacing:.12em}
    .bar{display:grid;grid-template-columns:115px 1fr 115px;gap:12px;align-items:center;margin:8px 0;font-size:14px}
    .track{background:#edf3f6}.track div{height:18px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(285px,1fr));gap:16px}
    section{break-inside:avoid;font-size:14px;background:#f6f9fb;padding:12px}svg{width:100%;display:block;font-size:12px;fill:#345267}
    .scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}
    td,th{padding:7px;text-align:right;border-bottom:1px solid #dae5eb}th:first-child{text-align:left}th{background:#eff5f7}
    @media print{body{font-size:11pt}td,th{font-size:8pt;padding:3px}.grid{grid-template-columns:1fr 1fr}h2{break-after:avoid}table{break-inside:avoid}}
    </style><body><small>MLNN &nbsp; / &nbsp; EXPLORATORY ANALYSIS &nbsp; / &nbsp; DATA SHEET</small>
    <h1>Which measurements distinguish the two diabetes outcome groups?</h1>
    <p>Glucose showed the clearest separation. Median glucose was <b>140.5 mg/dL</b> in the positive group and <b>107 mg/dL</b> in the negative group. The workbook suggests a diabetes outcome through its pedigree field, but gives no diagnostic definition or time horizon.</p>
    <h2>1 &nbsp; Outcome balance</h2>
    <p>Of 776 rows, the last eight exactly repeat earlier records. Keeping the first copy leaves 768 observations. The original 505 negative and 271 positive labels become the following counts.</p>"""
    html += bars(counts.rename(index={0:'Negative (0)',1:'Positive (1)'}),'#235482')
    html += """<p>The majority-class rule gets 65.1% correct while missing every positive. Compare Random Forest and XGBoost on identical stratified splits using balanced accuracy, positive recall and precision. No model has been fitted here.</p>
    <h2>2 &nbsp; Which measurements are missing?</h2>
    <p>Bars show the percentage of all 768 observations. The table separates explicit placeholders from assumed missing zeros and invalid values.</p>"""
    html += bars(audit.Total.sort_values(ascending=False),'#ad512a')+table(audit)
    html += """<p>Unit suffixes, decimal commas, quotes, whitespace and the word “zero” were standardised. Yes, true, Pos, Positive and 1 map to 1. No, false, Neg, Negative and 0 map to 0. Pressures of −999 and ages of −25 and 500 were set aside. Zero pregnancies were retained. Five other measurements use zero as a presumed missing code, an assumption tested in section 4.</p>
    <p>Complete-case analysis would discard 468 records (60.9%). Each summary uses observed values only. For later modelling, estimate any imputation values inside each training fold and test whether missingness indicators help.</p>
    <h2>3 &nbsp; Distributions of all eight predictors</h2>
    <p>Vertical axes count records in each equal-width bin. The orange line marks the median. Each plot has its own scale. Pregnancy bins centre on whole counts.</p><div class="grid">"""
    html += ''.join(histogram(c) for c in features)+'</div>'+table(summary)
    html += """<p>Pregnancies is a count and age is recorded in whole years. The other six measures are quantitative, including the diabetes pedigree score. Glucose uses mg/dL, pressure mmHg, insulin mu U/ml and BMI kg/m². Skin thickness has no stated unit. The table reports sample standard deviations and quartiles.</p>
    <p>Insulin and pedigree have long right tails. For insulin, the maximum of 846 pulls the mean above the median of 126. The middle half spans 76.5–193.75. Pressure is more symmetric. Unusual high values were retained because the sheet does not establish that they are errors.</p>
    <h2>4 &nbsp; Correlations and sensitivity to zeros</h2>
    <p>Teal indicates positive Pearson correlations and orange indicates negative ones. Stronger colours indicate larger absolute values. Hover over a cell to see its pairwise sample size.</p>"""
    html += '<div class="scroll">'+matrix(pearson)+'</div>'+table(assoc)
    html += """<p>With a binary outcome, Pearson’s r is the point-biserial correlation. Rank gives Spearman’s correlation using average ranks for ties. The sensitivity column keeps measurement zeros while still excluding invalid values and explicit missing markers. The two median columns use observed measurements after masking zeros.</p>
    <p>Glucose leads under both zero rules and in the rank analysis. Insulin changes from 0.121 to 0.307 when zeros are excluded. Only 358 records contribute to the latter estimate, so differences in who has a measurement may explain part of the change. Skin thickness and BMI have the strongest predictor correlation (0.646). Shared information can complicate feature importance comparisons. These associations do not establish causality or out-of-sample performance.</p>
    <details><summary>Pairwise observation counts</summary>"""+table(pairs)+"""</details>
    <details><summary>Spearman correlation matrix</summary>"""+table(rank)+"""</details></body></html>"""
    (out/'MLNN_EDA.html').write_text(html, encoding='utf-8')


def report():
    import sys
    from pathlib import Path
    import json
    import pandas as pd

    root=Path('results_numpy')
    read=lambda name: pd.read_csv(root/(name+'.csv'),dtype={'split':str})
    scores,selected,test=map(read,['search','selected','holdout'])
    engine='NumPy implementations, including a custom exact-split XGBoost algorithm' if root.name=='results_numpy' else 'Scikit-learn forest and XGBoost package with NumPy baselines and ANN'
    html="""<!doctype html><html lang="en"><meta charset="utf-8"><title>MLNN | Model development</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <style>body{color:#153247;font:16px/1.5 system-ui;margin:4% auto;padding:0 3%;max-width:1060px}
    h1,h2{letter-spacing:-.025em}h2{border-top:2px solid #137a78;padding-top:14px}
    p{max-width:85ch}small{color:#146a68;font-weight:bold;letter-spacing:1px}
    table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}
    td,th{text-align:right;padding:7px;border-bottom:1px solid #d4e0ea}th{background:#eaf2f6}td:first-child,th:first-child{text-align:left}
    .scroll{overflow:auto}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:14px}
    section{background:#f3f7f9;padding:12px;break-inside:avoid}svg{width:100%;fill:#173850;font-size:12px}
    @media print{body{font-size:10pt}td,th{font-size:8pt}h2{break-before:page}.grid{grid-template-columns:repeat(3,1fr)}}
    </style><body><small>MLNN 2026A &nbsp; / &nbsp; MODEL DEVELOPMENT</small>
    <h1>Predicting recorded diabetes outcomes</h1><p>"""+engine+""". The majority rule and logistic regression provide reference scores for the forest (RF), boosted trees (XGB) and neural network (ANN).</p>
    <p>Five stratified folds select settings by mean balanced accuracy. SD describes variation across folds. The threshold is 0.50. All candidate searches finished before the script read either holdout. The two test sets overlap, so they cannot serve as independent replications.</p>"""
    def table(df):
        return '<div class="scroll">'+df.to_html(index=False,border=0,float_format=lambda v:f'{v:.4f}')+'</div>'
    for split in ['80_20','70_30']:
        chosen=selected[selected.split==split]
        hold=test[test.split==split]
        html+='<h2>'+split.replace('_',' / ')+' training and test split</h2><h3>Training-fold selection</h3>'
        html+=table(chosen[['model','mean_ba','sd_ba','mean_loss','mean_auc','mean_recall']])
        html+='<p>BA means balanced accuracy. Loss is binary log loss. Lower loss is better.</p><h3>Validation loss at candidate stopping points</h3><div class="grid">'
        for r in chosen.itertuples():
            if r.model in ['Logistic','Prior']:
                continue
            series=scores[(scores.split==split)&(scores.model==r.model)&(scores.params==r.params)].sort_values('step')
            low,high=series.mean_loss.min()-.015,series.mean_loss.max()+.015
            html+=f'<section><b>{r.model}</b> · '+('epochs' if r.model=='ANN' else 'trees')+'<svg viewBox="0 0 280 155">'
            xy=[(30+220*(z.step-series.step.min())/(series.step.max()-series.step.min()),119-89*(z.mean_loss-low)/(high-low),z) for z in series.itertuples()]
            html+='<polyline stroke="#137a78" stroke-width="2" fill="none" points="'+' '.join(f'{x},{y}' for x,y,z in xy)+'"/>'
            for x,y,z in xy:
                colour='#bd4d17' if z.step==r.step else '#137a78'
                html+=f'<circle cx="{x}" cy="{y}" r="5" fill="{colour}"/><text text-anchor="middle" x="{x}" y="{y-10}">{z.mean_loss:.3f}</text><text text-anchor="middle" x="{x}" y="144">{z.step}</text>'
            html+='</svg></section>'
        html+='</div><p>Orange marks the selected step. The lines connect sampled values for the selected settings. Each panel has its own loss scale. Selection prioritises balanced accuracy, so the lowest loss may occur elsewhere.</p><h3>Holdout results</h3>'
        html+=table(hold[['model','balanced_accuracy','accuracy','recall','specificity','precision','f1','auc','logloss']])
        html+='<h3>Confusion counts</h3>'+table(hold[['model','tn','fp','fn','tp']])
        html+='<h3>Selected settings</h3><ul>'
        for r in chosen.itertuples():
            if r.model=='Prior':continue
            params=json.loads(r.params)
            html+='<li><b>'+r.model+'</b> · '+', '.join(f'{k} = {v}' for k,v in params.items())+('' if r.model=='Logistic' else f', steps = {r.step}')+'</li>'
        html+='</ul>'
    (root/'Model_Results.html').write_text(html+'</body></html>',encoding='utf-8')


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

def main():
    root = Path(__file__).resolve().parent
    workbook = (Path(sys.argv[1]) if len(sys.argv) > 1 else
                root / 'data/MLNN_assignment_data_2026A.xlsx').resolve(strict=True)
    figures = root / 'figures'
    figures.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as temp, chdir(temp):
        explore(workbook)
        prepare_splits(workbook)
        fit_models()
        report()
        evaluate()
        for filename in ['eda_output/MLNN_EDA.html', 'results_numpy/Model_Results.html',
                         'MLNN_Evaluation.html']:
            shutil.copyfile(filename, figures / Path(filename).name)


if __name__ == '__main__':
    main()

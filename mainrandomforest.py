"""AI4I 2020 • Random Forest ve Optuna
python main.py --hizli   # ayrı klasörde kısa kontrol
python main.py           # 100 deney, 5 katlama
python main.py --jobs 2  # aynı çalışmayı iki işlemci iş parçacığıyla sürdür
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
NUM = ["Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]",
       "Torque [Nm]", "Tool wear [min]"]
EXTRA = ["Sıcaklık farkı", "Güç", "Tork x aşınma", "Açısal hız", "Tork / devir"]
BASE = dict(inputs=11, n_estimators=300, max_depth=None, min_samples_split=2,
            min_samples_leaf=1, max_features="sqrt", criterion="gini",
            class_weight="balanced_subsample")


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")
    os.replace(temp, path)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def features(df, n):
    if not df["Type"].isin(list("HLM")).all():
        raise ValueError("Type sütunu H, L veya M olmalı.")
    a, b, rpm, torque, wear = df[NUM].to_numpy(dtype=float).T
    if not np.isfinite([a,b,rpm,torque,wear]).all() or (rpm <= 0).any():
        raise ValueError("Sayısal sütunları ve devir değerlerini kontrol et.")
    omega = rpm * (2*np.pi/60)
    raw = [a,b,rpm,torque,wear,b-a,torque*omega,torque*wear,omega,torque/rpm]
    names = (NUM+EXTRA)[:n-3] + ["Type_H","Type_L","Type_M"]
    return pd.DataFrame(np.column_stack(raw[:n-3]+[(df.Type==k).to_numpy() for k in "HLM"]),
                        columns=names)


def suggest(t, quick):
    cat = t.suggest_categorical
    return dict(inputs=cat("inputs",[8,11,13]),
                n_estimators=t.suggest_int("n_estimators",10,30,step=10) if quick else
                             t.suggest_int("n_estimators",100,1500,step=100),
                max_depth=cat("max_depth",[None]+list(range(5,51))),
                min_samples_split=t.suggest_int("min_samples_split",2,20),
                min_samples_leaf=t.suggest_int("min_samples_leaf",1,10),
                max_features=cat("max_features",["sqrt",0.5,0.75,1.0]),
                criterion=cat("criterion",["gini","entropy"]),
                class_weight=cat("class_weight",[None,"balanced","balanced_subsample"]))


def model(p, jobs):
    opts = p.copy()
    n = opts.pop("inputs")
    # Önceki MLP deneyindeki referans modelle aynı ölçekleme ve sütun sırası.
    scale = ColumnTransformer([("numeric",StandardScaler(),list(range(n-3)))],
                              remainder="passthrough")
    return make_pipeline(scale,RandomForestClassifier(**opts,random_state=42,n_jobs=jobs))


def cutoff(y,s):
    prec,rec,th = precision_recall_curve(y,s)
    f = 2*prec*rec/np.maximum(prec+rec,1e-15)
    return float(th[np.argmax(f[:-1])])


def metrics(y,s,c):
    tn,fp,fn,tp = map(int,confusion_matrix(y,s>=c,labels=[0,1]).ravel())
    return dict(F1=2*tp/max(1,2*tp+fp+fn),Precision=tp/max(1,tp+fp),
                Recall=tp/max(1,tp+fn),Accuracy=(tn+tp)/len(y),
                AP=float(average_precision_score(y,s)),AUC=float(roc_auc_score(y,s)),
                TN=tn,FP=fp,FN=fn,TP=tp,Esik=c)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hizli",action="store_true")
    parser.add_argument("--jobs",type=int,default=-1)
    parser.add_argument("--csv",type=Path,default=ROOT/"ai4i2020.csv")
    parser.add_argument("--klasor",default="rf_optuna")
    args = parser.parse_args()
    quick = args.hizli
    total = 3 if quick else 100
    out = ROOT/(args.klasor+("_hizli" if quick else ""))
    cache = out/"kayit"
    cache.mkdir(parents=True,exist_ok=True)
    if not args.csv.is_file():
        raise SystemExit("ai4i2020.csv dosyasını main.py ile aynı klasöre koy.")
    df = pd.read_csv(args.csv)
    if set(df["Machine failure"]) != {0,1}:
        raise ValueError("Machine failure sütununda 0 ve 1 bekleniyor.")
    y = df["Machine failure"].to_numpy(dtype=int)
    data = {n:features(df,n) for n in (8,11,13)}
    dev,test = train_test_split(np.arange(len(y)),test_size=.15,stratify=y,random_state=17)
    folds = [(dev[a],dev[b]) for a,b in StratifiedKFold(5,shuffle=True,random_state=42)
             .split(dev,y[dev])]
    sig = hashlib.sha256(args.csv.read_bytes()+Path(__file__).read_bytes()+
                         str((sklearn.__version__,total)).encode()+dev.tobytes()).hexdigest()
    marker = cache/"kimlik.json"
    if marker.exists() and read(marker)!=sig:
        raise SystemExit("Veri, kod veya sürüm değişti. python main.py --klasor rf_yeni kullan.")
    save(marker,sig)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize",sampler=optuna.samplers.TPESampler(
        seed=42+len(list(cache.glob("ayar*.json")))))
    base = dict(BASE)
    if quick:
        base["n_estimators"]=20
    rows = []
    print("HIZLI KONTROL" if quick else "100 deney • 5 katlama • İlk deney referans")
    with tqdm(total=5*total,initial=len(list(cache.glob("kat*.json"))),unit="kat") as bar:
        for i in range(1,total+1):
            config = cache/f"ayar{i:03}.json"
            if config.exists():
                study.enqueue_trial(read(config))
            elif i==1:
                study.enqueue_trial(base)
            trial = study.ask()
            p = suggest(trial,quick)
            save(config,p)
            X = data[p["inputs"]]
            seconds = 0.
            scores = np.zeros(len(y))
            for j,(tr,va) in enumerate(folds,1):
                path = cache/f"kat{i:03}_{j}.json"
                if not path.exists():
                    bar.set_description(f"Deney {i}/{total} | kat {j}/5 | {p['n_estimators']} ağaç")
                    start=time.perf_counter()
                    fitted=model(p,args.jobs).fit(X.iloc[tr],y[tr])
                    s=fitted.predict_proba(X.iloc[va])[:,1]
                    save(path,dict(score=s.tolist(),seconds=time.perf_counter()-start))
                    bar.update()
                rec=read(path)
                seconds+=rec["seconds"]
                scores[va]=rec["score"]
            # Eşik ve Optuna hedefi yalnızca kat dışı geliştirme tahminlerinden gelir.
            c=cutoff(y[dev],scores[dev])
            m=metrics(y[dev],scores[dev],c)
            study.tell(trial,m["F1"])
            fs=[metrics(y[v],scores[v],c)["F1"] for _,v in folds]
            rows.append(dict(Deney=i,**m,KatF1Std=float(np.std(fs)),Saniye=seconds,**p))
            pd.DataFrame(rows).sort_values("F1",ascending=False).to_csv(
                out/"deneyler.csv",index=False,encoding="utf-8-sig")
            tqdm.write(f"Deney {i} | F1 {m['F1']:.2%} | En iyi {study.best_value:.2%}")
    winner=max(rows,key=lambda r:r["F1"])
    save(out/"kazanan.json",winner)
    # Seçim tamamlandıktan sonra sabit referans ve kazananı aynı testte değerlendir.
    results={}
    for name,p,row in [("Referans RF",base,rows[0]),("Seçilen RF",study.best_params,winner)]:
        X=data[p["inputs"]]
        fitted=model(p,args.jobs).fit(X.iloc[dev],y[dev])
        s=fitted.predict_proba(X.iloc[test])[:,1]
        results[name]=metrics(y[test],s,row["Esik"])
    table=pd.DataFrame(results).T
    table.to_csv(out/"test.csv",encoding="utf-8-sig")
    print("\nTEST\n",table.round(5).to_string())
    joblib.dump(dict(model=fitted,params=study.best_params,threshold=winner["Esik"],
                     columns=list(X.columns),sklearn=sklearn.__version__),out/"en_iyi_rf.joblib")
    pd.DataFrame(dict(Satir=test+2,Gercek=y[test],Skor=s,Tahmin=(s>=winner["Esik"]).astype(int))
                 ).to_csv(out/"tahminler.csv",index=False)
    report(out,table,rows,winner,study,y[test],s,fitted,X,quick)
    print("Rapor:",out/"rapor.html")


def predict(bundle,df):
    """Kendi kaydettiğin joblib dosyasını yükleyip ham ölçümlerle çağır."""
    x=features(df,bundle["params"]["inputs"])
    s=bundle["model"].predict_proba(x)[:,1]
    return s,(s>=bundle["threshold"]).astype(int)


def report(out,table,rows,win,study,y,s,fitted,X,quick):
    fig,axes=plt.subplots(2,2,figsize=(12,9),constrained_layout=True)
    ax=axes[0,0]
    fs=np.array([r["F1"] for r in rows])
    ids=np.arange(1,len(fs)+1)
    ax.scatter(ids,fs,color="#227d93",s=20)
    ax.plot(ids,np.maximum.accumulate(fs),color="#dd7034")
    ax.set(title="Kat dışı F1 ve o ana kadarki en iyi sonuç",xlabel="Deney",ylabel="F1")
    ax=axes[0,1]
    cm=confusion_matrix(y,s>=win["Esik"])
    ax.imshow(cm,cmap="Blues")
    for (i,j),v in np.ndenumerate(cm):
        ax.text(j,i,str(v),ha="center",va="center",color="white" if v>cm.max()/2 else "black")
    ax.set(xticks=[0,1],yticks=[0,1],xticklabels=["Sağlam","Arızalı"],
           yticklabels=["Sağlam","Arızalı"],xlabel="Tahmin",ylabel="Gerçek",title="Test matrisi")
    fpr,tpr,_=roc_curve(y,s)
    axes[1,0].plot(fpr,tpr)
    axes[1,0].plot([0,1],[0,1],"k--")
    axes[1,0].set(title="ROC",xlabel="Yanlış pozitif oranı",ylabel="Duyarlılık")
    prec,rec,_=precision_recall_curve(y,s)
    axes[1,1].plot(rec,prec)
    axes[1,1].set(title="Kesinlik ve duyarlılık",xlabel="Duyarlılık",ylabel="Kesinlik")
    fig.savefig(out/"ozet.png",dpi=160)
    plt.close(fig)
    imp=pd.Series(fitted[-1].feature_importances_,index=X.columns).sort_values()
    ax=imp.plot.barh(figsize=(9,5),color="#187b80",title="Girdi önemi • Safsızlık azalması")
    ax.figure.savefig(out/"girdiler.png",bbox_inches="tight",dpi=140)
    plt.close(ax.figure)
    extra=""
    if not quick and np.ptp(fs)>0:
        values=optuna.importance.get_param_importances(study,
            evaluator=optuna.importance.FanovaImportanceEvaluator(seed=42))
        ax=pd.Series(values).sort_values().plot.barh(figsize=(9,5),title="Hiperparametre önemi • fANOVA")
        ax.figure.savefig(out/"parametreler.png",bbox_inches="tight",dpi=140)
        plt.close(ax.figure)
        extra='<img src="parametreler.png">'
    title="Hızlı kontrol • Ödevde kullanma" if quick else "Random Forest ile makine arızası sınıflandırması"
    delta=100*(table.iloc[1].F1-table.iloc[0].F1)
    html=f"""<!doctype html><html lang="tr"><meta charset="utf-8"><title>{title}</title>
    <style>body{{font:17px/1.55 system-ui;color:#153549;max-width:1060px;margin:4% auto;padding:16px}}
    h1,h2{{color:#086b69}}img{{width:100%}}table{{border-collapse:collapse;font-size:14px}}
    th,td{{padding:8px;border-bottom:1px solid #ddd}}th{{background:#e1f3ef}}div{{overflow:auto}}</style>
    <h1>{title}</h1><p>Deney {win['Deney']} · {win['inputs']} giriş · {win['n_estimators']} ağaç ·
    Karar eşiği {win['Esik']:.6f}</p>
    <p>Beş katlamanın kat dışı tahminleri birleştirildi. Eşik ve model seçimi için kullanılan
    F1 puanı {win['F1']:.2%}. İlk deney referans modeli içerir.</p>
    <h2>Test sonuçları</h2><p>Seçilen model {len(y)} kayıttaki {sum(y)} arızanın {cm[1,1]} tanesini buldu.
    Yanlış alarm sayısı {cm[0,1]}, kaçırılan arıza sayısı {cm[1,0]}.
    Referansa göre test F1 farkı {delta:+.2f} yüzde puan.</p>
    <div>{table.round(5).to_html(border=0)}</div>
    <p>Test bölümü önceki karşılaştırmada da kullanıldı. Sonuçların bağımsız doğrulaması için
    yeni kayıtlar gerekir. Girdi önemleri nedensellik göstermez.</p>
    <img src="ozet.png"><h2>Seçilen ayarlar</h2>
    {pd.Series(study.best_params,name="Değer").to_frame().to_html(border=0)}
    <img src="girdiler.png">{extra}</html>"""
    (out/"rapor.html").write_text(html,encoding="utf8")


if __name__=="__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Durduruldu. Aynı komutla son tamamlanan katlamadan devam edebilirsin.")

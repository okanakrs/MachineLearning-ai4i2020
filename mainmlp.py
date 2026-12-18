"""Python 3.9+ | python main.py --hizli veya python main.py
Kurulum: python -m pip install torch pandas numpy scikit-learn matplotlib "optuna>=3.6,<5" tqdm
Aynı komut tamamlanan katlamaları korur. Yeni deney için --klasor yeni kullanın.
"""
import argparse, hashlib, json, os, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
import optuna
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (precision_recall_curve, roc_curve, roc_auc_score,
                             average_precision_score, confusion_matrix)

ROOT = Path(__file__).resolve().parent
SEED = 42
NUM = ["Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]",
       "Torque [Nm]", "Tool wear [min]"]
EXTRA = ["Sıcaklık farkı", "Güç", "Tork x aşınma", "Açısal hız", "Tork / devir"]
ACT = dict(ReLU=nn.ReLU, GELU=nn.GELU, Tanh=nn.Tanh, LeakyReLU=nn.LeakyReLU)


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    os.replace(tmp, path)


def features(df, count):
    a, b, rpm, torque, wear = df[NUM].to_numpy(dtype=float).T
    omega = rpm * (2*np.pi/60)
    cols = [a, b, rpm, torque, wear, b-a, torque*omega, torque*wear,
            omega, torque/np.where(rpm == 0, 1, rpm)]
    types = [(df["Type"] == k).to_numpy() for k in "HLM"]
    return np.column_stack(cols[:count-3] + types)


def transform(X, tr, va):
    # Ürün tipi göstergelerini değiştirme. Ölçekleyiciyi yalnız eğitimde öğren.
    s = StandardScaler().fit(X[tr, :-3])
    def apply(idx):
        return np.column_stack((s.transform(X[idx, :-3]), X[idx, -3:])).astype("float32")
    return apply(tr), apply(va), s


def params(t):
    cat = t.suggest_categorical
    depth = t.suggest_int("depth", 1, 5)
    p = dict(inputs=cat("inputs", [8, 11, 13]), depth=depth,
             width=cat("width", [8, 16, 32, 64, 128, 256]),
             batch=cat("batch", [16, 32, 64, 128]),
             activation=cat("activation", list(ACT)),
             optimizer=cat("optimizer", ["Adam", "AdamW", "SGD"]),
             lr=t.suggest_float("lr", 1e-5, 1e-2, log=True),
             weight=t.suggest_float("weight", 1., 30., log=True),
             decay=t.suggest_float("decay", 1e-7, 1e-2, log=True),
             dropout=t.suggest_float("dropout", 0., .5),
             bn=cat("bn", [False, True]))
    return p


def network(p):
    layers, n = [], p["inputs"]
    for i in range(p["depth"]):
        m = max(8, p["width"]//(2**i))
        layers.append(nn.Linear(n, m))
        if p["bn"]:
            layers.append(nn.BatchNorm1d(m))
        layers.extend([ACT[p["activation"]](), nn.Dropout(p["dropout"])])
        n = m
    return nn.Sequential(*layers, nn.Linear(n, 1))


def fit(p, X, y, tr, va, epochs, seed, stop=True):
    torch.manual_seed(seed)
    # Dış katlamanın doğrulama kayıtları erken durdurmada kullanılmaz.
    if stop:
        tr, inner = train_test_split(tr, test_size=.15, random_state=seed, stratify=y[tr])
    x, v, scaler = transform(X, tr, va)
    x, v, target = torch.from_numpy(x), torch.from_numpy(v), torch.Tensor(y[tr])
    if stop:
        z = torch.Tensor(np.column_stack((scaler.transform(X[inner, :-3]), X[inner, -3:])))
        truth = torch.Tensor(y[inner])
    model = network(p)
    opt = getattr(torch.optim, p["optimizer"])(model.parameters(), lr=p["lr"],
        weight_decay=p["decay"], **({"momentum": .9} if p["optimizer"] == "SGD" else {}))
    lossfn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([float(p["weight"])]))
    best, at, history = float("inf"), 0, []
    for epoch in range(1, epochs+1):
        model.train()
        total = 0.
        batches = list(torch.randperm(len(x)).split(p["batch"]))
        if len(batches)>1 and len(batches[-1]) == 1:
            batches[-2] = torch.cat(batches[-2:])
            batches.pop()
        for idx in batches:
            opt.zero_grad()
            loss = lossfn(model(x[idx]).flatten(), target[idx])
            loss.backward()  # Geri yayılım
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            opt.step()
            total += loss.item()*len(idx)
        model.eval()
        with torch.no_grad():
            val = lossfn(model(z).flatten(), truth).item() if stop else None
        history.append([epoch, total/len(x), val])
        if stop:
            if val < best-1e-5:
                best, at = val, epoch
                state = {k: w.clone() for k, w in model.state_dict().items()}
            if epoch-at >= 20:
                break
    if stop:
        model.load_state_dict(state)
    with torch.no_grad():
        score = model(v).flatten().sigmoid().numpy().astype(float)
    return score, at if stop else epochs, history, model, scaler


def threshold(y, score):
    p, r, t = precision_recall_curve(y, score)
    return float(t[np.argmax((2*p*r/np.maximum(p+r, 1e-15))[:-1])])


def metrics(y, score, cut):
    tn, fp, fn, tp = map(int, confusion_matrix(y, score >= cut, labels=[0,1]).ravel())
    return dict(F1=2*tp/max(1, 2*tp+fp+fn), Precision=tp/max(1, tp+fp),
                Recall=tp/max(1, tp+fn), Accuracy=(tn+tp)/len(y),
                AP=float(average_precision_score(y, score)), AUC=float(roc_auc_score(y, score)),
                TN=tn, FP=fp, FN=fn, TP=tp, Esik=cut)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hizli", action="store_true")
    parser.add_argument("--klasor", default="mlp_optuna")
    parser.add_argument("--csv", type=Path, default=ROOT/"ai4i2020.csv")
    args = parser.parse_args()
    trials, epochs = (2, 3) if args.hizli else (100, 500)
    out = ROOT / (args.klasor + ("_hizli" if args.hizli else ""))
    cache = out/"kayit"
    cache.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    df = pd.read_csv(args.csv)
    if not df.Type.isin(list("HLM")).all() or not np.isfinite(df[NUM]).all().all():
        raise ValueError("Type veya sayısal sütunlar geçersiz.")
    y = df["Machine failure"].to_numpy()
    if set(y) != {0, 1} or min(np.bincount(y.astype(int))) < 30:
        raise ValueError("Her iki sınıfta da en az 30 örnek gerekli.")
    dev, test = train_test_split(np.arange(len(y)), test_size=.15, stratify=y, random_state=17)
    folds = [(dev[i], dev[j]) for i,j in StratifiedKFold(5, shuffle=True,
             random_state=SEED).split(dev, y[dev])]
    signature = hashlib.sha256(args.csv.read_bytes()+Path(__file__).read_bytes()+
                               dev.tobytes()+str(epochs).encode()).hexdigest()
    marker = cache/"kimlik.txt"
    if marker.exists() and marker.read_text() != signature:
        raise ValueError("Veri veya kod değişti. --klasor yeni ile ayrı deney başlat.")
    marker.write_text(signature)
    data = {n: features(df,n) for n in (8,11,13)}
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42+len(list(cache.glob("ayar*.json")))))
    rows = []
    bar = tqdm(total=trials*5, initial=len(list(cache.glob("d*_k*.json"))), unit="kat")
    for i in range(trials):
        config = cache/f"ayar{i:03}.json"
        if config.exists():
            study.enqueue_trial(json.loads(config.read_text(encoding="utf8")))
        elif i < 2:
            study.enqueue_trial(dict(inputs=[8,11][i], depth=3, width=32, batch=32,
                activation="ReLU", optimizer="Adam", lr=.001, weight=5., decay=1e-7,
                dropout=0., bn=False))
        trial = study.ask()
        p = params(trial)
        save(config,p)
        scores = np.zeros(len(y))
        times, best_epochs = [], []
        for j,(tr,va) in enumerate(folds):
            path = cache/f"d{i:03}_k{j}.json"
            if not path.exists():
                bar.set_description(f"Deney {i+1}/{trials} | kat {j+1}/5")
                start = time.perf_counter()
                s, at, hist, _, _ = fit(p,data[p["inputs"]],y,tr,va,epochs,SEED+j)
                save(path,dict(scores=s.tolist(), epoch=at, history=hist,
                               seconds=time.perf_counter()-start))
                bar.update()
            rec = json.loads(path.read_text(encoding="utf8"))
            scores[va] = rec["scores"]
            times.append(rec["seconds"])
            best_epochs.append(rec["epoch"])
        cut = threshold(y[dev], scores[dev])
        m = metrics(y[dev],scores[dev],cut)
        study.tell(trial,m["F1"])
        fs = [metrics(y[v], scores[v], cut)["F1"] for _,v in folds]
        rows.append(dict(Deney=i+1, **m, KatF1Std=float(np.std(fs)),
                         Epoch=int(np.median(best_epochs)), Saniye=sum(times), **p))
        pd.DataFrame(rows).sort_values("F1",ascending=False).to_csv(
            out/"deneyler.csv",index=False,encoding="utf-8-sig")
        tqdm.write(f"Deney {i+1}: F1 {m['F1']:.2%} | En iyi {study.best_value:.2%}")
    bar.close()
    win = max(rows,key=lambda r:r["F1"])
    p = study.best_params
    s, _, history, model, scaler = fit(p,data[p["inputs"]],y,dev,test,win["Epoch"],SEED,False)
    torch.save(dict(params=p,state_dict=model.state_dict(),mean=scaler.mean_.tolist(),
                    scale=scaler.scale_.tolist(),threshold=win["Esik"],epoch=win["Epoch"],
                    columns=(NUM+EXTRA)[:p["inputs"]-3]+["Type_H","Type_L","Type_M"]),
               out/"en_iyi_model.pth")
    save(out/"kazanan.json", win)
    pd.DataFrame(history,columns=["Epoch","Egitim","Dogrulama"]).iloc[:,:2].to_csv(
        out/"egitim.csv",index=False)
    results = {"MLP":(s,win["Esik"])}
    # Aynı kayıtlar ve 11 girişle iki sabit referans model.
    for name, clf in [("Lojistik regresyon", LogisticRegression(class_weight="balanced",max_iter=2000)),
                      ("Random Forest", RandomForestClassifier(n_estimators=30 if args.hizli else 300,
                        class_weight="balanced_subsample",random_state=42,n_jobs=1))]:
        oof = np.zeros(len(y))
        for tr,va in folds+[(dev,test)]:
            x,v,_ = transform(data[11],tr,va)
            oof[va] = clf.fit(x,y[tr]).predict_proba(v)[:,1]
        results[name] = (oof[test],threshold(y[dev],oof[dev]))
    report(out,results,y[test],study,win,args.hizli)


def report(out,results,y,study,win,quick):
    table = pd.DataFrame({k:metrics(y,s,t) for k,(s,t) in results.items()}).T
    table.to_csv(out/"test.csv",encoding="utf-8-sig")
    print(table.round(4).to_string())
    fig, axes = plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
    for name,(s,t) in results.items():
        fpr,tpr,_ = roc_curve(y,s)
        prec,rec,_ = precision_recall_curve(y,s)
        axes[0].plot(fpr,tpr,label=f"{name}  {table.loc[name,'AUC']:.3f}")
        axes[1].plot(rec,prec,label=f"{name}  {table.loc[name,'AP']:.3f}")
    axes[0].plot([0,1],[0,1],"k--")
    axes[1].axhline(y.mean(),ls="--",color="gray")
    axes[0].set(title="ROC ve AUC",xlabel="Yanlış pozitif oranı",ylabel="Duyarlılık")
    axes[1].set(title="Kesinlik–duyarlılık ve AP",xlabel="Duyarlılık",ylabel="Kesinlik")
    for ax in axes:
        ax.legend()
    fig.savefig(out/"egriler.png",dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(2,2,figsize=(12,9),constrained_layout=True)
    table[["Precision","Recall","F1"]].plot.bar(ax=axes[0,0],rot=0,ylim=(0,1.22))
    axes[0,0].legend(ncol=3)
    axes[0,0].set_title("Test sonuçları")
    s,t = results["MLP"]
    cm = confusion_matrix(y,s>=t)
    ax = axes[0,1]
    ax.imshow(cm,cmap="Blues")
    for (i,j),v in np.ndenumerate(cm):
        ax.text(j,i,str(v),ha="center",va="center",color="white" if v>cm.max()/2 else "black")
    ax.set(xticks=[0,1],yticks=[0,1],xticklabels=["Sağlam","Arızalı"],
           yticklabels=["Sağlam","Arızalı"],xlabel="Tahmin",ylabel="Gerçek",title="MLP test matrisi")
    for j in range(5):
        path = out/"kayit"/f"d{win['Deney']-1:03}_k{j}.json"
        hist = np.array(json.loads(path.read_text())["history"])
        for ax,k in zip(axes[1],[1,2]):
            ax.plot(hist[:,0],hist[:,k],label=f"Kat {j+1}")
    for ax,title in zip(axes[1],["Eğitim kaybı","Erken durdurma için iç doğrulama kaybı"]):
        ax.set(title=title,xlabel="Epoch")
        ax.legend()
    fig.savefig(out/"ozet.png",dpi=160)
    plt.close(fig)
    extra = ""
    if not quick and len(set(study.trials_dataframe()["value"]))>1:
        evaluator = optuna.importance.FanovaImportanceEvaluator(seed=42)
        imp = optuna.importance.get_param_importances(study,evaluator=evaluator)
        ax = pd.Series(imp).sort_values().plot.barh(figsize=(8,5),title="F1 için hiperparametre önem tahmini")
        ax.figure.savefig(out/"onem.png",dpi=160,bbox_inches="tight")
        plt.close(ax.figure)
        extra = '<h2>Hiperparametreler</h2><p>fANOVA tahminleri bu arama aralığına özgüdür.</p><img src="onem.png">'
    title = "Hızlı kontrol • Eğitim sonuçlarını raporda kullanma" if quick else "Makine arızası sınıflandırması"
    html = f"""<!doctype html><html lang="tr"><meta charset="utf-8"><title>{title}</title>
    <style>body{{font:17px/1.6 system-ui;color:#123449;max-width:1050px;margin:4% auto;padding:15px}}
    h1,h2{{color:#056b68}}img{{width:100%}}table{{border-collapse:collapse;font-size:14px}}
    td,th{{padding:7px;border-bottom:1px solid #ccc}}th{{background:#def1ee}}div{{overflow:auto}}</style>
    <h1>{title}</h1><p>Deney {win['Deney']} · {win['inputs']} giriş · {win['Epoch']} epoch ·
    Karar eşiği {win['Esik']:.6f}</p>
    <p>Beş katlamanın dış doğrulama tahminleri birleştirildi. Arıza F1 puanını en yüksek yapan
    eşik ve yapılandırma seçildi. Seçim F1 değeri {win['F1']:.2%}. Her katlamada eğitim
    kayıtlarının %15’i erken durdurmaya ayrıldı. Nihai MLP, en iyi epoch sayılarının medyanıyla
    geliştirme kümesinin tamamında yeniden eğitildi.</p>
    <h2>Test • {len(y)} kayıt</h2><p>MLP {sum(y)} arızanın {int(cm[1,1])} tanesini buldu.
    Yanlış alarm sayısı {cm[0,1]}, kaçırılan arıza sayısı {cm[1,0]}.
    Referans modeller 11 giriş kullanır. Test kayıtları bu çalışmadaki seçime katılmadı.
    Önceki denemelerle aynı kaynaktan geldikleri için bağımsız saha doğrulaması gerekebilir.</p>
    <div>{table.round(4).to_html(border=0)}</div><img src="ozet.png"><img src="egriler.png">{extra}
    <h2>MLP ayarları</h2>{pd.Series(study.best_params,name='Değer').to_frame().to_html(border=0)}</html>"""
    (out/"rapor.html").write_text(html,encoding="utf8")
    print("Rapor:",out/"rapor.html")


if __name__ == "__main__":
    main()

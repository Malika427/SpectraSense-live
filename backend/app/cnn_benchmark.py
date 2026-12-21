
"""Optional 1-D CNN benchmark over researcher-uploaded, labeled I/Q NPZ samples.

This does not claim to reproduce a named public benchmark split. To compare with
published work, upload the actual benchmark's official train/test samples and
preserve its split identifiers as metadata in a future extension.
"""
from pathlib import Path
import json, random
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ROOT=Path(__file__).resolve().parents[2]
SAMPLES=ROOT/"data"/"labeled_samples"
OUT=Path(__file__).resolve().parents[1]/"models"/"cnn_iq_benchmark"

def train_cnn(test_size=0.2,seed=42,epochs=12,batch_size=32):
    try:
        import torch
        from torch import nn
        from torch.utils.data import TensorDataset,DataLoader
    except ImportError as exc:
        raise RuntimeError("Install optional benchmark dependencies: pip install torch") from exc
    rows=[]
    # Read sample metadata from SQLite, then load only safe NPZ archives.
    import sys
    sys.path.insert(0,str(ROOT/"backend"))
    from app.db import connect
    with connect() as con:
        records=con.execute("SELECT id,stored_path,label FROM dataset_samples WHERE active=1 ORDER BY id").fetchall()
    for rec in records:
        path=ROOT/rec["stored_path"]
        if not path.exists(): continue
        with np.load(path,allow_pickle=False) as z:
            if "iq_samples" not in z: continue
            x=np.asarray(z["iq_samples"])
        if np.iscomplexobj(x): iq=np.stack([x.real.reshape(-1),x.imag.reshape(-1)],axis=0)
        elif x.ndim==2 and x.shape[1]==2: iq=x.T
        else: continue
        n=4096
        if iq.shape[1]<n: iq=np.pad(iq,((0,0),(0,n-iq.shape[1])))
        iq=iq[:,:n].astype(np.float32)
        scale=float(np.max(np.abs(iq)))
        if scale>0: iq/=scale
        rows.append((iq,str(rec["label"]),int(rec["id"])))
    if len(rows)<10: raise ValueError(f"Need at least 10 valid labeled I/Q sample files; found {len(rows)}.")
    labels=[r[1] for r in rows]
    le=LabelEncoder(); y=le.fit_transform(labels)
    counts=np.bincount(y)
    if len(le.classes_)<2 or counts.min()<2:
        raise ValueError("Need at least two modulation classes and at least two files per class.")
    X=np.stack([r[0] for r in rows])
    idx=np.arange(len(rows))
    tr,te=train_test_split(idx,test_size=test_size,random_state=seed,stratify=y)
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    device="cuda" if torch.cuda.is_available() else "cpu"
    class Net(nn.Module):
        def __init__(self,nclass):
            super().__init__()
            self.features=nn.Sequential(
              nn.Conv1d(2,32,7,padding=3),nn.BatchNorm1d(32),nn.ReLU(),nn.MaxPool1d(2),
              nn.Conv1d(32,64,5,padding=2),nn.BatchNorm1d(64),nn.ReLU(),nn.MaxPool1d(2),
              nn.Conv1d(64,96,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool1d(1))
            self.head=nn.Sequential(nn.Flatten(),nn.Linear(96,64),nn.ReLU(),nn.Dropout(.25),nn.Linear(64,nclass))
        def forward(self,x):return self.head(self.features(x))
    model=Net(len(le.classes_)).to(device)
    train_ds=TensorDataset(torch.tensor(X[tr]),torch.tensor(y[tr],dtype=torch.long))
    loader=DataLoader(train_ds,batch_size=batch_size,shuffle=True)
    opt=torch.optim.Adam(model.parameters(),lr=1e-3); loss_fn=nn.CrossEntropyLoss()
    history=[]
    for epoch in range(epochs):
        model.train(); total=0
        for xb,yb in loader:
            xb,yb=xb.to(device),yb.to(device); opt.zero_grad(); loss=loss_fn(model(xb),yb); loss.backward(); opt.step(); total+=float(loss.item())*len(xb)
        history.append({"epoch":epoch+1,"train_loss":total/len(train_ds)})
    model.eval()
    with torch.no_grad():
        pred=model(torch.tensor(X[te]).to(device)).argmax(1).cpu().numpy()
    metrics={"accuracy":float(accuracy_score(y[te],pred)),
      "classification_report":classification_report(y[te],pred,labels=list(range(len(le.classes_))),target_names=list(le.classes_),output_dict=True,zero_division=0),
      "confusion_matrix":confusion_matrix(y[te],pred,labels=list(range(len(le.classes_)))).tolist(),
      "labels":list(le.classes_),"train_samples":len(tr),"test_samples":len(te),
      "all_sample_ids":[r[2] for r in rows],"sample_rate_hz":"not supplied; normalized I/Q only",
      "split":"stratified random sample-file split; not an official published benchmark split",
      "device":device,"epochs":epochs,"history":history}
    OUT.mkdir(parents=True,exist_ok=True)
    torch.save({"state_dict":model.cpu().state_dict(),"labels":list(le.classes_),"input_length":4096},OUT/"cnn_iq.pt")
    (OUT/"metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    return metrics

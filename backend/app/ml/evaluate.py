import argparse,json
from pathlib import Path
import pandas as pd, joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report,confusion_matrix,accuracy_score,f1_score
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(); p.add_argument("--data",required=True); a=p.parse_args()
    df=pd.read_csv(a.data).dropna(subset=["text","label"])
    df["label"]=df.label.astype(str).str.lower().str.strip(); df=df[df.label.isin(["real","fake"])]
    _,xt,_,yt=train_test_split(df.text.astype(str),df.label,test_size=.25,random_state=42,stratify=df.label)
    model=joblib.load(ROOT/"artifacts"/"baseline.joblib"); pred=model.predict(xt)
    report={"accuracy":float(accuracy_score(yt,pred)),"macro_f1":float(f1_score(yt,pred,average="macro")),
            "classification_report":classification_report(yt,pred,output_dict=True,zero_division=0),
            "confusion_matrix":confusion_matrix(yt,pred,labels=["fake","real"]).tolist(),"labels_order":["fake","real"]}
    (ROOT/"artifacts"/"evaluation.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=="__main__": main()

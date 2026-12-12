# Optional transformer fine-tuning. Install torch, transformers, datasets, accelerate first.
import argparse
from pathlib import Path
import pandas as pd, numpy as np
from datasets import Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,f1_score
from transformers import AutoTokenizer,AutoModelForSequenceClassification,TrainingArguments,Trainer
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(); p.add_argument("--data",required=True)
    p.add_argument("--model",default="csebuetnlp/banglabert"); p.add_argument("--epochs",type=int,default=3); a=p.parse_args()
    df=pd.read_csv(a.data).dropna(subset=["text","label"])
    df["label"]=df.label.astype(str).str.lower().str.strip(); df=df[df.label.isin(["real","fake"])]
    if len(df)<100 or df.label.nunique()!=2: raise SystemExit("Need at least 100 reviewed examples and both labels; more is strongly recommended.")
    df["labels"]=df.label.map({"fake":0,"real":1})
    tr,va=train_test_split(df[["text","labels"]],test_size=.2,random_state=42,stratify=df.labels)
    tok=AutoTokenizer.from_pretrained(a.model)
    def encode(batch): return tok(batch["text"],truncation=True,padding="max_length",max_length=256)
    train=Dataset.from_pandas(tr,preserve_index=False).map(encode,batched=True)
    valid=Dataset.from_pandas(va,preserve_index=False).map(encode,batched=True)
    model=AutoModelForSequenceClassification.from_pretrained(a.model,num_labels=2,id2label={0:"fake",1:"real"},label2id={"fake":0,"real":1})
    def metric(out):
        logits,labels=out; pred=np.argmax(logits,axis=-1)
        return {"accuracy":accuracy_score(labels,pred),"macro_f1":f1_score(labels,pred,average="macro")}
    out=ROOT/"artifacts"/"banglabert"
    args=TrainingArguments(output_dir=str(out),num_train_epochs=a.epochs,per_device_train_batch_size=8,
        per_device_eval_batch_size=8,eval_strategy="epoch",save_strategy="epoch",
        load_best_model_at_end=True,metric_for_best_model="macro_f1",report_to="none")
    trainer=Trainer(model=model,args=args,train_dataset=train,eval_dataset=valid,processing_class=tok,compute_metrics=metric)
    trainer.train(); trainer.save_model(str(out)); tok.save_pretrained(str(out))
    print("Saved model:",out)
if __name__=="__main__": main()

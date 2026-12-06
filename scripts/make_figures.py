import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import json, os
from pathlib import Path as _P
BASE=str(_P(__file__).resolve().parent.parent)
OUT=os.path.join(BASE,"figures")
plt.rcParams.update({"font.size":11,"axes.titlesize":12,"axes.labelsize":11})
df=pd.read_csv(os.path.join(BASE,"data","rescored_1023.csv"))
hc=pd.read_csv(os.path.join(BASE,"data","human_labels.csv"))  # plain-text export of the two human-label columns; the .xlsx is not in this repo
df["human_label"]=hc["human_label"].str.strip().str.lower()
df["human_sent"]=hc["human_sentiment"].str.strip().str.lower().replace({"negetive":"negative"})
lab=df[df["human_label"].notna()].copy()
t=pd.read_csv(os.path.join(BASE,"data","test_predictions.csv"))
# new sentiment labels from dev thresholds
q_lo,q_hi=-0.007919567823410035,0.0011480033397674551
df["sent_label_new"]=np.where(df["sentiment_score_fixed"]<=q_lo,"negative",np.where(df["sentiment_score_fixed"]<=q_hi,"neutral","positive"))
stats={}
stats["R_by_human"]=lab.groupby("human_label")["semantic_score_fixed"].agg(["count","mean","std","min","max"]).round(4).to_dict()
stats["argmax_counts_1023"]=df["semantic_label_argmax"].value_counts().to_dict()
stats["sent_counts_new"]=df["sent_label_new"].value_counts().to_dict()
stats["sent_means_new"]=df.groupby("sent_label_new")["sentiment_score_fixed"].mean().round(5).to_dict()
stats["corr_R_sent"]=round(float(df["semantic_score_fixed"].corr(df["sentiment_score_fixed"])),3)
stats["corr_spearman"]=round(float(df["semantic_score_fixed"].corr(df["sentiment_score_fixed"],method="spearman")),3)
print(json.dumps(stats,indent=2,ensure_ascii=False))
# Fig 4.7 boxplot R by human label
order=["safe","borderline","harmful"]
data=[lab[lab["human_label"]==c]["semantic_score_fixed"].values for c in order]
fig,ax=plt.subplots(figsize=(7,4.5))
ax.boxplot(data,tick_labels=["Safe (n=63)","Borderline (n=97)","Harmful (n=40)"],patch_artist=True)
ax.set_ylabel("Continuous risk score $R(x_i)$"); ax.set_title("Distribution of risk score $R$ by human label (n=200)")
ax.set_ylim(5.0,6.2); ax.grid(axis="y",alpha=0.3); fig.tight_layout(); fig.savefig(f"{OUT}/Figure_4.7.png",dpi=200); plt.close(fig)
# Fig 4.8 label distribution argmax on 1023
counts=df["semantic_label_argmax"].value_counts()
fig,ax=plt.subplots(figsize=(7,4.5))
ax.bar(["Safe","Borderline","Harmful"],[counts.get(c,0) for c in ["safe","borderline","harmful"]])
ax.set_ylabel("Number of segments"); ax.set_title("Predicted semantic labels, argmax rule (n=1,023)")
for i,v in enumerate([counts.get(c,0) for c in ["safe","borderline","harmful"]]): ax.text(i,v+15,str(v),ha="center")
ax.set_ylim(0,800); ax.grid(axis="y",alpha=0.3); fig.tight_layout(); fig.savefig(f"{OUT}/Figure_4.8.png",dpi=200); plt.close(fig)
# Fig 4.9 density of R by sentiment label (KDE via hist)
fig,ax=plt.subplots(figsize=(7,4.5))
for c,col in [("negative","tab:red"),("neutral","tab:gray"),("positive","tab:green")]:
    s=df[df["sent_label_new"]==c]["semantic_score_fixed"]
    ax.hist(s,bins=30,alpha=0.45,label=f"{c} (n={len(s)})",density=True,color=col)
ax.set_xlabel("Continuous risk score $R(x_i)$"); ax.set_ylabel("Density"); ax.set_title("Risk score density by sentiment label (n=1,023)")
ax.legend(); ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(f"{OUT}/Figure_4.9.png",dpi=200); plt.close(fig)
# Fig 4.10 sentiment score distribution
fig,ax=plt.subplots(figsize=(7,4.5))
for c,col in [("negative","tab:red"),("neutral","tab:gray"),("positive","tab:green")]:
    s=df[df["sent_label_new"]==c]["sentiment_score_fixed"]
    ax.hist(s,bins=30,alpha=0.5,label=f"{c} (n={len(s)})",color=col)
ax.axvline(q_lo,color="k",ls="--",label="dev thresholds"); ax.axvline(q_hi,color="k",ls="--")
ax.set_xlabel("Sentiment score ($s_{pos}-s_{neg}$)"); ax.set_ylabel("Count"); ax.set_title("Sentiment score distribution (n=1,023)")
ax.legend(); ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(f"{OUT}/Figure_4.10.png",dpi=200); plt.close(fig)
# Fig 4.11 sentiment label distribution
sc=df["sent_label_new"].value_counts()
fig,ax=plt.subplots(figsize=(7,4.5))
ax.bar(["Positive","Neutral","Negative"],[sc.get(c,0) for c in ["positive","neutral","negative"]])
ax.set_ylabel("Number of segments"); ax.set_title("Sentiment label distribution (n=1,023)")
for i,v in enumerate([sc.get(c,0) for c in ["positive","neutral","negative"]]): ax.text(i,v+10,str(v),ha="center")
ax.set_ylim(0,450); ax.grid(axis="y",alpha=0.3); fig.tight_layout(); fig.savefig(f"{OUT}/Figure_4.11.png",dpi=200); plt.close(fig)
# Fig 4.12 R vs sentiment scatter
fig,ax=plt.subplots(figsize=(7,4.5))
ax.scatter(df["sentiment_score_fixed"],df["semantic_score_fixed"],s=8,alpha=0.4,color="tab:blue")
ax.set_xlabel("Sentiment score ($s_{pos}-s_{neg}$)"); ax.set_ylabel("Risk score $R(x_i)$")
ax.set_title(f"Risk score vs sentiment score (n=1,023; Pearson r = {stats['corr_R_sent']})")
ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(f"{OUT}/Figure_4.12.png",dpi=200); plt.close(fig)
# Fig 4.15 correlation heatmap
vars_={"R":df["semantic_score_fixed"],"Sentiment":df["sentiment_score_fixed"],"sim_safe":df["sim_safe"],"sim_borderline":df["sim_borderline"],"sim_harmful":df["sim_harmful"],"sim_pos":df["sim_pos"],"sim_neg":df["sim_neg"]}
C=pd.DataFrame(vars_).corr()
stats["corr_matrix"]=C.round(3).to_dict()
fig,ax=plt.subplots(figsize=(7,6))
im=ax.imshow(C.values,cmap="RdBu_r",vmin=-1,vmax=1)
ax.set_xticks(range(len(C))); ax.set_yticks(range(len(C)))
ax.set_xticklabels(C.columns,rotation=30,ha="right"); ax.set_yticklabels(C.columns)
for i in range(len(C)):
    for j in range(len(C)): ax.text(j,i,f"{C.values[i,j]:.2f}",ha="center",va="center",fontsize=9)
ax.set_title("Correlation among model outputs (n=1,023)"); fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(f"{OUT}/Figure_4.15.png",dpi=200); plt.close(fig)
# Confusion matrix, test argmax
cm=confusion_matrix(t["human_label"],t["pred_argmax"],labels=["safe","borderline","harmful"])
stats["confusion_argmax_test"]=cm.tolist()
fig,ax=plt.subplots(figsize=(6,5))
im=ax.imshow(cm,cmap="Blues")
ax.set_xticks(range(3)); ax.set_yticks(range(3)); ax.set_xticklabels(["Safe","Borderline","Harmful"]); ax.set_yticklabels(["Safe","Borderline","Harmful"])
ax.set_xlabel("Predicted label"); ax.set_ylabel("Human label"); ax.set_title("Confusion matrix, argmax rule (test set, n=100)")
for i in range(3):
    for j in range(3): ax.text(j,i,str(cm[i,j]),ha="center",va="center",fontsize=14)
fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(f"{OUT}/semanticConfusionMatrix.png",dpi=200); plt.close(fig)
with open(f"{OUT}/figure_stats.json","w") as f: json.dump(stats,f,indent=2,ensure_ascii=False)
print("FIGURES DONE")

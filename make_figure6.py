import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
rows=[("EEGMMIDB\nEEG-Conformer − CNN-only",0.0214,-0.0021,-0.0140,0.0098),
      ("EEGMMIDB\nEEG-Conformer − EEGNet variant",0.0134,0.0104,-0.0112,0.0320),
      ("BCI IV-2a\nEEG-Conformer − CNN-only",-0.0069,0.0052,-0.0148,0.0251),
      ("BCI IV-2a\nEEG-Conformer − EEGNet variant",-0.0330,-0.0016,-0.0166,0.0134)]
B,O="#1f5f8b","#c77a17"
fig,ax=plt.subplots(figsize=(7.51,3.75),dpi=300)
for i,(lab,single,m,lo,hi) in enumerate(rows):
    y=len(rows)-1-i
    ax.plot([lo,hi],[y-0.13,y-0.13],color=B,lw=3,solid_capstyle="round")
    ax.plot(m,y-0.13,"o",color=B,ms=8,label="Repeated evaluation (mean, 95% CI)" if i==0 else None)
    ax.plot(single,y+0.13,"D",color=O,ms=8,label="Single participant-wise split" if i==0 else None)
    f=lambda v:("+" if v>=0 else "−")+f"{abs(v):.4f}"
    ax.text(0.0445,y+0.13,f(single),color=O,va="center",fontsize=9)
    ax.text(0.0445,y-0.13,f(m),color=B,va="center",fontsize=9)
ax.axvline(0,color="#555",lw=1.2)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1],fontsize=9)
ax.set_xlim(-0.04,0.044); ax.set_ylim(-0.6,3.6)
ax.set_xticks([-0.04,-0.03,-0.02,-0.01,0,0.01,0.02,0.03,0.04])
ax.set_xticklabels(["−0.04","−0.03","−0.02","−0.01","0","0.01","0.02","0.03","0.04"],fontsize=9)
ax.set_xlabel("Difference in accuracy",fontsize=10)
for s in ("top","right"): ax.spines[s].set_visible(False)
fig.legend(loc="upper center",ncol=2,frameon=False,fontsize=9,bbox_to_anchor=(0.58,1.0))
fig.subplots_adjust(left=0.30,right=0.90,top=0.87,bottom=0.15)
fig.savefig("image6_new.png"); fig.savefig("Figure6.pdf")

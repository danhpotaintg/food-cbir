import os, cv2, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from db import DB
from features import extract_all
from search import Engine, query_from_features
OUT="report_assets"; eng=Engine(DB().load_all()); paths=list(eng.D["path"])
plt.rcParams.update({"font.size":8})
def rgb(b): return cv2.cvtColor(b,cv2.COLOR_BGR2RGB)
def lab2rgb(l): return cv2.cvtColor(np.uint8([[np.clip(l[:3],0,255)]]),cv2.COLOR_LAB2RGB)[0,0]/255
def feats_fig(p,name):
    f=extract_all("data/"+p)
    fig=plt.figure(figsize=(10,5.2)); gs=fig.add_gridspec(2,5)
    ax=fig.add_subplot(gs[0,0]); ax.imshow(rgb(f["bgr"])); ax.set_title("Ảnh truy vấn"); ax.axis("off")
    ax=fig.add_subplot(gs[1,0]); ax.imshow(rgb(cv2.bitwise_and(f["bgr"],f["bgr"],mask=f["mask"]))); ax.set_title("Vùng sau tách mặt nạ"); ax.axis("off")
    ax=fig.add_subplot(gs[0,1:3]); ax.bar(range(256),f["color"]["hsv_hist"],width=1,color="#4C78A8"); ax.set_title("Histogram màu HSV (256 bin)"); ax.set_xlabel("chỉ số bin")
    ax=fig.add_subplot(gs[1,1:3]); x0=0
    for r in f["color"]["dominant"]:
        ax.barh(0,r[3],left=x0,color=lab2rgb(r[:3])); ax.text(x0+r[3]/2,0,f"{r[3]:.0%}",ha="center",va="center",color="w",bbox=dict(fc="k",alpha=.45,lw=0,pad=1)); x0+=r[3]
    ax.set_xlim(0,1); ax.set_yticks([]); ax.set_title("3 màu chủ đạo (tỉ lệ diện tích)")
    ax=fig.add_subplot(gs[0,3]); ax.bar(range(10),f["texture"]["lbp"],color="#59A14F"); ax.set_title("LBP uniform (10 bin)")
    ax=fig.add_subplot(gs[1,3]); ax.bar(range(8),f["texture"]["edge_hist"],color="#F28E2B"); ax.set_title("Hướng cạnh (8 hướng)")
    ax=fig.add_subplot(gs[0,4]); ax.imshow(f["shape"]["layout"].reshape(3,3)[:,[0,1,2]],cmap="viridis",aspect="auto"); ax.set_xticks(range(3)); ax.set_xticklabels("HSV"); ax.set_yticks(range(3)); ax.set_yticklabels(["Tâm","Giữa","Rìa"]); ax.set_title("Bố cục 3 vòng")
    ax=fig.add_subplot(gs[1,4]); ax.axis("off"); s=f["shape"]["scalars"]; g=f["texture"]["glcm"]
    ax.text(0,1,"Hình dạng:\n"+"\n".join(f"{n} = {v:.3f}" for n,v in zip(["diện tích","chu vi","tỉ lệ R/C","độ tròn","độ đặc"],s))+"\n\nGLCM:\n"+"\n".join(f"{n} = {v:.3f}" for n,v in zip(["contrast","dissim","homog","energy","corr"],g)),va="top",fontsize=7.5)
    fig.tight_layout(); fig.savefig(f"{OUT}/{name}_features.png",dpi=170); plt.close(fig); return f
def top_fig(p,name,f):
    i=paths.index(p); res=eng.search(query_from_features(f),k=5,exclude_id=int(eng.D["ids"][i]))
    fig,axs=plt.subplots(1,6,figsize=(12,2.7))
    axs[0].imshow(rgb(f["bgr"])); axs[0].set_title(f"TRUY VẤN\n{eng.D['dish'][i]}",fontsize=8,color="#1f4e79"); axs[0].axis("off")
    for ax,r in zip(axs[1:],res):
        im=cv2.imread("data/"+r["path"]); ax.imshow(rgb(im)); ok=r["dish"]==eng.D["dish"][i]; ax.axis("off")
        for s in ax.spines.values(): s.set_visible(False)
        ax.set_title(f"#{r['rank']} {r['dish']}\nsim={r['similarity']:.3f}",fontsize=8,color="green" if ok else "red")
    fig.tight_layout(); fig.savefig(f"{OUT}/{name}_top5.png",dpi=170); plt.close(fig)
    return res
import json
out={}
for p,name in [("baozi/baozi_004.jpg","A"),("Pho/155.jpg","B"),("twice cooked pork/twice cooked pork_001.jpg","C")]:
    f=feats_fig(p,name); res=top_fig(p,name,f)
    out[name]={"query":p,"res":[{k:r[k] for k in["rank","path","dish","distance","similarity","group","sub"]} for r in res],
      "feat":{"hsv_top":np.sort(f["color"]["hsv_hist"])[::-1][:6].round(3).tolist(),"dom":f["color"]["dominant"].round(2).tolist(),"mom":f["color"]["moments"].round(3).tolist(),
              "lbp":f["texture"]["lbp"].round(3).tolist(),"glcm":f["texture"]["glcm"].round(3).tolist(),"edge":f["texture"]["edge_hist"].round(3).tolist(),"ed":float(f["texture"]["edge_density"]),
              "shape":f["shape"]["scalars"].round(3).tolist(),"hu":f["shape"]["hu"].round(3).tolist(),"layout":f["shape"]["layout"].round(3).tolist()}}
json.dump(out,open(f"{OUT}/examples.json","w"),ensure_ascii=False,indent=1)
print(json.dumps(out["A"]["res"],ensure_ascii=False)[:1500]); print(out["A"]["feat"])

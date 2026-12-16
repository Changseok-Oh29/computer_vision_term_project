"""E7 report graphics. Each dot is one adjacent pair or one manual mark."""
import cv2
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

INK = "#163249"
TEAL = "#007570"
RUST = "#b74721"


def draw_table(path, summary):
    fig = Figure(figsize=(10.8, 2.04), facecolor="white")
    ax = fig.add_axes([0,0,1,1])
    ax.set_axis_off()
    ax.set_xlim(0,1)
    ax.set_ylim(0,5)
    ax.axhspan(4,5,color=INK)
    for y in [0,2]:
        ax.axhspan(y,y+1,color="#edf4f6")
    lines = [["Interval", "Frames", "Pairs", "Mean inliers / pair", "Mean endpoint error (px)"]]
    for r in summary:
        lines.append([str(r["interval"]),str(r["frames"]),str(r["pairs"]),
                      f"{r['mean_inliers']:.2f}",f"{r['mean_error_px']:.2f}"])
    for i, values in enumerate(lines):
        for j,(x,s) in enumerate(zip([.017,.216,.327,.62,.982],values)):
            ax.text(x,4.5-i,s,ha="left" if not j else "right",va="center",
                    fontsize=12.7,color=INK if i else "white",weight="normal" if i else "bold")
    ax.axhline(0,color=INK,lw=2)
    fig.savefig(path,dpi=300)


def comparison(path, summary, pairs, details):
    fig = Figure(figsize=(11.5,3.78), facecolor="white")
    for k,(title,data,value,color) in enumerate([
        ("(a)  Inliers per adjacent pair",pairs,"inliers",TEAL),
        ("(b)  Accumulated error at frame 300 (px)",details,"error_px",RUST)]):
        ax = fig.add_axes([.064+.493*k,.266,.423,.584])
        ax.set_title(title,loc="left",pad=13,fontsize=13,color=INK,weight="bold")
        for j,row in enumerate(summary):
            ys = np.asarray([float(r[value]) for r in data if int(r["interval"])==row["interval"]])
            jitter = np.linspace(-.16,.16,len(ys))
            ax.scatter(j+jitter,ys,facecolor=color,edgecolor="white",linewidth=.3,
                       alpha=.85 if not k else .94,s=26 if not k else 34,zorder=4)
            ax.plot([j-.24,j+.24],[ys.mean()]*2,lw=2.4,color=INK,zorder=3)
        ax.set_xlim(-.5,3.5)
        ax.set_ylim(bottom=0,top=ax.get_ylim()[1]*1.045)
        ax.yaxis.set_major_locator(MaxNLocator(5,integer=True))
        ax.set_xticks(range(4),[str(r["interval"]) for r in summary])
        ax.set_xlabel("Frame interval",fontsize=11.5,labelpad=5,color=INK)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#d3dfe7",lw=.8)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.spines["bottom"].set_visible(True)
        ax.spines["bottom"].set_color("#9eacb5")
        ax.tick_params(length=0,labelsize=11,pad=5,colors=INK)
    from matplotlib.lines import Line2D
    entries = [Line2D([],[],color=TEAL,marker="o",ls="",label="One adjacent pair"),
               Line2D([],[],color=RUST,marker="o",ls="",label="One check point"),
               Line2D([],[],color=INK,lw=2.5,label="Mean")]
    fig.legend(handles=entries,loc="lower center",ncol=3,fontsize=10.5,labelcolor=INK,
               frameon=False,handlelength=1.6,borderaxespad=.12)
    fig.savefig(path,dpi=300)


def checkpoints(root,path,points):
    fig = Figure(figsize=(8.5,4.8), facecolor="white")
    for j,(idx,source,left) in enumerate([(1,60,975),(5,300,0)]):
        file = root/f"data/frames/E7/every_60/frame_{idx:03}.jpg"
        im = cv2.imdecode(np.frombuffer(file.read_bytes(),np.uint8),cv2.IMREAD_COLOR)
        ax = fig.add_axes([.02+.492*j,.025,.465,.875])
        ax.imshow(im[...,::-1],interpolation="nearest")
        ax.set_xlim(left-.5,left+304.5)
        ax.set_ylim(719.5,315.5)
        ax.set_axis_off()
        ax.set_title(f"Source frame {source}",color=INK,weight="bold",pad=8,fontsize=13)
        for i,(x,y) in enumerate(points[:,2*j:2*j+2]):
            ax.scatter([x],[y],s=120,facecolor="none",edgecolor="white",linewidth=3)
            ax.scatter([x],[y],s=120,facecolor="none",edgecolor="#cb3228",linewidth=1.5)
            ax.annotate(f"P{i+1}",xy=(x,y),xytext=(-34 if x-left>150 else 34,12),
                        textcoords="offset points",ha="center",va="center",color="white",
                        fontsize=10,weight="bold",bbox=dict(boxstyle="round,pad=.25",fc=INK,ec="white"),
                        arrowprops=dict(arrowstyle="-",color=INK,lw=1.5,shrinkB=6))
    fig.savefig(path,dpi=250)


def draw_results(root,out,summary,pairs,details,points):
    draw_table(out/"tables/report.png",summary)
    comparison(out/"figures/comparison.png",summary,pairs,details)
    checkpoints(root,out/"figures/checkpoints.png",points)

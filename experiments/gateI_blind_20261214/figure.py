"""Chinese research figure. Render from results and sensitivity, without model access."""
from pathlib import Path
from contextlib import nullcontext
import json
import os
import sys
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
tools = os.environ.get("SCIENTIFIC_VISUALIZATION")
if tools:
    sys.path[:0] = [str(Path(tools)/p) for p in ("scripts","assets")]
    from style_presets import style_context
    from figure_export import export_figure

INK, BLUE, RED, GREEN = "#172B40", "#0072B2", "#B34300", "#006B53"
GROUPS = ("clean","jpeg25","blur3","erasing25",376358,237511)
LABELS = ["原图  7","JPEG  7","模糊  8","擦除  6","伪造  376358","伪造  237511"]


def chart(ax, rows, key, heading, cut, lower):
    for j, group in enumerate(GROUPS):
        x = [r[key] for r in rows if (r["uid"] if r["condition"].startswith("reprompt") else r["condition"])==group]
        marker, color = [("o",BLUE),("s",GREEN),("D",RED)][max(0,j-3)]
        offs = np.linspace(-.24,.24,len(x)) if j<4 else np.zeros(1)
        ax.scatter(x,5-j+offs,s=32 if j<4 else 57, marker=marker,c=color,edgecolor="white",
                   linewidth=.55,zorder=4)
        if j==5:
            ax.annotate(f"{x[0]:.3f}",(x[0],0),xytext=(32 if key=="code_37_Q" else 8,0),textcoords="offset points",
                        va="center",c=color,fontsize=10,fontweight="bold")
    ax.set_yticks(range(5,-1,-1),LABELS,fontsize=9.3)
    ax.set_ylim(-.65,5.7)
    ax.axvline(cut,color=INK,ls=(0,(3,3)),lw=1.2,zorder=2)
    ax.set_title(heading,fontsize=12.5,color=INK,loc="left",pad=11,fontweight="bold")
    ax.tick_params(axis="x",labelsize=9,colors=INK,length=3)
    ax.tick_params(axis="y",colors=INK,length=0,pad=6)
    ax.grid(axis="y",visible=True,color="#DFE6EA",linewidth=.65)
    ax.grid(axis="x",visible=False)
    ax.spines[["top","left","right"]].set_visible(False)
    ax.spines["bottom"].set_color("#9EAEB7")
    if lower:
        ax.set_xscale("log")
        ticks = [.05,.1,.2,.5,1,2,5,10,20] if "37" in key else [1,2,5,10,20]
        ax.set_xticks(ticks,[str(v) for v in ticks])
        ax.set_xlim((.039,24) if "37" in key else (.69,27))
        ax.minorticks_off()
    else:
        ax.set_xlim((-2,2.23) if key.startswith("geometry") else (0,46))
    ax.set_xlabel(("低于 " if lower else "高于 ")+f"{cut:.3f} 时触发"+("    ·    对数刻度" if lower else ""),
                  fontsize=9.6,color=INK,labelpad=6)


def main():
    d = json.loads((ROOT/"results.json").read_bytes())
    e = json.loads((ROOT/"sensitivity.json").read_bytes())
    rows = [r for r in d["scores"] if r["panel"]=="test"]
    assert len(rows)==30
    choices = [("full_Q","A    完整模板  ·  四时刻二阶能量"),
               ("geometry_37_L","B    无密钥几何  ·  第 37 步线性分数"),
               ("code_37_Q","C    编码分量  ·  第 37 步二阶能量"),
               ("code_perpendicular","D    编码分量  ·  四时刻垂直能量")]
    with (style_context("default",palette_name="okabe_ito_on_white") if tools else nullcontext()), mpl.rc_context({
            "font.family":os.environ.get("FIGURE_FONT","Microsoft YaHei"),"axes.unicode_minus":False,
            "axes.titlelocation":"left","pdf.fonttype":42,"svg.fonttype":"path","text.color":INK}):
        fig, axs = plt.subplots(2,2,figsize=(11.3,6.9),layout="constrained")
        fig.get_layout_engine().set(w_pad=.17,h_pad=.14,wspace=.04,hspace=.045)
        for ax, (key, title) in zip(axs.flat,choices):
            low = key.startswith("code")
            cut = e["code"][key]["low"] if low else d["methods"][key]["cut"]
            chart(ax,rows,key,title,cut,low)
        fig.suptitle("原验证器放行的 30 张图     /     A 为主检验，B–D 为探索性比较",
                     fontsize=14,fontweight="bold",color=INK)
        if os.environ.get("FIGURE_PREVIEW"):
            fig.savefig(os.environ["FIGURE_PREVIEW"],dpi=120,facecolor="white")
        if tools:
            export_figure(fig,ROOT/"scores_plot",formats=["png"],dpi=300,bbox_inches=None,
                          provenance={"inputs":["results.json","sensitivity.json"],
                            "unit":"8 source-key pairs, 28 normal and 2 Reprompt observations",
                            "scope":"all baseline passes, before windowing"},overwrite=True,write_manifest=True)
        else:
            fig.savefig(ROOT/"scores_plot.png",dpi=300,facecolor="white")
        plt.close(fig)


if __name__=="__main__":
    main()

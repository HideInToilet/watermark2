"""Exploratory manuscript figure. Inputs are saved scores, with no model calls."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from scipy.spatial import ConvexHull

from freeze import HERE,check,digest
from geometry_analysis import analyze
from two_state import CUTOFF

STYLE = {"clean":("Original","o","#0072B2"),"jpeg25":("JPEG 25","s","#0072B2"),
         "erasing25":("Erasing 25%","^","#0072B2"),"s150":("Imprint","X","#D55E00")}


def main(skill):
    sys.path[:0] = [str(skill/"scripts"),str(skill/"assets")]
    from figure_export import export_figure
    from style_presets import style_context
    data = json.loads((HERE/"geometry8.json").read_bytes())
    result = analyze(data)
    check(result==json.loads((HERE/"geometry_summary.json").read_bytes()),"Summary changed")
    panel = [r for r in data["rows"] if r["base"]]
    points = np.asarray([[r["blind"][k] for k in ("gcos","lspd","two_state")] for r in panel])
    genuine = np.array([r["condition"]!="s150" for r in panel])
    xy = points[genuine,:2]
    hull = xy[ConvexHull(xy).vertices]
    with style_context("default",palette_name="okabe_ito_on_white"),mpl.rc_context({
            "font.family":"DejaVu Sans","font.size":8,"axes.titlesize":9,"axes.labelsize":8,
            "xtick.labelsize":7,"ytick.labelsize":7,"axes.spines.top":False,"axes.spines.right":False,
            "axes.grid":False,"pdf.fonttype":42,"axes.linewidth":.65,"text.color":"#142436"}):
        fig,(full,zoom,score) = plt.subplots(1,3,figsize=(180/25.4,76/25.4),
                                     width_ratios=(1,1,1.22),layout="constrained")
        for ax in (full,zoom,score):
            ax.set_axisbelow(True)
            ax.grid(axis="y",color="#e1e6ea",lw=.5)
            ax.tick_params(length=2.5,pad=2.5)
        for ax in (full,zoom):
            ax.fill(*hull.T,color="#E1EFF7",ec="#0072B2",lw=.8,zorder=1)
            ax.set_xlabel("Global cosine")
        full.set(xlim=(.37,.93),ylim=(0,22),ylabel="Local SPD distance",xticks=[.4,.5,.6,.7,.8,.9],yticks=[0,5,10,15,20])
        full.set_title("a   Endpoint geometry",loc="left",fontweight="bold")
        zoom.set_title("b   Detail of panel a",loc="left",fontweight="bold")
        zoom.set(xlim=(.54,.92),ylim=(1.4,4.5),xticks=[.6,.7,.8,.9],yticks=[1.5,2,2.5,3,3.5,4])
        full.add_patch(Rectangle((.54,1.4),.38,3.1,fill=False,edgecolor="#24394A",lw=.8,ls="--"))
        score.set_title("c   Two-state score",loc="left",fontweight="bold")
        score.set(ylim=(-11,56),xlim=(-.5,3.5),xticks=range(4),xticklabels=["Original","JPEG","Erasing","Imprint"])
        score.axhline(CUTOFF,ls="--",lw=.9,c="#253443")
        score.text(.02,CUTOFF-1.2,f"Cutoff {CUTOFF:.3f}",transform=score.get_yaxis_transform(),va="top",fontsize=7)
        handles = []
        for j,(c,(label,marker,color)) in enumerate(STYLE.items()):
            ix = [n for n,r in enumerate(panel) if r["condition"]==c]
            props = dict(marker=marker,s=28 if c=="s150" else 20,edgecolors="white",lw=.45,
                         facecolors=color,zorder=4 if c=="s150" else 3)
            handles.append(full.scatter(*points[ix,:2].T,label=f"{label} ({len(ix)})",**props))
            zoom.scatter(*points[ix,:2].T,**props)
            score.scatter([j+.12*(panel[n]["index"]-3) for n in ix],points[ix,2],**props)
        fig.legend(handles=handles,loc="outside lower center",ncols=4,frameon=False,fontsize=7.5,
                   handletextpad=.3,columnspacing=1.5)
        provenance = dict(source="geometry8.json",sha=digest(HERE/"geometry8.json"),code=digest(Path(__file__)),
            sample="8 paired prompts and keys, first 8 screening units, 32 inversions",
            filter="22 baseline acceptances with blind templates. 10 other decisions omitted.",
            encoding="Raw observations. Blue polygon is the genuine convex hull. Panel c offsets by index.",
            destination="Research draft, 180 mm, no venue specified")
        export_figure(fig,"geometry_comparison",formats=["pdf","png"],dpi=600,bbox_inches=None,
                      overwrite=True,provenance=provenance,write_manifest=True)
        manifest = Path("geometry_comparison.export.json")
        report = json.loads(manifest.read_bytes())
        for output in report["outputs"]:
            output["path"] = Path(output["path"]).name
            output["sha256"] = digest(Path(output["path"]))
        manifest.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
        fig.savefig("geometry_preview.png",dpi=170,facecolor="white")
        plt.close(fig)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("skill",type=Path)
    main(p.parse_args().skill)

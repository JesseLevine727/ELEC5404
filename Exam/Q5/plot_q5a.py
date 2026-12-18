"""Illustrative sampling for Q5(a). Run with python3 plot_q5a.py."""
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

out = Path(__file__).resolve().parent
for font in Path("/usr/share/fonts/truetype/lato").glob("*.ttf"):
    font_manager.fontManager.addfont(str(font))
mpl.rcParams.update({"font.family": "Lato", "font.size": 11, "mathtext.fontset": "stix",
                     "pdf.fonttype": 42, "axes.unicode_minus": True})
navy, teal, blue, grey = "#142D40", "#006E64", "#005E9E", "#63798A"

def grid(g, d):
    return np.array([(x, y) for y in d for x in g])

uniform = grid(np.arange(-5, 1), np.linspace(0, 6, 5))
nonuniform = grid([-5, -3.5, -2, -1, -.5, 0], [0, .5, 1.5, 3, 6])
star = np.array([[-2.5, 3], [-5, 3], [0, 3], [-2.5, 0], [-2.5, 6]])
random = np.random.default_rng(5453).uniform([-5, 0], [0, 6], (30, 2))
examples = [
    ("Uniform sampling", "Use equal steps along each axis.", uniform),
    ("Non-uniform sampling", "Use smaller steps near zero on both axes.", nonuniform),
    ("Star distribution", "Vary one voltage at a time from the center.", star),
    ("Random distribution", "Choose each voltage pair at random.", random),
]
fig = plt.figure(figsize=(8.5, 9.35))
fig.text(.055,.951,"ELEC 5404     /     QUESTION 5(a)",fontsize=10.5,color=teal,weight="bold")
fig.text(.055,.894,"Sampling the FET input voltages",fontsize=22,color=navy,weight="heavy")
fig.text(.055,.847,r"Each dot is a pair $(V_g,V_d)$ at which the drain current $I_d$ is measured or simulated.",color=navy,fontsize=12.3)
fig.add_artist(Line2D([.055,.945],[.816,.816],color="#B7C8D4",lw=.9))
for i, (title, desc, points) in enumerate(examples):
    left = .055 + (i%2)*.473
    top = .764 - (i//2)*.375
    fig.text(left,top,str(i+1),fontsize=14,weight="heavy",color=teal)
    fig.text(left+.032,top,title,fontsize=14,weight="bold",color=navy)
    fig.text(left,top-.033,desc,fontsize=10.55,color=navy)
    ax = fig.add_axes([left+.066,top-.281,.338,.215])
    ax.set_xlim(-5,0)
    ax.set_ylim(0,6)
    if i<2:
        xt,yt = np.unique(points[:,0]),np.unique(points[:,1])
    else:
        xt,yt = [-5,-2.5,0],[0,3,6]
    def labels(seq):
        return [f"{t:g}".replace("-", "−") for t in seq]
    ax.set_xticks(xt,labels(xt))
    ax.set_yticks(yt,labels(yt))
    ax.tick_params(length=3.5,width=.8,color=grey,pad=5,labelsize=9.5,labelcolor=navy)
    for edge in ax.spines.values():
        edge.set_color(grey)
        edge.set_linewidth(.82)
    ax.set_xlabel(r"$V_g$ (V)",color=navy,fontsize=12,labelpad=3)
    ax.set_ylabel(r"$V_d$ (V)",color=navy,fontsize=12,labelpad=3)
    if i==2:
        ax.plot([-5,0],[3,3],lw=1.1,ls=(0,(3,3)),color="#8EABBF")
        ax.plot([-2.5,-2.5],[0,6],lw=1.1,ls=(0,(3,3)),color="#8EABBF")
        ax.annotate("("+labels([-2.5])[0]+", 3)",(-2.5,3),xytext=(8,8),textcoords="offset points",
                    fontsize=10,weight="bold",color=navy)
    ax.scatter(*points.T,s=39 if i==2 else 27,linewidths=0,color=blue,clip_on=False,zorder=5)
    assert np.all((points>=[-5,0]) & (points<=[0,6]))
    assert len(np.unique(points, axis=0)) == len(points)
    print(title, len(points))
fig.savefig(out/"Q5a.pdf",metadata={"Title":"Question 5(a) - FET sampling methods"})
fig.savefig(out/"Q5a-sampling.png",dpi=210)

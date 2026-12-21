from pathlib import Path
import sys

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FormatStrFormatter
import numpy as np
import pandas as pd
import pymupdf

from verify_local import WORK,E3,PANELS
sys.path.insert(0,str(Path.home()/'tools/nature-figure/scripts'))
from audit_panel_alignment import require_matplotlib_panel_alignment

mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
    'pdf.fonttype':42,'svg.fonttype':'none','font.size':7.5,'axes.labelsize':7.5,'axes.titlesize':8,
    'xtick.labelsize':7,'ytick.labelsize':7,'axes.spines.top':False,'axes.spines.right':False,
    'axes.linewidth':.65,'axes.edgecolor':'#58666E','text.color':'#192C37','axes.labelcolor':'#192C37',
    'xtick.color':'#41525C','ytick.color':'#41525C','legend.frameon':False,'axes.unicode_minus':False})
COLORS = {'A':'#12679C','B':'#B94E20'}
MARKERS = {'A':'o','B':'^'}
NAMES = ['CRLBD · restricted','CRLBD · expanded','CEED','PNSN','BR · fixed grid']
METRICS = ['detection_rate','success_500ms','conditional_hit_500ms','conditional_MAE_s']
HEADS = ['Detection (%)','Success ≤0.5 s (%)','Hit if detected (%)','MAE if detected (s)']
DATA = pd.read_csv(E3/'E3_multithreshold_summary.csv').query('scope=="all"')
BANDS = pd.read_csv(E3/'E3_multithreshold_bootstrap.csv').query('scope=="all" and seed=="mean3"')


def curves(axis,panel,metric,intervals=False):
    points = DATA[DATA.panel==panel].sort_values('tau')
    band = BANDS[(BANDS.panel==panel)&(BANDS.metric==metric)].sort_values('tau')
    assert np.array_equal(band.tau,points.tau)
    factor = 1 if metric.endswith('_s') else 100
    grid = points.tau.to_numpy()
    axis.set_axisbelow(True)
    axis.grid(axis='y',color='#DFE6E9',lw=.45)
    axis.axvline(.3,color='#6C7880',lw=.7,ls=(0,(2,2)),zorder=1)
    if panel=='BR':
        axis.axvspan(.75,.93,facecolor='#ECEFF1',zorder=0)
    for arm in 'AB':
        values = points[arm+'_'+metric].to_numpy()*factor
        color = COLORS[arm]
        if intervals:
            mask = band.valid_draws.to_numpy()>=.95*band.draws.to_numpy()
            axis.fill_between(grid,band[arm+'_lower'].to_numpy()*factor,band[arm+'_upper'].to_numpy()*factor,
                              where=mask,color=color,alpha=.135,linewidth=0,zorder=1)
        axis.plot(grid,values,color=color,marker=MARKERS[arm],ls='-' if arm=='A' else (0,(3,1.4)),
                  lw=1.15 if intervals else 1.0,ms=3.4 if intervals else 2.55,mew=.4,mec='white',zorder=3)
    axis.tick_params(length=2.5,width=.6,pad=2)
    axis.set_xlim(.025,.93)
    axis.xaxis.set_major_locator(FixedLocator([.1,.3,.5,.7,.9] if intervals else [.1,.3,.6,.9]))
    axis.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))


def legend(fig):
    handles = [Line2D([],[],color=COLORS[arm],marker=MARKERS[arm],ms=4,lw=1.3,ls='-' if arm=='A' else '--',label='Training '+arm) for arm in 'AB']
    handles.append(Line2D([],[],color='#6C7880',ls=':',lw=1,label='Reference threshold 0.30'))
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.998),ncol=3,fontsize=8,handlelength=2.3,columnspacing=2.3)


def export(fig,name):
    require_matplotlib_panel_alignment(fig,json_out=WORK/(name+'.alignment.json'),tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
    path = E3/(name+'.pdf')
    fig.savefig(path,format='pdf',dpi=600,metadata={'Title':name,'Creator':'ESIN V2 • frozen PhaseNet'})
    fig.savefig(WORK/(name+'.svg'),format='svg')
    fig.savefig(WORK/(name+'.tiff'),format='tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
    plt.close(fig)
    with pymupdf.open(path) as document:
        assert len(document)==1 and len(document[0].get_text())>100
        document[0].get_pixmap(matrix=pymupdf.Matrix(2,2)).save(WORK/(name+'.png'))


def overview():
    fig,axes = plt.subplots(5,4,figsize=(7.22,8.25))
    fig.subplots_adjust(left=.092,right=.986,top=.895,bottom=.104,hspace=.53,wspace=.33)
    legend(fig)
    for row,panel in enumerate(PANELS):
        for col,metric in enumerate(METRICS):
            axis=axes[row,col]
            curves(axis,panel,metric)
            if col==0:
                axis.set_title(chr(97+row)+'   '+NAMES[row],loc='left',fontweight='bold',pad=5)
            if row==0:
                center = (axis.get_position().x0+axis.get_position().x1)/2
                fig.text(center,.937,HEADS[col],ha='center',va='center',fontweight='bold',fontsize=8)
            if row!=4:
                axis.tick_params(labelbottom=False)
            if col==0 or (col==1 and row<4):
                axis.set(ylim=(-3,103),yticks=[0,50,100])
            elif col==1:
                axis.set(ylim=(-.5,13),yticks=[0,6,12])
            elif col==2:
                if row==4:
                    axis.set(ylim=(-3,73),yticks=[0,35,70])
                else:
                    axis.set(ylim=(79,101),yticks=[80,90,100])
            elif row==4:
                axis.set(ylim=(0,10.5),yticks=[0,5,10])
            else:
                axis.set(ylim=(0,1.1),yticks=[0,.5,1])
    fig.text(.525,.057,'Full-window P probability threshold',ha='center',fontsize=8.5)
    fig.text(.5,.023,'Points show the 14 evaluated thresholds. BR uses separate scales; grey marks sparse detections. Undefined estimates are omitted.',ha='center',fontsize=7)
    export(fig,'Fig_E3_multithreshold_curves')


def brazil():
    fig,axes = plt.subplots(2,2,figsize=(7.18,5.16))
    fig.subplots_adjust(left=.08,right=.98,bottom=.192,top=.84,wspace=.24,hspace=.49)
    legend(fig)
    labels = ['Windows detected (%)','Success within 0.5 s, all windows (%)','Hit within 0.5 s, detected windows (%)','MAE among detections (s)']
    for index,axis in enumerate(axes.flat):
        curves(axis,'BR',METRICS[index],True)
        axis.set_title(chr(97+index)+'   '+labels[index],loc='left',fontweight='bold',fontsize=9,pad=6)
        axis.set_ylim(bottom=-[2,.35,2,.2][index])
        if index in [0,2]:
            axis.set_ylim(top=102)
            axis.set_yticks([0,25,50,75,100])
    fig.text(.53,.113,'Full-window P probability threshold',ha='center',fontsize=8.5)
    fig.text(.5,.064,'Shading shows pointwise 95% intervals from 2,000 paired event × station draws where at least 95% are valid.',ha='center',fontsize=7.5)
    fig.text(.5,.028,'Grey: 4 / 28 detections at 0.80 and 0 / 2 at 0.90 (A / B, summed across seeds). Missing estimates are undefined.',ha='center',fontsize=7.5)
    export(fig,'Fig_E3_BR_detection_precision_tradeoff')


if __name__=='__main__':
    overview()
    brazil()

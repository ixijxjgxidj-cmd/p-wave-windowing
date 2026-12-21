import sys
from pathlib import Path
import json
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import pymupdf as fitz
from analysis_e8 import OUT, PANELS, sha

sys.path.insert(0,str(Path.home()/'.agents/skills/nature-figure/scripts'))
from audit_panel_alignment import require_matplotlib_panel_alignment

INK='#193446'
GRAY='#637884'
BLUE='#007887'
RUST='#B54816'
LABELS=['CRLBD restricted','CRLBD expanded','CEED','PNSN','BR fixed']
MODELS=[('delta_full_orig_s','Full C · original',GRAY,'o',0.27),
        ('delta_full_T4_s','Full C · E8 T4',BLUE,'s',0.09),
        ('delta_no_time_113_s','Without time · EXP-113',GRAY,'^',-0.09),
        ('delta_no_time_T4_s','Without time · E8 T4',RUST,'D',-0.27)]


def main():
    source=OUT/'E8_ablation_bootstrap.csv'
    data=pd.read_csv(source)
    data=data.loc[data.scope.eq('all') & data.level_pct.eq(95) & data.metric.isin([model[0] for model in MODELS]+['H_s'])].copy()
    assert len(data)==25 and data.interval_identified.all()
    data.to_csv(OUT/'figure_source.csv',index=False)
    lookup=data.set_index(['panel','metric'])
    mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':7.5,
        'pdf.fonttype':42,'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,
        'axes.linewidth':.6,'text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,
        'axes.edgecolor':GRAY,'figure.facecolor':'white','axes.facecolor':'white'})
    fig=plt.figure(figsize=(182/25.4,111/25.4),dpi=200)
    grid=fig.add_gridspec(1,2,left=.205,right=.977,top=.798,bottom=.173,width_ratios=[1.65,1],wspace=.16)
    axes=[fig.add_subplot(grid[0,index]) for index in range(2)]
    positions=np.arange(4,-1,-1)
    for index,axis in enumerate(axes):
        axis.set_ylim(-.52,4.52)
        axis.set_yticks(positions,LABELS if index==0 else ['']*5)
        axis.tick_params(axis='y',length=0,pad=7)
        axis.tick_params(axis='x',length=3,pad=3)
        axis.axhspan(1.5,2.5,color='#FDF0E5',zorder=-3)
        for level in np.arange(.5,4,1):
            axis.axhline(level,lw=.45,color='#D6DFE1',zorder=-2)
        axis.axvline(0,lw=.8,color='#8599A2',zorder=0)
        axis.set_title(['a   Training-strategy contrast','b   Time ablation on one T4'][index],loc='left',fontsize=8.7,weight='bold',pad=8,color=INK)
        axis.set_xlabel(['Δ = MAE(B) − MAE(A)  (s)','H = Δ without time − Δ full  (s)'][index],labelpad=5)
    axes[0].get_yticklabels()[2].set_weight('bold')
    axes[0].get_yticklabels()[2].set_color(RUST)
    handles=[]
    for key,label,color,symbol,offset in MODELS:
        rows=lookup.loc[[(panel,key) for panel in PANELS]]
        face='white' if color==GRAY else color
        axes[0].errorbar(rows.estimate,positions+offset,xerr=np.vstack([rows.estimate-rows.lower,rows.upper-rows.estimate]),
                         fmt=symbol,color=color,mfc=face,ms=3.4,mew=.72,elinewidth=.9,capsize=1.5,zorder=3)
        handles.append(Line2D([],[],marker=symbol,ls='none',mfc=face,mec=color,ms=4.4,label=label))
    axes[0].xaxis.set_major_locator(mpl.ticker.MultipleLocator(.5))
    axes[0].margins(x=.06)
    contrasts=lookup.loc[[(panel,'H_s') for panel in PANELS]]
    for panel,pos,row in zip(PANELS,positions,contrasts.itertuples(),strict=True):
        color=RUST if panel=='CEED' else INK
        axes[1].errorbar(row.estimate,pos,xerr=[[row.estimate-row.lower],[row.upper-row.estimate]],fmt='o',
                         ms=4.3,color=color,elinewidth=1.2,mew=.8,capsize=2,zorder=3)
        if panel=='CEED':
            axes[1].text(.97,pos+.21,f'{row.estimate:+.3f} s',ha='right',va='center',color=color,
                         transform=axes[1].get_yaxis_transform(),fontsize=7.4,weight='bold')
    axes[1].xaxis.set_major_locator(mpl.ticker.MultipleLocator(.25))
    axes[1].margins(x=.09)
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.975),frameon=False,ncol=4,
               fontsize=7.1,handlelength=1.1,columnspacing=1.45,handletextpad=.35,borderaxespad=0)
    fig.text(.5,.026,'Points average three seeds. Bars show paired 95% bootstrap intervals conditional on the fitted models.',
             ha='center',fontsize=7,color=GRAY)
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig,axes=axes,panel_ids=['a','b'],json_out=OUT/'figure_alignment.json',strict=True)
    pdf=OUT/'Fig_E8_same_platform_time_ablation.pdf'
    fig.savefig(pdf,metadata={'Title':'Same-platform time-feature ablation across five P-wave picking panels'})
    plt.close(fig)
    with fitz.open(pdf) as document:
        page=document[0]
        assert len(document)==1 and not page.get_images() and len(page.get_drawings())>20
        assert all(label in page.get_text() for label in LABELS)
        assert all(page.rect.contains(fitz.Rect(*block[:4])) for block in page.get_text('blocks'))
        page.get_pixmap(matrix=fitz.Matrix(2.3,2.3),alpha=False).save(OUT/'figure_preview.png')
        info=dict(pdf_sha256=sha(pdf),data_sha256=sha(source),drawings=len(page.get_drawings()),images=len(page.get_images()),all_text_in_bounds=True)
        (OUT/'figure_checks.json').write_text(json.dumps(info,indent=2))


if __name__=='__main__':
    main()

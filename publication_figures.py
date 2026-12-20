"""Create compact publication figures from archived experimental results.
No model training, new predictions, or alteration of activation maps.
Usage: python publication_figures.py --outputs /path/to/paper_outputs --dest figures
"""
import argparse
from pathlib import Path
from io import BytesIO
import fitz
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

parser=argparse.ArgumentParser()
parser.add_argument('--outputs',type=Path,required=True)
parser.add_argument('--dest',type=Path,default=Path('figures'))
args=parser.parse_args()
R=args.outputs; D=args.dest; D.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,'pdf.fonttype':42,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':10.5})
M=['ResNet101 teacher','MobileNetV3-Small baseline','MobileNetV3-Small + ACA','MobileNetV3-Small + KD','MobileNetV3-Small + ACA + KD']
N=['Teacher','Baseline','ACA','KD','ACA + KD']
DIR=['UCI_to_Figshare','Figshare_to_UCI']
T=['UCI → Figshare','Figshare → UCI']
COL=['#1f527c','#7a7a7a','#b3652b','#79599e','#087b6e']
MARK=['s','o','^','D','*']
CL=['Chronic otitis media','Earwax plug','Myringosclerosis','Normal']
S=['COM','EP','MS','N']
def save(fig,name):
    fig.savefig(D/(name+'.pdf'),bbox_inches='tight',pad_inches=.09)
    fig.savefig(D/(name+'.png'),dpi=300,bbox_inches='tight',pad_inches=.09)
    plt.close(fig)

# Complete held-out scores and CIs directly from the consolidated CSV.
con=pd.read_csv(R/'tables/consolidated_bidirectional_results.csv')
fig,ax=plt.subplots(1,2,figsize=(8.6,3.55),sharey=True)
for j,a in enumerate(ax):
    t=con[con.direction==DIR[j]].set_index('model').loc[M]
    y=np.arange(5)
    for offset,k,label,color,marker in [(-.13,'accuracy','Accuracy','#1f527c','o'),(.13,'macro_f1','Macro-F1','#087b6e','s')]:
        val=t[k].to_numpy()*100; lo=t[k+'_ci95_low'].to_numpy()*100; hi=t[k+'_ci95_high'].to_numpy()*100
        a.errorbar(val,y+offset,xerr=[val-lo,hi-val],fmt=marker,color=color,capsize=3,markersize=5.2,label=label,lw=1.45)
    a.set_yticks(y,N);a.set_xlim(80,101);a.xaxis.set_major_locator(MultipleLocator(5))
    a.set_xlabel('Score (%)');a.set_title(f'{T[j]} (n = {t.test_images.iloc[0]:,})',fontweight='bold')
    a.grid(axis='x',alpha=.2)
ax[0].invert_yaxis()
fig.legend(*ax[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,-.03),ncol=2,frameon=False)
fig.tight_layout(rect=[0,.08,1,1]);save(fig,'figure_performance_with_95CI')

# A paired forest plot contrasts the combined student with every comparator.
# Original comparisons are model_a minus model_b; reverse the sign when ACA+KD is model_b.
fig,ax=plt.subplots(1,2,figsize=(8.65,3.45),sharey=True,sharex=True)
for j,(a,fn) in enumerate(zip(ax,['copy_figshare_paired_model_comparisons.csv','copy_uci_paired_model_comparisons.csv'])):
    t=pd.read_csv(R/'tables'/fn)
    rows=[]
    for m in M[:-1]:
        rec=t[((t.model_a==m)&(t.model_b==M[-1]))|((t.model_b==m)&(t.model_a==M[-1]))].iloc[0]
        v,lo,hi=[rec[x]*100 for x in ['macro_f1_difference_a_minus_b','macro_f1_diff_ci95_low','macro_f1_diff_ci95_high']]
        if rec.model_b==M[-1]: v,lo,hi=-v,-hi,-lo
        rows.append([v,lo,hi])
    v,lo,hi=np.array(rows).T
    a.axvline(0,color='#78858c',ls='--',lw=1)
    for i in range(4):
        a.errorbar(v[i],i,xerr=[[v[i]-lo[i]],[hi[i]-v[i]]],fmt='o',color=COL[i],capsize=3,markersize=6,lw=1.6)
        a.annotate(f'{v[i]:+.2f}',(v[i],i),xytext=(0,10),textcoords='offset points',ha='center',fontsize=9,color=COL[i])
    a.set_yticks(range(4),[f'vs {n}' for n in N[:-1]])
    a.set_xlim(-8,15.5);a.set_ylim(-.55,3.55);a.set_xticks([-5,0,5,10,15]);a.set_title(T[j],fontweight='bold');a.set_xlabel('Macro-F1 difference (pp)')
    a.grid(axis='x',alpha=.18)
ax[0].invert_yaxis()
fig.tight_layout();save(fig,'figure_paired_macro_f1_compact')

# Exact row-normalized values from integer verified confusion counts.
cf=pd.read_csv(R/'tables/external_confusion_matrix_counts.csv')
fig,ax=plt.subplots(2,5,figsize=(10,4.3))
for j in range(2):
    for k,a in enumerate(ax[j]):
        df=cf[(cf.direction==DIR[j])&(cf.model==M[k])]
        ct=df.pivot(index='true_class',columns='predicted_class',values='count').loc[CL,CL].to_numpy()
        vals=ct/ct.sum(1,keepdims=True)
        a.imshow(vals,cmap='Blues',vmin=0,vmax=1,interpolation='nearest')
        for rr in range(4):
            for cc in range(4):
                a.text(cc,rr,f'{vals[rr,cc]:.2f}',ha='center',va='center',color='white' if vals[rr,cc]>.55 else '#192c43',fontsize=10.2)
        a.set_xticks(range(4),S,fontsize=10)
        a.set_yticks(range(4),S if k==0 else ['']*4,fontsize=10)
        a.tick_params(length=0,pad=3)
        if j==0: a.set_title(N[k],fontsize=12.2,fontweight='semibold',pad=9)
        for side in a.spines.values():side.set_visible(False)
fig.text(.022,.69,T[0],rotation=90,va='center',ha='center',fontsize=12,fontweight='semibold')
fig.text(.022,.275,T[1],rotation=90,va='center',ha='center',fontsize=12,fontweight='semibold')
fig.text(.065,.49,'True class',rotation=90,va='center',ha='center',fontsize=10)
fig.text(.54,.035,'Predicted class',ha='center',fontsize=11)
fig.subplots_adjust(left=.13,right=.99,top=.90,bottom=.12,wspace=.13,hspace=.23)
save(fig,'figure_confusion_matrices_compact')

# Comparable marker layout without overlapping model labels.
fig,ax=plt.subplots(1,2,figsize=(8.6,3.55),sharey=True,sharex=True)
for j,a in enumerate(ax):
    t=con[con.direction==DIR[j]].set_index('model').loc[M]
    for i,row in enumerate(t.itertuples()):
        a.scatter(row.milliseconds_per_image,row.accuracy*100,marker=MARK[i],s=105 if i==4 else 60,color=COL[i],label=N[i],zorder=3)
    a.set_title(T[j],fontweight='bold');a.set_xlabel('Evaluation time (ms/image)')
    a.set_xlim(2.4,8.35);a.set_ylim(82,100);a.grid(alpha=.2)
ax[0].set_ylabel('Accuracy (%)')
fig.legend(*ax[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,-.07),ncol=5,frameon=False)
fig.tight_layout(rect=[0,.06,1,1]);save(fig,'figure_accuracy_vs_latency')

# Original/crop/mask macro-F1: identical vertical scale and all five models, including failures.
border=pd.read_csv(R/'border_robustness/border_robustness_metrics.csv')
conditions=['original','center_crop_10pct','border_mask_10pct']
fig,ax=plt.subplots(1,2,figsize=(8.6,4.05),sharey=True)
for j,a in enumerate(ax):
    t=border[border.direction==DIR[j]].pivot(index='model',columns='condition',values='macro_f1').loc[M,conditions]*100
    for i,k in enumerate(M):
        a.plot(range(3),t.loc[k],color=COL[i],marker=MARK[i],lw=2.7 if i==4 else 1.5,markersize=8 if i==4 else 5,label=N[i],zorder=5 if i==4 else 3,alpha=1 if i==4 else .85)
    if j==1:
        for k,dx,dy in [(M[-1],9,8),(M[2],9,-9)]:
            x=2;y=t.loc[k,conditions[2]];a.annotate(f'{y:.1f}%',(x,y),xytext=(dx,dy),textcoords='offset points',ha='left',fontsize=9.5,color=COL[M.index(k)],fontweight='bold')
    a.set_title(T[j],fontweight='bold');a.set_xticks(range(3),['Original','Crop','Mask']);a.set_xlim(-.13,2.36 if j==1 else 2.2);a.set_ylim(0,103);a.grid(axis='y',alpha=.22)
    a.yaxis.set_major_locator(MultipleLocator(20))
ax[0].set_ylabel('Macro-F1 (%)')
fig.legend(*ax[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,-.04),ncol=5,frameon=False)
fig.tight_layout(rect=[0,.07,1,1]);save(fig,'figure_border_robustness_compact')

# Original matched maps without recomputation, cropped from the notebook-exported PNG.
# The PDF gives exact panel coordinates; the PNG retains the saved overlay colors.
# Replace duplicated headings by a readable grid, obtaining labels/confidence from the audit CSV.
audit=pd.read_csv(R/'figures_final/matched_gradcam_prediction_audit.csv')
cases=['all_models_correct','student_gain_over_baseline','student_misclassified']
case_labels=['All models\ncorrect','Student correct;\nbaseline wrong','Student\nmisclassified']
for j,direction in enumerate(DIR):
    name='matched_gradcam_'+direction.lower()
    if not all((R/'figures_final'/(name+ext)).is_file() for ext in ('.pdf','.png')):
        print(f'SKIP: original {name} image exports not supplied; numeric plots are unaffected.')
        continue
    with fitz.open(R/'figures_final'/(name+'.pdf')) as doc:
        pg=doc[0]
        refs=[]
        for item in pg.get_images(full=True):
            rect=pg.get_image_rects(item[0])[0]
            refs.append((rect.y0,rect.x0,item[0],rect))
        # Each row differs in y by less than 2 pt; sort groups by y, then x.
        refs=sorted(refs)
        refs=[t for r in range(3) for t in sorted(refs[4*r:4*r+4],key=lambda q:q[1])]
        assert len(refs)==12
        original=Image.open(R/'figures_final'/(name+'.png')).convert('RGB')
        sx=original.width/pg.rect.width; sy=original.height/pg.rect.height
        images=[original.crop((round(rect.x0*sx)+2,round(rect.y0*sy)+2,round(rect.x1*sx)-2,round(rect.y1*sy)-2)) for _,_,_,rect in refs]
    fig=plt.figure(figsize=(8.5,6.25))
    gs=fig.add_gridspec(3,5,width_ratios=[.99,1,1,1,1],left=.015,right=.99,bottom=.035,top=.91,wspace=.075,hspace=.26)
    for r,case in enumerate(cases):
        v=audit[(audit.direction==direction)&(audit.case_type==case)].set_index('model').loc[[M[0],M[1],M[-1]]]
        assert v.prediction_matches.all() and v.true_label.nunique()==1
        true=v.true_label.iloc[0]
        a=fig.add_subplot(gs[r,0]);a.axis('off')
        a.text(.04,.58,case_labels[r],weight='bold',fontsize=11,ha='left',va='center',transform=a.transAxes)
        a.text(.04,.22,'True: '+S[CL.index(true)],color='#304651',fontsize=11,ha='left',va='center',transform=a.transAxes)
        for k in range(4):
            a=fig.add_subplot(gs[r,k+1]);a.imshow(images[4*r+k],interpolation='antialiased');a.axis('off')
            if r==0:a.set_title(['Input','Teacher','Baseline','ACA + KD'][k],fontsize=12,fontweight='bold',pad=6)
            if k:
                row=v.iloc[k-1];pred=S[CL.index(row.reconstructed_prediction)]
                status='Correct' if row.true_label==row.reconstructed_prediction else 'Error'
                a.text(.5,-.035,f'{pred} · {row.confidence:.3f} ({status})',transform=a.transAxes,fontsize=9.4,
                       ha='center',va='top',color='#235c51' if status=='Correct' else '#a34432')
    save(fig,name+'_compact')
print('Finished figure generation from supplied outputs.')

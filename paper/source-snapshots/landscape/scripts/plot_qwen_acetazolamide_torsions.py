#!/usr/bin/env python3
"""Apply the existing AZM angle definitions and category colors to manuscript Qwen."""
from pathlib import Path
import csv,json,pickle,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from rdkit import Chem,rdBase
from analyze_torsional_landscapes import mapped,angles

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/results/torsional_landscapes';FIG=ROOT/'docs/figures/torsional_landscapes'
LAND=ROOT/'apps/landscape/build/real_diversity_data.json'
PAPER=ROOT/'casf-benchmark-paper/jcim-overleaf'
SOURCE=Path('/mnt/weka/mbedrosian/pharma_generation_analysis/v2_1p7b_coordtoken_step41054/gen_results/qwen_1p7b_v2_coordtoken_step41054_plinder/generation_results.pickle')
MODEL='qwen_1p7b_v2_coordtoken_step41054';KEY='qwen_v2_c17'
QS=[[6,7,8,9],[1,3,4,5],[0,1,3,4]]
NAMES=['Ring–sulfonyl C–S','Ring-adjacent N–C','Amide C(=O)–N']
COLORS=['#0072B2','#A0A0A0','#D55E00','#009E73']


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(fig,name):
 for ext in ['png','pdf','svg']:fig.savefig(FIG/(name+'.'+ext),dpi=300,bbox_inches='tight',pad_inches=.1)
 plt.close(fig)


def main():
 page=next(m for m in json.loads(LAND.read_text())['molecules']if m['name']=='Acetazolamide')
 template=Chem.MolFromSmiles(page['smiles']);raw=pickle.load(SOURCE.open('rb'))[page['smiles']]
 mols=[mapped(m,template,QS)for m in raw]
 aa=np.column_stack([angles(mols,q)for q in QS]);ix=[i for i,s in enumerate(page['pts']['s'])if page['sources'][s]==KEY]
 xy=np.column_stack([[page['dedup']['pts'][c][i]for i in ix]for c in ['x','y']])
 assert len(xy)==len(aa)==page['counts_by_source'][KEY]==1000 and np.isfinite(aa).all()and np.isfinite(xy).all()
 entry=next(e for e in json.loads((PAPER/'plinder22-data/entries.json').read_text())if e['method']==MODEL and e['smiles']==page['smiles'])
 nearest=np.load(PAPER/'plinder22-data/nearest-distances.npz');g=nearest[entry['key']+'_generated'];r=nearest[entry['key']+'_reference']
 assert len(g)==len(aa)and len(r)==page['dedup']['n_ref']
 pageg=np.asarray(page['dedup']['nn_ref'][KEY]);pager=np.asarray(page['nn_gen'][KEY])[page['dedup']['ref_idx']]
 assert np.max(abs(g-pageg))<.001 and np.max(abs(r-pager))<.001
 assert np.corrcoef(g,pageg)[0,1]>.99999
 generated_cutoff_disagreements=int(np.count_nonzero((g<=.75)!=(pageg<=.75)))
 reference_cutoff_disagreements=int(np.count_nonzero((r<=.75)!=(pager<=.75)))
 fam=2*(abs(aa[:,1])>=90)+(abs(aa[:,2])>=90)
 np.savez_compressed(DATA/'AZM_qwen_three_angle_diagnostic.npz',xy=xy,sulfonyl_CS_deg=aa[:,0],ring_CN_deg=aa[:,1],amide_CN_deg=aa[:,2],orientation_group=fam,nearest_reference_rmsd_A=g)
 with (DATA/'AZM_qwen_three_angle_records.csv').open('w',newline='')as f:
  w=csv.writer(f);w.writerow(['source_index','sulfonyl_CS_deg','ring_CN_deg','amide_CN_deg','orientation_group','nearest_reference_rmsd_A'])
  w.writerows((i,*values,int(fam[i]),float(g[i]))for i,values in enumerate(aa))
 counts=[int(sum(fam==i))for i in range(4)]
 old={k:np.load(DATA/('AZM_'+k+'_three_angle_diagnostic.npz'))for k in ['nextmol','torsional']}
 ref=np.load(DATA/'figure_arrays.npz')['AZM_reference_xy']
 points=np.concatenate([xy,ref,*[v['xy']for v in old.values()]])
 lo=points.min(0);hi=points.max(0);center=(hi+lo)/2;half=max(hi-lo)*.55
 lims=[(center[i]-half,center[i]+half)for i in range(2)]
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'svg.fonttype':'none'})
 norm=Normalize(-180,180);cmap=plt.get_cmap('twilight_shifted')
 def axes(ax):
  ax.set(xlim=lims[0],ylim=lims[1],xlabel='MDS 1 (Å)',ylabel='MDS 2 (Å)');ax.set_aspect('equal');ax.spines[['top','right']].set_visible(False)
 fig,axs=plt.subplots(1,3,figsize=(10,4.2));fig.subplots_adjust(left=.06,right=.99,bottom=.28,top=.79,wspace=.35)
 for j,(ax,title)in enumerate(zip(axs,NAMES)):
  axes(ax);ax.scatter(*xy.T,c=aa[:,j],cmap=cmap,norm=norm,s=9,linewidths=0,alpha=.85,rasterized=True)
  ax.scatter(*ref.T,s=12,facecolor='white',edgecolor='#222222',linewidths=.65,zorder=5)
  ax.set_title(title,fontsize=10)
 fig.suptitle('Acetazolamide · Qwen 1.7B FSQ · 1,000 conformers',fontsize=13,fontweight='bold',y=.96)
 cax=fig.add_axes([.35,.13,.42,.025]);cb=fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=cax,orientation='horizontal',ticks=[-180,-90,0,90,180]);cb.set_label('Dihedral angle (°); cyclic color scale')
 fig.text(.06,.005,'Same points and shared pooled MDS frame in all panels. Open circles: 81 experimental references.',fontsize=8,color='#444444')
 save(fig,'AZM_qwen_three_angle_coloring')
 # Same cyclic primary-angle figure as the initial two-generator landscape.
 fig,ax=plt.subplots(figsize=(4.8,4.6));fig.subplots_adjust(left=.16,right=.97,bottom=.24,top=.84)
 axes(ax);ax.scatter(*xy.T,c=aa[:,0],cmap=cmap,norm=norm,s=10,linewidths=0,alpha=.85,rasterized=True);ax.scatter(*ref.T,s=15,facecolor='white',edgecolor='#222222',linewidths=.7,zorder=5)
 ax.set_title('Acetazolamide · Qwen 1.7B FSQ\nRing–sulfonyl C–S dihedral',fontsize=11)
 cax=fig.add_axes([.22,.11,.65,.025]);cb=fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=cax,orientation='horizontal',ticks=[-180,-90,0,90,180]);cb.set_label('Dihedral angle (°)')
 save(fig,'AZM_qwen_sulfonyl_angle_coloring')
 # Category comparison uses the exact same definition and colors as the prior
 # NExT-Mol/TD diagnostic; broad half-circle categories are explicit.
 datasets=[('NExT-Mol DMT-L',old['nextmol']['xy'],old['nextmol']['orientation_group']),('Torsional Diffusion',old['torsional']['xy'],old['torsional']['orientation_group']),('Qwen 1.7B FSQ',xy,fam)]
 fig,axs=plt.subplots(1,3,figsize=(10.5,4.3));fig.subplots_adjust(left=.055,right=.995,bottom=.33,top=.83,wspace=.3)
 for ax,(label,positions,families)in zip(axs,datasets):
  axes(ax)
  for i,color in enumerate(COLORS):ax.scatter(*positions[families==i].T,s=8,color=color,alpha=.8,linewidths=0,rasterized=True)
  ax.set_title(label,fontsize=11)
 handles=[]
 for i,color in enumerate(COLORS):
  ring='180°-side'if i//2 else'0°-side';amide='180°-side'if i%2 else'0°-side'
  handles.append(Line2D([],[],marker='o',ls='',color=color,label=f'Ring N–C: {ring}; amide C–N: {amide}',markersize=5))
 fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.10),ncol=2,frameon=False,fontsize=8)
 fig.text(.5,.035,'0°-side: |angle| < 90°; 180°-side: |angle| ≥ 90°. Colors identify angular categories, not biological states.',ha='center',fontsize=8,color='#444444')
 fig.suptitle('Acetazolamide · the same torsion-orientation categories across three generators',fontsize=12,fontweight='bold',y=.96)
 save(fig,'AZM_three_generator_orientation_comparison')
 summary=dict(model=MODEL,landscape_source=KEY,n=1000,n_references=len(r),cov_r_at075=float((r<=.75).mean()),cov_p_at075=float((g<=.75).mean()),
  orientation_counts=[dict(group=i,ring_CN_side=180 if i//2 else 0,amide_CN_side=180 if i%2 else 0,n=counts[i])for i in range(4)],
  max_generated_distance_difference_A=float(np.max(abs(g-pageg))),max_reference_distance_difference_A=float(np.max(abs(r-pager))),
  quartets_symmetry_unambiguous=True,
  cutoff_classifications_match=(generated_cutoff_disagreements==0 and reference_cutoff_disagreements==0),
  generated_cutoff_disagreements=generated_cutoff_disagreements,reference_cutoff_disagreements=reference_cutoff_disagreements,
  distance_note='Page distances are rounded to 0.001 A and differ slightly from canonical recomputation. The disagreement counts are recorded separately. Figures encode torsions, not recovery classifications; no recovery metric is drawn.',
  quartets=dict(zip(NAMES,QS)),
  exact_angle_definition='Ordered atom quartets on original canonical SMILES template, after RemoveHs and graph mapping',
  color_scale='twilight_shifted, -180 to 180 degrees, identical to the initial torsion-colored landscapes',
  category_rule='0-side iff abs(angle)<90 degrees; 180-side otherwise; independent of the continuous color scale',
  frame='Existing pooled landmark MDS dedup frame, no refitting; all three-method panels share limits',
  rdkit=rdBase.rdkitVersion,input_hashes={str(p):sha(p)for p in [SOURCE,LAND,PAPER/'plinder22-data/entries.json',PAPER/'plinder22-data/nearest-distances.npz',Path(__file__),*[DATA/('AZM_'+k+'_three_angle_diagnostic.npz')for k in old]]})
 (DATA/'AZM_qwen_torsion_provenance.json').write_text(json.dumps(summary,indent=2)+'\n')
 print(json.dumps({k:v for k,v in summary.items()if k in ['model','n','cov_r_at075','cov_p_at075','orientation_counts','max_generated_distance_difference_A']},indent=2))
if __name__=='__main__':main()

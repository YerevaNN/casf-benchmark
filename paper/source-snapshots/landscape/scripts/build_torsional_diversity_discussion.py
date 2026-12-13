#!/usr/bin/env python3
"""Assemble a traceable Discussion figure; does not edit manuscript files."""
from pathlib import Path
import csv,hashlib,io,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize,to_rgb
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from PIL import Image
from rdkit import Chem,rdBase
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
from analyze_torsional_landscapes import mapped,angles,REFS
from casf_benchmark.analysis.plinder_panel import load_reference_sdf_dir

ROOT=Path(__file__).resolve().parents[1]
INPUT=ROOT/'data/results/torsional_landscapes'
AUDIT=ROOT/'data/results/rotatable_bond_audit'
OUT=ROOT/'data/results/torsional_diversity_discussion'
FIG=ROOT/'docs/figures/torsional_diversity_discussion'
PAPER=ROOT/'casf-benchmark-paper/jcim-overleaf'
LAND=ROOT/'apps/landscape/build/real_diversity_data.json'
QS=[[6,7,8,9],[1,3,4,5],[0,1,3,4]]
COLORS=['#0072B2','#A0A0A0','#D55E00','#009E73']
METHODS=[('nextmol','NExT-Mol DMT-L','nextmol_dmt_l_druglike','#399BBB'),('torsional','Torsional Diffusion','torsional_diffusion_druglike','#AA589B'),('qwen','Qwen 1.7B FSQ','qwen_1p7b_v2_coordtoken_step41054','#0072B2')]

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def wrap(a):return (np.asarray(a)+180)%360-180

def main():
 OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
 page=next(m for m in json.loads(LAND.read_text())['molecules']if m['name']=='Acetazolamide')
 template=Chem.MolFromSmiles(page['smiles'])
 rawrefs=load_reference_sdf_dir(REFS)[page['smiles']]['confs']
 assert [m.GetIntProp('reference_index')for m in rawrefs]==page['dedup']['ref_idx']
 references=[mapped(m,template,QS)for m in rawrefs]
 rr=np.column_stack([angles(references,q)for q in QS]);ref_fam=2*(abs(rr[:,1])>=90)+(abs(rr[:,2])>=90)
 assert len(rr)==81
 entries=json.loads((PAPER/'plinder22-data/entries.json').read_text());gold=np.load(PAPER/'plinder22-data/nearest-distances.npz')
 data={};summary={};family_rows=[];saved={};inputs=[LAND,PAPER/'plinder22-data/entries.json',PAPER/'plinder22-data/nearest-distances.npz',REFS/'AZM.sdf',AUDIT/'molecule_counts.csv',Path(__file__)]
 refix=[i for i,v in enumerate(page['pts']['s'])if page['sources'][v]=='gt'];refix=[refix[i]for i in page['dedup']['ref_idx']]
 refxy=np.array([[page['dedup']['pts'][c][i]for c in ['x','y']]for i in refix])
 for key,label,canonical,hue in METHODS:
  f=INPUT/('AZM_'+key+'_three_angle_diagnostic.npz');a=np.load(f);inputs.append(f)
  xy=a['xy'];cs=a['sulfonyl_CS_deg'];ring=a['ring_CN_deg'];amide=a['amide_CN_deg'];fam=a['orientation_group']
  assert len(xy)==len(cs)==len(ring)==len(amide)==len(fam)==1000
  assert np.array_equal(fam,2*(abs(ring)>=90)+(abs(amide)>=90))
  page_key={'nextmol':'nextmol','torsional':'torsional','qwen':'qwen_v2_c17'}[key]
  ix=[i for i,v in enumerate(page['pts']['s'])if page['sources'][v]==page_key]
  expected=np.array([[page['dedup']['pts'][c][i]for c in ['x','y']]for i in ix]);assert np.array_equal(xy,expected)
  e=next(e for e in entries if e['method']==canonical and e['smiles']==page['smiles']);r=gold[e['key']+'_reference'];g=gold[e['key']+'_generated'];assert len(r)==81 and len(g)==1000
  counts=[int(sum(fam==i))for i in range(4)]
  recovered=[int(sum((ref_fam==i)&(r<=.75)))for i in range(4)]
  summary[key]=dict(label=label,n=1000,orientation_counts=counts,reference_recovered_by_family=recovered,cov_r=float(np.mean(r<=.75)),cov_p=float(np.mean(g<=.75)))
  data[key]=dict(xy=xy,cs=cs,ring=ring,amide=amide,fam=fam,r=r,g=g)
  for i in range(4):family_rows.append(dict(method=label,orientation_group=i,n_samples=counts[i],n_references=int(sum(ref_fam==i)),recovered_references=recovered[i]))
  for name,arr in [('xy',xy),('cs',cs),('ring',ring),('amide',amide),('fam',fam),('reference_minima',r),('generated_minima',g)]:saved[key+'_'+name]=arr
 for i in range(4):family_rows.append(dict(method='Experimental references',orientation_group=i,n_samples=int(sum(ref_fam==i)),n_references=int(sum(ref_fam==i)),recovered_references=''))
 sel=(abs(wrap(data['nextmol']['ring']-180))<=5)&(abs(wrap(data['nextmol']['amide']))<=5)
 assert int(sum(sel))==430
 fixed=dict(method='NExT-Mol DMT-L',selection='abs(wrap(ring_CN-180))<=5 and abs(wrap(amide_CN))<=5 degrees',n=int(sum(sel)),source_indices=np.flatnonzero(sel).tolist(),
    ring_CN_max_deviation_deg=float(max(abs(wrap(data['nextmol']['ring'][sel]-180)))),
    amide_CN_max_deviation_deg=float(max(abs(wrap(data['nextmol']['amide'][sel])))),
    sulfonyl_angle_min_deg=float(min(data['nextmol']['cs'][sel])),sulfonyl_angle_max_deg=float(max(data['nextmol']['cs'][sel])),
    note='Selected original samples; other angles constrained by selection windows, not fixed by intervention. Other coordinates may differ.')
 sorted_cs=np.sort(data['nextmol']['cs'][sel]%360)
 largest_gap=float(np.diff(np.r_[sorted_cs,sorted_cs[0]+360]).max())
 fixed['sulfonyl_largest_circular_gap_deg']=largest_gap
 fixed['sulfonyl_minimum_covering_arc_deg']=360-largest_gap
 fixed['sulfonyl_30degree_bin_counts']=np.histogram(data['nextmol']['cs'][sel],bins=np.arange(-180,181,30))[0].tolist()
 reference_counts=[int(sum(ref_fam==i))for i in range(4)]
 assert summary['nextmol']['reference_recovered_by_family']==[0,4,2,71]
 counts=list(csv.DictReader((AUDIT/'molecule_counts.csv').open()));strict=np.array([int(r['rdkit_strict'])for r in counts]);broad=np.array([int(r['broader_candidate_bonds'])for r in counts]);assert len(counts)==22 and np.all(broad>=strict)
 count_summary=dict(n=22,n_increased=int(sum(broad>strict)),n_unchanged=int(sum(broad==strict)),strict_mean=float(strict.mean()),broader_mean=float(broad.mean()),strict_median=float(np.median(strict)),broader_median=float(np.median(broad)),additional_total=int(sum(broad-strict)))
 with (OUT/'family_counts_and_recovery.csv').open('w',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(family_rows[0]));w.writeheader();w.writerows(family_rows)
 saved.update(reference_xy=refxy,reference_angles=rr,reference_families=ref_fam,selected_nextmol_indices=np.flatnonzero(sel),strict_counts=strict,broader_counts=broad)
 np.savez_compressed(OUT/'figure_arrays.npz',**saved)
 sensitivity=[]
 for boundary in [75,90,105]:
  ref_groups=2*(abs(rr[:,1])>=boundary)+(abs(rr[:,2])>=boundary)
  for key,label,_,_ in METHODS:
   v=data[key];groups=2*(abs(v['ring'])>=boundary)+(abs(v['amide'])>=boundary)
   sensitivity.append(dict(boundary_deg=boundary,method=label,generated_grey_count=int(sum(groups==1)),
      reference_grey_count=int(sum(ref_groups==1)),missed_references_in_grey=int(sum((ref_groups==1)&(v['r']>.75))),total_missed_references=int(sum(v['r']>.75))))
 with (OUT/'angular_boundary_sensitivity.csv').open('w',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(sensitivity[0]));w.writeheader();w.writerows(sensitivity)
 evidence=dict(methods=summary,experimental_orientation_counts=reference_counts,restricted_window=fixed,bond_count_audit=count_summary,angular_boundary_sensitivity=sensitivity)
 (OUT/'evidence.json').write_text(json.dumps(evidence,indent=2)+'\n')
 # Figure coordinates remain exactly those used in the previous landscapes.
 points=np.concatenate([refxy,*[v['xy']for v in data.values()]]);lo=points.min(0);hi=points.max(0);center=(hi+lo)/2;half=max(hi-lo)*.55;limits=[(center[i]-half,center[i]+half)for i in range(2)]
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':9,'axes.labelsize':7.5,'xtick.labelsize':7,'ytick.labelsize':7,'pdf.fonttype':42,'svg.fonttype':'none'})
 fig=plt.figure(figsize=(8.4,10.3))
 fig.text(.035,.994,'Torsional diversity beyond the strict rotatable-bond count',fontsize=13,fontweight='bold',va='top')
 # A: the three chemical bonds, distinguished from counted rotors.
 ax=fig.add_axes([.055,.75,.40,.18]);ax.axis('off');ax.set_title('Acetazolamide: two counted rotatable bonds',loc='left',fontsize=9,fontweight='bold')
 mol=Chem.Mol(template);rdDepictor.Compute2DCoords(mol);d=rdMolDraw2D.MolDraw2DCairo(1400,650);op=d.drawOptions();op.fixedFontSize=35;op.bondLineWidth=2.5;op.highlightBondWidthMultiplier=4
 bs=[mol.GetBondBetweenAtoms(*p).GetIdx()for p in [(7,8),(3,4),(1,3)]]
 col={b:tuple(.6+.4*v for v in to_rgb('#0072B2'if i<2 else'#D55E00'))for i,b in enumerate(bs)}
 d.DrawMolecule(mol,highlightAtoms=[],highlightBonds=bs,highlightBondColors=col);d.FinishDrawing()
 pic=ax.inset_axes([0,.28,1,.68]);pic.imshow(Image.open(io.BytesIO(d.GetDrawingText())));pic.axis('off')
 for i,p in enumerate([(7,8),(3,4),(1,3)]):
  a,b=[d.GetDrawCoords(j)for j in p];pic.annotate(str(i+1),((a.x+b.x)/2,(a.y+b.y)/2),xytext=(0,8),textcoords='offset points',ha='center',fontsize=8,fontweight='bold',bbox=dict(boxstyle='circle,pad=.15',fc='white',ec='#0072B2'if i<2 else'#D55E00',lw=.8))
 for y,text,color in [(.23,'1  Ring–sulfonyl C–S: counted','#0072B2'),(.13,'2  Ring-adjacent N–C: counted','#0072B2'),(.03,'3  Amide C(=O)–N: excluded from strict count','#D55E00')]:ax.text(0,y,text,transform=ax.transAxes,fontsize=7.5,color=color)
 # B: within-family variation, with explicitly narrow—not exactly fixed—angles.
 ax=fig.add_axes([.60,.75,.33,.17]);v=data['nextmol'];ax.scatter(*v['xy'][~sel].T,s=4,c='#E3E3E3',linewidths=0,rasterized=True)
 norm=Normalize(-180,180);cmap=plt.get_cmap('twilight_shifted');ax.scatter(*v['xy'][sel].T,c=v['cs'][sel],cmap=cmap,norm=norm,s=7,linewidths=0,rasterized=True)
 ax.set(xlim=limits[0],ylim=limits[1],xlabel='',ylabel='MDS 2 (Å)');ax.set_aspect('equal');ax.spines[['top','right']].set_visible(False)
 ax.set_title('Variation within one NExT-Mol family',fontsize=9,fontweight='bold',pad=18)
 ax.text(.5,1.02,'430 samples; ring N–C 180° ± 5°, amide C–N 0° ± 5°',transform=ax.transAxes,ha='center',fontsize=6.5)
 cax=fig.add_axes([.60,.711,.33,.010]);cb=fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=cax,orientation='horizontal',ticks=[-180,0,180]);cb.set_label('Bond 1: C–S dihedral (°)',fontsize=7,labelpad=1);cb.ax.tick_params(labelsize=6,pad=1,length=2)
 # C–E: category maps retain the original pooled frame and share all limits.
 for j,(key,label,canonical,hue)in enumerate(METHODS):
  ax=fig.add_axes([.075+.325*j,.425,.235,.225]);v=data[key]
  for i,color in enumerate(COLORS):ax.scatter(*v['xy'][v['fam']==i].T,s=4.5,c=color,alpha=.85,linewidths=0,rasterized=True)
  ax.scatter(*refxy.T,s=8,facecolor='white',edgecolor='#222222',linewidths=.45,zorder=5)
  ax.set(xlim=limits[0],ylim=limits[1],xlabel='MDS 1 (Å)',ylabel='MDS 2 (Å)');ax.set_aspect('equal');ax.spines[['top','right']].set_visible(False)
  ax.set_title(label,color=hue,fontsize=9,fontweight='bold',pad=20)
  z=summary[key];ax.text(.5,1.02,f"COV-R {100*z['cov_r']:.1f}% · COV-P {100*z['cov_p']:.1f}%",transform=ax.transAxes,ha='center',fontsize=6.5)
 handles=[]
 for i,color in enumerate(COLORS):
  ring='180°-side'if i//2 else'0°-side';amide='180°-side'if i%2 else'0°-side'
  handles.append(Line2D([],[],marker='o',ls='',c=color,markersize=4,label=f'Bond 2: {ring}; bond 3: {amide}'))
 fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.52,.347),ncol=2,frameon=False,fontsize=7)
 fig.text(.52,.332,'Angular categories: 0°-side means |angle| < 90°; 180°-side means |angle| ≥ 90°.',ha='center',fontsize=6.8,color='#444444')
 # F: all-panel structural descriptor sensitivity.
 ax=fig.add_axes([.075,.09,.39,.185]);x=np.arange(15);bins=np.arange(-.5,15.5,1);s,_=np.histogram(strict,bins);b,_=np.histogram(broad,bins)
 ax.bar(x-.19,s,width=.38,color='#66717F',label='Strict');ax.bar(x+.19,b,width=.38,color='#BEC6CF',label='Broader / NonStrict')
 ax.set(xlabel='Bond count',ylabel='Molecules',xlim=(.35,14.7),ylim=(0,7),xticks=[1,2,3,4,5,6,7,8,11,13,14]);ax.yaxis.set_major_locator(MaxNLocator(integer=True));ax.spines[['top','right']].set_visible(False)
 ax.set_title('Descriptor sensitivity across 22 molecules',loc='left',fontsize=9,fontweight='bold',pad=16);ax.legend(frameon=False,fontsize=6.5,ncol=2,loc='upper right')
 ax.text(.5,-.29,'Broader count increases for 10/22 molecules; median stays 5.',transform=ax.transAxes,ha='center',fontsize=6.8)
 # G: within-example allocations versus the observed reference collection.
 ax=fig.add_axes([.66,.09,.30,.185]);names=['References (81)','NExT-Mol (1,000)','Torsional Diff. (1,000)','Qwen (1,000)'];pop=np.array([reference_counts,*[summary[k]['orientation_counts']for k,_,_,_ in METHODS]])
 fractions=pop/pop.sum(1)[:,None]*100;left=np.zeros(4)
 for i,color in enumerate(COLORS):ax.barh(np.arange(4),fractions[:,i],left=left,color=color,height=.55);left+=fractions[:,i]
 ax.set(yticks=np.arange(4),yticklabels=names,xlim=(0,100),xticks=[0,25,50,75,100],xlabel='Share of each saved collection (%)');ax.invert_yaxis();ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0,labelsize=6.7)
 ax.set_title('Orientation-family allocation',loc='left',fontsize=9,fontweight='bold',pad=16)
 ax.text(.5,-.29,'Grey family: 4/8 references missed by NExT-Mol.',transform=ax.transAxes,ha='center',fontsize=6.8)
 for letter,x,y in [('A',.025,.948),('B',.54,.948),('C',.025,.675),('D',.35,.675),('E',.675,.675),('F',.025,.299),('G',.54,.299)]:fig.text(x,y,letter,fontsize=11,fontweight='bold')
 for ext in ['png','pdf','svg']:fig.savefig(FIG/('torsional_diversity_discussion.'+ext),dpi=330,bbox_inches='tight',pad_inches=.08)
 plt.close(fig)
 manifest=dict(rdkit=rdBase.rdkitVersion,inputs={str(p):sha(p)for p in inputs},definitions=dict(bonds={'1':QS[0],'2':QS[1],'3':QS[2]},angular_category='0-side iff abs(angle)<90; 180-side otherwise',
     broader_bond_count='Non-ring single bonds with endpoint heavy-atom degrees >1; agrees with NonStrict on the 22 molecules.'),
     caveats=['Other two angles are approximately constrained by selection, not fixed by intervention.','Other coordinates can differ among selected conformers.',
              'Category populations are counts of supplied samples or deduplicated observations, not thermodynamic populations.',
              'Family recovery association is post hoc and specific to acetazolamide; no architecture-level mechanism is established.',
              'The broad count does not measure observed angular variability across all 22 molecules.',
              'Canonical metrics use unrounded distances; the Qwen landscape has one rounded-distance cutoff disagreement documented in AZM_qwen_torsion_provenance.json. No rounded distances are used here.'])
 (OUT/'provenance.json').write_text(json.dumps(manifest,indent=2)+'\n')
 print(json.dumps(dict(restricted_window={k:v for k,v in fixed.items()if k!='source_indices'},experimental_orientation_counts=reference_counts,bond_count_audit=count_summary),indent=2))
if __name__=='__main__':main()

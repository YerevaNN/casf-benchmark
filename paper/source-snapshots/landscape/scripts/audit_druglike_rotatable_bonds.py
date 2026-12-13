#!/usr/bin/env python3
"""Compare explicitly defined structural bond counts on the canonical PLINDER-22 panel.

This is a topology audit, not a measurement of sampled angular variability.
No manuscript files or existing descriptors are modified.
"""
from pathlib import Path
import csv,json,hashlib,io,math
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from rdkit import Chem,rdBase
from rdkit.Chem import rdMolDescriptors,rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'casf-benchmark-paper/jcim-overleaf/method-data/plinder22-molecules.csv'
LAND=ROOT/'apps/landscape/build/real_diversity_data.json'
OUT=ROOT/'data/results/rotatable_bond_audit'
FIG=ROOT/'docs/figures/rotatable_bond_audit'
# Exact strict pattern in RDKit Release_2026_03_6, Lipinski.cpp lines 108–113.
STRICT_SOURCE='https://raw.githubusercontent.com/rdkit/rdkit/Release_2026_03_6/Code/GraphMol/Descriptors/Lipinski.cpp'
STRICT_PATTERN=('[!$(*#*)&!D1&!$(C(F)(F)F)&!$(C(Cl)(Cl)Cl)&!$(C(Br)(Br)Br)&!$(C([CH3])([CH3])[CH3])&!$([CH3])&!$([CD3](=[N,O,S])-!@[#7,O,S!D1])&!$([#7,O,S!D1]-!@[CD3]=[N,O,S])&!$([CD3](=[N+])-!@[#7!D1])&!$([#7!D1]-!@[CD3]=[N+])]-,:;!@[!$(*#*)&!D1&!$(C(F)(F)F)&!$(C(Cl)(Cl)Cl)&!$(C(Br)(Br)Br)&!$(C([CH3])([CH3])[CH3])&!$([CH3])]')
BLUE='#0072B2';ORANGE='#D55E00'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def csvwrite(path,rows):
 with path.open('w',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def canonical(m):return Chem.MolToSmiles(m,isomericSmiles=True)

def excluded_reason(m,pair):
 for ci,ni in [pair,pair[::-1]]:
  c=m.GetAtomWithIdx(ci);n=m.GetAtomWithIdx(ni)
  if c.GetAtomicNum()==6 and any(b.GetBondType()==Chem.BondType.DOUBLE and b.GetOtherAtom(c).GetAtomicNum()==8 for b in c.GetBonds()):
   if n.GetAtomicNum()==7:return 'carbonyl C-N (amide/carbamate)'
   if n.GetAtomicNum()==8:return 'carbonyl C-O (carbamate/ester)'
 for i in pair:
  atom=m.GetAtomWithIdx(i)
  if atom.GetAtomicNum()==6 and sum(n.GetAtomicNum()==9 for n in atom.GetNeighbors())==3:return 'bond to CF3 (strict-rule exclusion)'
 return 'other strict-rule exclusion'

def main():
 OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
 source=list(csv.DictReader(SOURCE.open()));land=json.loads(LAND.read_text())['molecules'];assert len(source)==len(land)==22
 lm={canonical(Chem.RemoveHs(Chem.MolFromSmiles(m['smiles']))):m for m in land}
 query=Chem.MolFromSmarts(STRICT_PATTERN);assert query is not None
 rows=[];bonds=[];allmols=[]
 opts=rdMolDescriptors.NumRotatableBondsOptions
 for r in source:
  mol=Chem.RemoveHs(Chem.MolFromSmiles(r['smiles']));assert mol is not None
  page=lm[canonical(mol)];assert page['ccd']==r['ccd']
  strict_pairs={tuple(sorted(p))for p in mol.GetSubstructMatches(query,uniquify=True)}
  broad_pairs={tuple(sorted((b.GetBeginAtomIdx(),b.GetEndAtomIdx())))for b in mol.GetBonds()
      if b.GetBondType()==Chem.BondType.SINGLE and not b.IsInRing()
      and b.GetBeginAtom().GetDegree()>1 and b.GetEndAtom().GetDegree()>1}
  strict=rdMolDescriptors.CalcNumRotatableBonds(mol,opts.Strict)
  nonstrict=rdMolDescriptors.CalcNumRotatableBonds(mol,opts.NonStrict)
  default=rdMolDescriptors.CalcNumRotatableBonds(mol,opts.Default)
  assert len(strict_pairs)==strict and strict_pairs<=broad_pairs
  assert len(broad_pairs)==nonstrict
  assert strict==default==int(r['rotb'])==int(page['card']['rotb'])
  counts=Counter(excluded_reason(mol,p)for p in broad_pairs-strict_pairs)
  record=dict(ccd=r['ccd'],name=r['name'],rdkit_strict=strict,broader_candidate_bonds=len(broad_pairs),
       additional_bonds=len(broad_pairs)-strict,rdkit_nonstrict=nonstrict,rdkit_default=default,
       archived_paper_rotb=int(r['rotb']),landscape_card_rotb=int(page['card']['rotb']),
       extra_bond_reasons='; '.join(f'{k}: {v}'for k,v in sorted(counts.items())),smiles=r['smiles'])
  rows.append(record)
  mol_bonds=[]
  for number,pair in enumerate(sorted(broad_pairs),1):
   b=mol.GetBondBetweenAtoms(*pair)
   reason='included by strict RDKit'if pair in strict_pairs else excluded_reason(mol,pair)
   quartet=[min(n.GetIdx()for n in mol.GetAtomWithIdx(pair[0]).GetNeighbors()if n.GetIdx()!=pair[1]),*pair,
            min(n.GetIdx()for n in mol.GetAtomWithIdx(pair[1]).GetNeighbors()if n.GetIdx()!=pair[0])]
   atoms=sorted(set(pair)|{n.GetIdx()for i in pair for n in mol.GetAtomWithIdx(i).GetNeighbors()})
   bond_record=dict(ccd=r['ccd'],name=r['name'],candidate_number=number,bond_index=b.GetIdx(),
      atom_i=pair[0],atom_j=pair[1],element_i=mol.GetAtomWithIdx(pair[0]).GetSymbol(),element_j=mol.GetAtomWithIdx(pair[1]).GetSymbol(),
      counted_strict=pair in strict_pairs,counted_broader=True,reason=reason,
      example_dihedral_quartet='-'.join(map(str,quartet)),
      local_fragment_smiles=Chem.MolFragmentToSmiles(mol,atomsToUse=atoms,canonical=True))
   bonds.append(bond_record);mol_bonds.append(bond_record)
  allmols.append(dict(**record,bonds=mol_bonds))
 csvwrite(OUT/'molecule_counts.csv',rows);csvwrite(OUT/'bond_inventory.csv',bonds)
 (OUT/'molecule_bonds.json').write_text(json.dumps(allmols,indent=2)+'\n')
 changed=[r for r in rows if r['additional_bonds']]
 summary=dict(n_molecules=len(rows),n_with_higher_broad_count=len(changed),n_unchanged=len(rows)-len(changed),
  total_strict=sum(r['rdkit_strict']for r in rows),total_broader=sum(r['broader_candidate_bonds']for r in rows),
  total_additional=sum(r['additional_bonds']for r in rows),
  additional_bond_reasons=dict(Counter(b['reason']for b in bonds if not b['counted_strict'])),
  all_strict_counts_match_archived=True,all_broader_counts_match_rdkit_nonstrict=True,
  all_strict_bond_assignments_match_rdkit_counts=True)
 (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 manifest=dict(rdkit=rdBase.rdkitVersion,source_files={str(p):sha(p)for p in [SOURCE,LAND,Path(__file__)]},
  rdkit_strict_pattern_source=STRICT_SOURCE,rdkit_strict_pattern=STRICT_PATTERN,
  atom_index_rule='zero based, Chem.RemoveHs(Chem.MolFromSmiles(exact archived SMILES)); indices are not invariant to SMILES atom order',
  broader_rule='Single, non-ring bonds on the heavy-atom graph with endpoint degrees greater than one; no amide/ester/CF3 exclusions.',
  scope='Canonical cleaned PLINDER-22 druglike panel; structural counts only; no ring torsions, no terminal-heavy-atom bond rotations, no angular-variability or energy measurement.',
  caveats=['The broader count is not a count of freely rotating or independent degrees of freedom.',
           'Additional candidate bonds may have restricted or symmetry-related rotations.',
           'An example quartet is supplied only to identify a dihedral; its symmetry invariance and sampled variability have not been established.',
           'Agreement with NonStrict is verified on these 22 molecules and is not asserted for every possible graph.'])
 (OUT/'provenance.json').write_text(json.dumps(manifest,indent=2)+'\n')
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'svg.fonttype':'none'})
 fig,ax=plt.subplots(figsize=(8.2,8.4));y=np.arange(len(rows));s=np.array([r['rdkit_strict']for r in rows]);extra=np.array([r['additional_bonds']for r in rows])
 ax.barh(y,s,color=BLUE,height=.65,label='RDKit strict count')
 ax.barh(y,extra,left=s,color=ORANGE,height=.65,label='Additional under broader rule')
 for i,(a,b)in enumerate(zip(s,extra)):ax.text(a+b+.18,i,f'{a} → {a+b}'if b else str(a),va='center',fontsize=9)
 ax.set_yticks(y,[r['name']+' ('+r['ccd']+')'for r in rows]);ax.invert_yaxis();ax.set_xlim(0,max(s+extra)+2)
 ax.set_xlabel('Number of bonds (blue + orange = broader count)');ax.set_xticks(range(0,17,2))
 ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0);ax.set_axisbelow(True);ax.xaxis.grid(True,alpha=.18)
 ax.set_title('Rotatable-bond definitions across the 22 druglike molecules',loc='left',fontsize=12,fontweight='bold',pad=35)
 ax.legend(loc='lower left',bbox_to_anchor=(0,1.005),frameon=False,ncol=2,fontsize=8)
 fig.subplots_adjust(left=.29,right=.98,top=.90,bottom=.14)
 fig.text(.29,.025,'Broader rule: non-ring single bonds with a heavy-atom neighbor on each side.\nIncludes amide and other strict-rule exclusions; does not establish free rotation.',fontsize=8,color='#444444')
 for ext in ['png','pdf','svg']:fig.savefig(FIG/('druglike_rotatable_bond_comparison.'+ext),dpi=300,bbox_inches='tight')
 plt.close(fig)
 # One diagram per molecule, with every broader candidate numbered. The CSV
 # connects each number to explicit atom indices and its descriptor assignment.
 ncols=3;nrows=math.ceil(len(allmols)/ncols);fig,axes=plt.subplots(nrows,ncols,figsize=(12,3.05*nrows))
 for ax,record in zip(axes.flat,allmols):
  m=Chem.RemoveHs(Chem.MolFromSmiles(record['smiles']));rdDepictor.Compute2DCoords(m)
  drawer=rdMolDraw2D.MolDraw2DCairo(1000,650);op=drawer.drawOptions();op.fixedFontSize=25;op.bondLineWidth=2;op.highlightBondWidthMultiplier=4
  hilite=[];colors={}
  for b in record['bonds']:
   bi=b['bond_index'];hilite.append(bi);color=BLUE if b['counted_strict']else ORANGE
   colors[bi]=tuple(.6+.4*c for c in matplotlib.colors.to_rgb(color));m.GetBondWithIdx(bi).SetProp('bondNote',str(b['candidate_number']))
  drawer.DrawMolecule(m,highlightAtoms=[],highlightBonds=hilite,highlightBondColors=colors);drawer.FinishDrawing()
  ax.imshow(Image.open(io.BytesIO(drawer.GetDrawingText())));ax.axis('off')
  ax.set_title(record['name']+' ('+record['ccd']+')\n'+f"Strict {record['rdkit_strict']} · Broader {record['broader_candidate_bonds']}",fontsize=10)
 for ax in list(axes.flat)[len(allmols):]:ax.axis('off')
 fig.suptitle('Bond inventory: blue = counted by strict RDKit; orange = additional candidate\nNumbers identify rows in bond_inventory.csv',fontsize=13,y=.995)
 fig.subplots_adjust(left=.01,right=.99,top=.965,bottom=.01,wspace=.05,hspace=.2)
 for ext in ['pdf','png']:fig.savefig(FIG/('druglike_bond_inventory.'+ext),dpi=190,bbox_inches='tight')
 plt.close(fig)
 print(json.dumps(summary,indent=2))
if __name__=='__main__':main()

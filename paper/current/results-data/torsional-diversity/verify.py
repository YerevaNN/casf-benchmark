#!/usr/bin/env python3
"""Check the figure's measurements against canonical paper data and input hashes."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
HERE=Path(__file__).resolve().parent
PAPER=HERE.parents[1]

def read(name):return json.loads((HERE/name).read_text())
def rows(path):return list(csv.DictReader(path.open()))
def wrap(a):return (np.asarray(a)+180)%360-180

def main():
 c=read('molecule.json');e=read('evidence.json');a=np.load(HERE/'figure_arrays.npz',allow_pickle=False)
 assert all(np.isfinite(a[k]).all()for k in a.files)
 refs=rows(HERE/'reference_identities.csv');canonical_refs=[r for r in rows(PAPER/'plinder22-data/reference-records.csv')if r['ccd']=='AZM']
 assert len(refs)==len(canonical_refs)==81
 for i,(x,y)in enumerate(zip(refs,canonical_refs)):
  assert int(x['cleaned_index'])==i
  assert all(x[k]==y[k]for k in ['reference_index','pdb_id','system_id'])
 template=Chem.MolFromSmiles(c['smiles']);automorphisms=template.GetSubstructMatches(template,uniquify=False,maxMatches=10000)
 assert all(len({tuple(match[i]for i in q)for match in automorphisms})==1 for q in c['ordered_dihedral_quartets'])
 t=a['reference_angles'];rf=2*(abs(t[:,1])>=90)+(abs(t[:,2])>=90)
 assert np.array_equal(rf,a['reference_families'])
 assert [int(sum(rf==i))for i in range(4)]==e['experimental_orientation_counts']==[0,8,2,71]
 entries=json.loads((PAPER/'plinder22-data/entries.json').read_text());gold=np.load(PAPER/'plinder22-data/nearest-distances.npz')
 for key,label,model,_ in c['methods']:
  angles=np.column_stack([a[key+'_'+k]for k in ['cs','ring','amide']]);families=2*(abs(angles[:,1])>=90)+(abs(angles[:,2])>=90)
  assert angles.shape==(1000,3)and a[key+'_xy'].shape==(1000,2)
  assert np.array_equal(families,a[key+'_fam'])
  z=e['methods'][key];assert z['label']==label
  assert z['orientation_counts']==[int(sum(families==i))for i in range(4)]
  entry=next(x for x in entries if x['method']==model and x['smiles']==c['smiles'])
  r=gold[entry['key']+'_reference'];g=gold[entry['key']+'_generated']
  assert np.array_equal(r,a[key+'_reference_minima'])and np.array_equal(g,a[key+'_generated_minima'])
  assert np.mean(r<=.75)==z['cov_r']and np.mean(g<=.75)==z['cov_p']
  assert z['reference_recovered_by_family']==[int(sum((rf==i)&(r<=.75)))for i in range(4)]
  assert np.array_equal(np.flatnonzero(r>.75),[73,74,75,76]if key=='nextmol'else [])
 sel=(abs(wrap(a['nextmol_ring']-180))<=5)&(abs(wrap(a['nextmol_amide']))<=5)
 assert np.array_equal(np.flatnonzero(sel),a['selected_nextmol_indices'])and int(sum(sel))==430
 cs=np.sort(a['nextmol_cs'][sel]%360);arc=360-np.diff(np.r_[cs,cs[0]+360]).max()
 assert np.isclose(arc,e['restricted_window']['sulfonyl_minimum_covering_arc_deg'])and arc>320
 assert np.all(np.histogram(a['nextmol_cs'][sel],bins=np.arange(-180,181,30))[0]>0)
 for z in e['angular_boundary_sensitivity']:
  key=next(k for k,label,_,_ in c['methods']if label==z['method']);cut=z['boundary_deg']
  ref_f=2*(abs(t[:,1])>=cut)+(abs(t[:,2])>=cut)
  gen_f=2*(abs(a[key+'_ring'])>=cut)+(abs(a[key+'_amide'])>=cut)
  assert z['generated_grey_count']==int(sum(gen_f==1))and z['reference_grey_count']==int(sum(ref_f==1))
  assert z['missed_references_in_grey']==int(sum((ref_f==1)&(a[key+'_reference_minima']>.75)))
 count_rows=rows(HERE/'molecule_counts.csv');canon={r['ccd']:r for r in rows(PAPER/'method-data/plinder22-molecules.csv')};bond_rows=rows(HERE/'bond_inventory.csv')
 assert len(count_rows)==len(canon)==22 and len(bond_rows)==116
 pattern=Chem.MolFromSmarts(read('descriptor-source-provenance.json')['rdkit_strict_pattern'])
 for i,z in enumerate(count_rows):
  assert z['smiles']==canon[z['ccd']]['smiles']
  m=Chem.RemoveHs(Chem.MolFromSmiles(z['smiles']));strict_pairs={tuple(sorted(v))for v in m.GetSubstructMatches(pattern,uniquify=True)}
  broad_pairs={tuple(sorted((b.GetBeginAtomIdx(),b.GetEndAtomIdx())))for b in m.GetBonds()if b.GetBondType()==Chem.BondType.SINGLE and not b.IsInRing()and b.GetBeginAtom().GetDegree()>1 and b.GetEndAtom().GetDegree()>1}
  n=rdMolDescriptors.CalcNumRotatableBonds(m,rdMolDescriptors.NumRotatableBondsOptions.Strict)
  assert n==len(strict_pairs)==int(z['rdkit_strict'])==int(canon[z['ccd']]['rotb'])==a['strict_counts'][i]
  assert len(broad_pairs)==rdMolDescriptors.CalcNumRotatableBonds(m,rdMolDescriptors.NumRotatableBondsOptions.NonStrict)==int(z['broader_candidate_bonds'])==a['broader_counts'][i]
  records=[x for x in bond_rows if x['ccd']==z['ccd']]
  assert {tuple(sorted((int(x['atom_i']),int(x['atom_j']))))for x in records}==broad_pairs
  assert {tuple(sorted((int(x['atom_i']),int(x['atom_j']))))for x in records if x['counted_strict']=='True'}==strict_pairs
 assert sum(a['broader_counts']>a['strict_counts'])==10
 assert np.median(a['strict_counts'])==np.median(a['broader_counts'])==5
 manifest=read('rendered-files.json')
 for name,h in manifest['files'].items():assert hashlib.sha256((PAPER/name).read_bytes()).hexdigest()==h
 for name,h in manifest['inputs'].items():assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==h
 print('PASS: reference identities; 3,000 angle records; canonical minima and recovery; narrow windows and circular span; category-boundary checks; all 22 descriptor counts and 116 bond assignments; renderer input and output hashes.')
if __name__=='__main__':main()

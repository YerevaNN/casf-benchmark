#!/usr/bin/env python3
"""Prepare structural interpretation of AZM/DIF landscapes; never edits the paper.

All points are independent saved conformers. The cyclic color scale encodes a
geometric dihedral, not energy, time, or the order in which structures were made.
"""
from __future__ import annotations
import csv, hashlib, json, pickle
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import rdMolTransforms, rdMolAlign
from casf_benchmark.analysis.plinder_panel import load_reference_sdf_dir

ROOT=Path(__file__).resolve().parents[1]
PAPER=ROOT/'casf-benchmark-paper/jcim-overleaf'
OUT=ROOT/'data/results/torsional_landscapes'
FIG=ROOT/'docs/figures/torsional_landscapes'
LAND=ROOT/'apps/landscape/build/real_diversity_data.json'
REFS=Path('/mnt/weka/mbedrosian/data/plinder/cleaned/split_by_molecule_dedup_0.05_anchor_triplet')
OTS=Path('/mnt/weka/mbedrosian/codex_dir/druglike_off_the_shelf/gen_results')
SOURCES={'nextmol':OTS/'nextmol_dmt_l_druglike/generation_results.pickle',
         'torsional':OTS/'torsional_diffusion_druglike/generation_results.pickle'}
LABELS={'nextmol':'NExT-Mol DMT-L','torsional':'Torsional Diffusion'}
CANONICAL={'nextmol':'nextmol_dmt_l_druglike','torsional':'torsional_diffusion_druglike'}
SPECS={'Acetazolamide':{'ccd':'AZM','theta1':[6,7,8,9],'theta2':[1,3,4,5],
            'theta1_name':'heteroaryl–sulfonyl C–S','theta2_name':'amide-to-ring C–N'},
       'Diclofenac':{'ccd':'DIF','theta1':[8,9,10,11],'theta2':[1,3,4,5],
            'theta1_name':'aryl–N','theta2_name':'aryl–CH2'}}
SEED=42


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def wrap(a):return (np.asarray(a)+180)%360-180

def mapped(mol,template,qs):
    m=Chem.RemoveHs(Chem.Mol(mol))
    matches=m.GetSubstructMatches(template,uniquify=False,maxMatches=10000)
    if not matches:raise ValueError('Molecular graph does not match the fixed template')
    if len(matches)>=10000:raise ValueError('Atom-mapping search truncated')
    # Every requested atom tuple must identify the same physical atoms under all
    # valid graph isomorphisms. No arbitrary symmetry phase is silently selected.
    for q in qs:
        if len({tuple(match[i]for i in q)for match in matches})!=1:
            raise ValueError(f'Symmetry-ambiguous dihedral: {q}')
    return Chem.RenumberAtoms(m,matches[0])


def angles(mols,q):
    return np.array([rdMolTransforms.GetDihedralDeg(m.GetConformer(),*q)for m in mols])


def local_agreement(xy,theta,seed):
    _,ix=cKDTree(xy).query(xy,k=9)
    ix=ix[:,1:];a=np.deg2rad(theta)
    observed=float(np.cos(a[:,None]-a[ix]).mean())
    baseline=float(abs(np.exp(1j*a).mean())**2)
    rng=np.random.default_rng(seed);null=[]
    for _ in range(200):
        b=rng.permutation(a);null.append(float(np.cos(b[:,None]-b[ix]).mean()))
    return dict(mean_neighbor_cosine=observed,global_resultant_squared=baseline,
        normalized_agreement=(observed-baseline)/max(1-baseline,1e-12),
        permutation_mean=float(np.mean(null)),permutation_q99=float(np.quantile(null,.99)),
        note='Descriptive check on selected examples; not a population test or a measure of projection stress.')


def choose_representatives(mols,t1,t2,template,q1):
    # Fix a broad secondary-angle family before choosing contrasting primary
    # angles. The original geometries are retained; other coordinates may vary.
    centers=np.arange(-180,180,5)
    counts=[int((abs(wrap(t2-c))<=20).sum())for c in centers]
    mode=float(centers[int(np.argmax(counts))]);eligible=np.flatnonzero(abs(wrap(t2-mode))<=20)
    chosen=[]
    for target in [-120,0,120]:
        available=[i for i in eligible if i not in chosen]
        chosen.append(min(available,key=lambda i:abs(float(wrap(t1[i]-target)))))
    ring=next(r for r in template.GetRingInfo().AtomRings()if q1[1]in r and q1[2]not in r)
    ref=Chem.Mol(mols[chosen[0]]);aligned=[]
    for i in chosen:
        m=Chem.Mol(mols[i]);rdMolAlign.AlignMol(m,ref,atomMap=[(j,j)for j in ring]);aligned.append(m)
    details={'secondary_mode_center_deg':mode,'secondary_window_halfwidth_deg':20,
             'eligible_count':len(eligible),'alignment_atoms':list(ring),
             'conformers':[{'source_index':int(i),'theta1_deg':float(t1[i]),'theta2_deg':float(t2[i]),
                 'coordinates':m.GetConformer().GetPositions().tolist()}for i,m in zip(chosen,aligned)],
             'note':'Independent original samples within one secondary-angle window; not a trajectory or controlled single-bond scan.'}
    return details,aligned


def extract():
    OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
    RDLogger.DisableLog('rdApp.*')
    data=json.loads(LAND.read_text());gen={k:pickle.load(p.open('rb'))for k,p in SOURCES.items()}
    references=load_reference_sdf_dir(REFS)
    entries=json.loads((PAPER/'plinder22-data/entries.json').read_text())
    gold=np.load(PAPER/'plinder22-data/nearest-distances.npz',allow_pickle=False)
    records=[];stats=[];arrays={};identities=[];checks=[];rep_writer=Chem.SDWriter(str(OUT/'representative_conformers.sdf'))
    for ni,(name,spec)in enumerate(SPECS.items()):
        page=next(m for m in data['molecules']if m['name']==name)
        s=page['smiles'];t=Chem.MolFromSmiles(s);qs=[spec['theta1'],spec['theta2']]
        automorphisms=t.GetSubstructMatches(t,uniquify=False,maxMatches=10000)
        assert all(len({tuple(m[i]for i in q)for m in automorphisms})==1 for q in qs)
        refs=[mapped(m,t,qs)for m in references[s]['confs']]
        assert [m.GetIntProp('reference_index')for m in references[s]['confs']]==page['dedup']['ref_idx']
        all_ix={k:[i for i,v in enumerate(page['pts']['s'])if page['sources'][v]==k]for k in ['gt',*SOURCES]}
        ridx=[all_ix['gt'][j]for j in page['dedup']['ref_idx']]
        identities.extend(dict(molecule=name,cleaned_index=i,reference_index=m.GetIntProp('reference_index'),pdb_id=m.GetProp('pdb_id'),system_id=m.GetProp('system_id'))for i,m in enumerate(references[s]['confs']))
        prefix=spec['ccd'];rr=np.column_stack([angles(refs,q)for q in qs]);arrays[prefix+'_reference_torsions']=rr
        arrays[prefix+'_reference_xy']=np.array([[page['dedup']['pts'][a][i]for a in ['x','y']]for i in ridx])
        arrays[prefix+'_reference_gt_xy']=np.array([[page['dedup']['gt_pts'][a][i]for a in ['x','y']]for i in ridx])
        record=dict(name=name,smiles=s,**spec,n_references=len(refs),original_reference_count=page['n_gt'],pooled_landmarks=page['dedup']['n_landmarks'],pooled_sources=page['sources'],template_automorphisms=len(automorphisms),
            symmetry_unambiguous_quartets=True,variance_2d=page['dedup']['variance_2d'],
            gt_variance_2d=page['dedup']['gt_variance_2d'],methods={})
        for mi,key in enumerate(SOURCES):
            mols=[mapped(m,t,qs)for m in gen[key][s]]
            ix=all_ix[key];assert len(ix)==len(mols)==len(page['dedup']['nn_ref'][key])
            aa=np.column_stack([angles(mols,q)for q in qs]);arrays[prefix+'_'+key+'_torsions']=aa
            for frame,field in [('pooled','pts'),('reference','gt_pts')]:
                xy=np.array([[page['dedup'][field][a][i]for a in ['x','y']]for i in ix])
                arrays[prefix+'_'+key+'_'+frame+'_xy']=xy
                for qi in range(2):
                    stats.append(dict(molecule=name,method=LABELS[key],frame=frame,dihedral=qi+1,
                        **local_agreement(xy,aa[:,qi],SEED+100*ni+10*mi+qi)))
            e=next(e for e in entries if e['method']==CANONICAL[key]and e['smiles']==s)
            r=gold[e['key']+'_reference'];g=gold[e['key']+'_generated']
            assert len(r)==len(refs)and len(g)==len(mols)
            page_g=np.asarray(page['dedup']['nn_ref'][key]);page_r=np.asarray(page['nn_gen'][key])[page['dedup']['ref_idx']]
            assert np.isfinite(aa).all() and np.isfinite(r).all() and np.isfinite(g).all()
            assert np.max(abs(page_g-g))<.00052 and np.max(abs(page_r-r))<.00052
            assert np.array_equal(page_g<=.75,g<=.75) and np.array_equal(page_r<=.75,r<=.75)
            summary=page['dedup']['summary'][key]
            assert abs(summary['coverage']-(r<=.75).mean())<.000051
            assert abs(summary['cov_p']-(g<=.75).mean())<.000051
            checks.append(dict(molecule=name,method=LABELS[key],n_generated=len(mols),n_references=len(refs),
                max_page_generated_distance_error_A=float(np.max(abs(page_g-g))),
                max_page_reference_distance_error_A=float(np.max(abs(page_r-r))),
                cutoff_classifications_identical=True,quartets_unambiguous=True))

            arrays[prefix+'_'+key+'_nearest_reference']=g
            arrays[prefix+'_'+key+'_nearest_generated']=r
            for i,(a,b)in enumerate(aa):records.append(dict(molecule=name,method=LABELS[key],source_index=i,theta1_deg=a,theta2_deg=b,nearest_reference_rmsd_A=float(g[i])))
            record['methods'][key]=dict(label=LABELS[key],n_generated=len(mols),cov_r=float((r<=.75).mean()),cov_p=float((g<=.75).mean()))
            if key=='nextmol':
                details,reps=choose_representatives(mols,aa[:,0],aa[:,1],t,qs[0]);record['representatives']=details
                for ri,m in enumerate(reps):
                    m.SetProp('_Name',f'{name}_NExT_Mol_example_{ri+1}')
                    for k,v in details['conformers'][ri].items():
                        if k!='coordinates':m.SetProp(k,str(v))
                    rep_writer.write(m)
        records_ref=[dict(molecule=name,method='Experimental reference',source_index=i,theta1_deg=a,theta2_deg=b,nearest_reference_rmsd_A=0)for i,(a,b)in enumerate(rr)]
        records+=records_ref
        yield record,stats,records,arrays
    rep_writer.close()
    for filename,rows in [('reference_identities.csv',identities),('source_checks.csv',checks)]:
        with (OUT/filename).open('w',newline='')as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)



def main():
    items=list(extract());molecules=[x[0]for x in items];stats,records,arrays=items[-1][1:]
    for filename,rows in [('dihedral_records.csv',records),('neighborhood_checks.csv',stats)]:
        with (OUT/filename).open('w',newline='')as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=[]
    for m in molecules:
        for k,v in m['methods'].items():
            t=arrays[m['ccd']+'_'+k+'_torsions']
            secondary_near_planar=float((np.minimum(abs(t[:,1]),180-abs(t[:,1]))<=20).mean())
            summary.append(dict(molecule=m['name'],ccd=m['ccd'],n_references=m['n_references'],
                original_reference_count=m['original_reference_count'],**v,
                primary_pooled_agreement=next(x['normalized_agreement']for x in stats if x['molecule']==m['name']and x['method']==v['label']and x['frame']=='pooled'and x['dihedral']==1),
                secondary_fraction_within20_of_0_or_180=secondary_near_planar))
    with (OUT/'summary.csv').open('w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    np.savez_compressed(OUT/'figure_arrays.npz',**arrays)
    (OUT/'molecules.json').write_text(json.dumps(molecules,indent=2)+'\n')
    files=[LAND,*SOURCES.values(),PAPER/'plinder22-data/nearest-distances.npz',PAPER/'plinder22-data/entries.json',Path(__file__)]
    ref_files=[REFS/(references_ccd+'.sdf')for references_ccd in ['AZM','DIF']]
    for p in ref_files:assert p.exists()
    manifest=dict(rdkit=rdBase.rdkitVersion,numpy=np.__version__,seed=SEED,
        inputs={str(p):sha(p)for p in files+ref_files},
        scope='Illustrative torsional organization in two molecules and two supplied learned-generator pools; no manuscript edits.',
        caveats=['Selected examples and torsions are exploratory, not a systematic generator comparison.',
                 'Map neighbors use rounded page coordinates. Neighborhood agreement is descriptive, not projection stress.',
                 'Representatives are independent samples, not a trajectory, energy path, or isolated torsion intervention.'])
    (OUT/'provenance.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({m['name']:{k:v for k,v in m['representatives'].items() if k!='conformers'} for m in molecules},indent=2))


if __name__=='__main__':main()

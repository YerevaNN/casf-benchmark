"""Audit the archived PLINDER-23 references without modifying input molecules."""
from pathlib import Path
import argparse
import hashlib
import json
import pickle
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import time

import numpy as np
import pandas as pd
import requests
from rdkit import Chem, rdBase, RDLogger
from rdkit.Chem import rdMolAlign, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

OUT = Path(__file__).resolve().parent
SOURCE = Path('/mnt/weka/hrant/plinder_frequency/2024-06-v2')
PICKLE = Path('/mnt/weka/vtarasov/druglike_smi.pickle')

def canonical(m):
    return Chem.MolToSmiles(Chem.RemoveHs(m), isomericSmiles=True)

def coord_key(m):
    m = Chem.RemoveHs(m)
    return hashlib.sha256(np.round(m.GetConformer().GetPositions(), 3).tobytes()).hexdigest()

def download(pdb):
    path = OUT / 'cache' / f'{pdb}.cif.gz'
    url = f'https://files.rcsb.org/download/{pdb.upper()}.cif.gz'
    if path.exists():
        return {'pdb_id': pdb, 'url': url, 'status': 'cached'}
    error = ''
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=90)
            r.raise_for_status()
            assert r.content[:2] == b'\x1f\x8b'
            path.write_bytes(r.content)
            return {'pdb_id': pdb, 'url': url, 'status': 'downloaded'}
        except Exception as e:
            error = str(e)
            time.sleep(attempt + 1)
    return {'pdb_id': pdb, 'url': url, 'status': 'failed', 'error': error}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--download-only', action='store_true')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    OUT.joinpath('cache').mkdir(exist_ok=True)
    data = pickle.load(PICKLE.open('rb'))
    if args.download_only:
        pdbs = sorted({p for v in data.values() for p in v['pdb_ids']})
        rows = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for future in as_completed([pool.submit(download, p) for p in pdbs]):
                rows.append(future.result())
                if len(rows) % 50 == 0:
                    print('PDB downloads', len(rows), '/', len(pdbs), flush=True)
        pd.DataFrame(rows).to_csv(OUT/'downloads.csv', index=False)
        print(Counter(r['status'] for r in rows), flush=True)
        return
    RDLogger.DisableLog('rdApp.warning')
    manifest = pd.read_csv(SOURCE/'conformers/conformer_manifest.tsv', sep='\t')
    identities = pd.read_csv(OUT.parent/'plinder23_appendix/molecules.csv')
    raw = {}
    by_system = {}
    raw_rows = []
    for path in sorted((SOURCE/'conformers/raw').glob('*/*.sdf')):
        mols = list(Chem.SDMolSupplier(str(path), removeHs=False))
        for rec, mol in enumerate(mols):
            if mol is None:
                raw_rows.append({'path':str(path),'record':rec,'parse_ok':False})
                continue
            raw.setdefault((path.stem.split('__')[0], coord_key(mol)), []).append((path,mol))
            by_system.setdefault('__'.join(path.stem.split('__')[:-1]), []).append((path,mol))
            raw_rows.append({'path':str(path),'record':rec,'parse_ok':True,'smiles':canonical(mol)})
    pd.DataFrame(raw_rows).to_csv(OUT/'raw_sdf_inventory.csv', index=False)
    records, summaries = [], []
    for smiles, v in data.items():
        name = v['names'][0]
        ident = identities.loc[identities.name == name].iloc[0]
        expected = canonical(Chem.MolFromSmiles(smiles))
        mols = [Chem.RemoveHs(Chem.Mol(m)) for m in v['confs']]
        assert len(mols) == len(v['pdb_ids']) == len(v['system_ids'])
        group = []
        for i,(m,pdb,sys) in enumerate(zip(mols,v['pdb_ids'],v['system_ids'])):
            smi = canonical(m)
            xyzmol = Chem.Mol(m)
            Chem.RemoveStereochemistry(xyzmol)
            Chem.AssignStereochemistryFrom3D(xyzmol, replaceExistingTags=True)
            xyzsmi = canonical(xyzmol)
            matches = raw.get((pdb,coord_key(m)), [])
            matches = [(p,r) for p,r in matches if p.stem.startswith(sys+'__')]
            if not matches:
                matches = [(p,r) for p,r in by_system.get(sys,[]) if r.GetNumHeavyAtoms()==m.GetNumHeavyAtoms() and np.allclose(Chem.RemoveHs(r).GetConformer().GetPositions(),m.GetConformer().GetPositions(),atol=1e-4,rtol=0)]
            paths = sorted({str(p) for p,r in matches})
            # Identical coordinates may occur in repeated assemblies; preserve all candidates.
            tails = sorted({Path(p).stem.split('__')[-1] for p in paths})
            row = dict(name=name,ccd=ident.ccd,reference_index=i,pdb_id=pdb,system_id=sys,
                ligand_id=tails[0] if len(tails)==1 else '',raw_match_count=len(paths),
                raw_sdf_paths=';'.join(paths),expected_smiles=expected,actual_smiles=smi,
                coordinate_smiles=xyzsmi,identity_matches=smi==expected,
                coordinate_stereo_matches=xyzsmi==smi,
                inchikey=Chem.MolToInchiKey(m),formal_charge=Chem.GetFormalCharge(m),
                charged_atoms=sum(a.GetFormalCharge()!=0 for a in m.GetAtoms()),
                heavy_atoms=m.GetNumHeavyAtoms(),hydrogen_count=sum(a.GetTotalNumHs() for a in m.GetAtoms()),
                explicit_h_atoms=sum(a.GetAtomicNum()==1 for a in v['confs'][i].GetAtoms()),
                formula=rdMolDescriptors.CalcMolFormula(m),fragments=len(Chem.GetMolFrags(m)),
                finite_coordinates=bool(np.isfinite(m.GetConformer().GetPositions()).all()),
                tautomer_parent=canonical(rdMolStandardize.TautomerEnumerator().Canonicalize(m)),
                raw_smiles=';'.join(sorted({canonical(r) for p,r in matches})),
                stereo_centers=str(Chem.FindMolChiralCenters(m,includeUnassigned=True)),
                coordinate_sha256=coord_key(m))
            group.append(row)
        n=len(mols)
        matrix_path=OUT/'cache'/f'{ident.ccd}_rmsd.npy'
        if matrix_path.exists():
            d=np.load(matrix_path)
            assert d.shape == (n,n)
        else:
            d=np.zeros((n,n))
            for i in range(n):
                for j in range(i):
                    # RDKit automatic mapping, symmetry-corrected heavy atoms, proper rotations only.
                    value=rdMolAlign.GetBestAlignmentTransform(mols[i],mols[j],maxMatches=100000)[0]
                    d[i,j]=d[j,i]=value
            np.save(matrix_path,d)
        tri=d[np.triu_indices(n,1)]
        nearest=d.copy();np.fill_diagonal(nearest,np.inf)
        correct=np.array([r['identity_matches'] and r['coordinate_stereo_matches'] for r in group])
        summary=dict(name=name,ccd=ident.ccd,n_references=n,n_pdbs=len(set(v['pdb_ids'])),
            n_systems=len(set(v['system_ids'])),n_isomeric_smiles=len({r['actual_smiles'] for r in group}),
            identity_mismatches=sum(not r['identity_matches'] for r in group),
            coordinate_stereo_mismatches=sum(not r['coordinate_stereo_matches'] for r in group),
            raw_unmatched=sum(r['raw_match_count']==0 for r in group),
            charges=';'.join(map(str,sorted({r['formal_charge'] for r in group}))),
            pair_rmsd_median=float(np.median(tri)),pair_rmsd_p90=float(np.quantile(tri,.9)),pair_rmsd_max=float(tri.max()),
            nearest_rmsd_median=float(np.median(nearest.min(axis=1))),
            fraction_pairs_below_01=float((tri<.1).mean()),
            fraction_pairs_below_05=float((tri<.5).mean()),
            n_native_ligands=len({(r['pdb_id'],r['ligand_id'].split('.')[-1]) for r in group}),
            largest_pdb_fraction=max(Counter(v['pdb_ids']).values())/n)
        z=linkage(squareform(d,checks=False),method='complete')
        for threshold in [.01,.1,.5,.75,1.,2.]:
            label=f'{threshold:g}'.replace('.','p')
            clusters=fcluster(z,threshold,criterion='distance')
            summary['clusters_'+label]=int(clusters.max())
            for row,c in zip(group,clusters):row['cluster_'+label]=int(c)
        # Identity-filtered clusters are reported separately; wrong stereoisomers must not be merged.
        good=d[np.ix_(correct,correct)]
        summary['identity_clean_n']=int(correct.sum())
        summary['identity_clean_clusters_05']=int(fcluster(linkage(squareform(good,checks=False),method='complete'),.5,criterion='distance').max()) if len(good)>1 else len(good)
        for row,nn in zip(group,nearest.min(axis=1)):row['nearest_rmsd']=float(nn)
        records.extend(group);summaries.append(summary)
        print(name,n,'identity failures',summary['identity_mismatches'],'3D stereo failures',summary['coordinate_stereo_mismatches'],'clusters .5',summary['clusters_0p5'],flush=True)
    refs=pd.DataFrame(records)
    refs.to_csv(OUT/'references.csv',index=False)
    pd.DataFrame(summaries).to_csv(OUT/'ligand_summary.csv',index=False)
    refs[~refs.identity_matches | ~refs.coordinate_stereo_matches].to_csv(OUT/'identity_flags.csv',index=False)
    used={p for paths in refs.raw_sdf_paths for p in paths.split(';') if p}
    pd.DataFrame([r for r in raw_rows if r['path'] not in used]).to_csv(OUT/'raw_not_in_pickle.csv',index=False)
    manifest[manifest.status!='extracted'].to_csv(OUT/'extraction_failures.csv',index=False)
    sources=[PICKLE,SOURCE/'conformers/conformer_manifest.tsv',SOURCE/'conformers/conformer_summary.tsv',SOURCE/'druglike_curated_shortlist.tsv']
    provenance={'rdkit':rdBase.rdkitVersion,'numpy':np.__version__,'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},'rmsd':'RDKit GetBestAlignmentTransform, heavy atoms, maxMatches=100000, no reflection; automatic mappings do not enforce stereo; identity failures separately flagged','clustering':'complete linkage; maximum within-cluster pairwise RMSD <= threshold','pdb_download_date':time.strftime('%Y-%m-%d')}
    (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')

if __name__=='__main__':main()

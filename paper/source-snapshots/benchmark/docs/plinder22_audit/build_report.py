"""Rebuild the exploratory audit for the supplied cleaned PLINDER-22 SDFs.

Source pocket/quality annotations are joined through original reference indices.
Distances and observed energies are recalculated on the supplied coordinates.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import hashlib
import html
import json
import pickle
import shutil
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, leaves_list, fcluster
from scipy.spatial.distance import squareform
from scipy.sparse.csgraph import connected_components
from rdkit import Chem, rdBase, RDLogger
from rdkit.Chem import rdMolAlign
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots

OUT = Path(__file__).resolve().parent
OLD = OUT.parent / 'plinder23_audit'
sys.path.insert(0, str(OLD))
import run_hydrogen_relaxation as hydrogen
import build_energy_analysis as energy_builder
import build_hydrogen_analysis as hydrogen_builder
import pocket_explanations

CONTEXT_NOTES = {
    'Staurosporine': 'Kinase-target diversity is much broader than the ligand-shape diversity of this rigid scaffold. The previously identified 2OIC epimer is excluded from this working set.',
    'Actinonin': 'The source contexts span peptide deformylases and other peptidases across organisms. Hydroxamate protonation and metal coordination remain relevant even after shape deduplication.',
    'Acetazolamide': 'Carbonic anhydrases dominate, with other enzyme contexts also represented. The neutral sulfonamide graph does not establish bound protonation. The unusual deposited 5NEK covalent annotation remains a review flag rather than a general claim about this drug.',
    'Cyclothiazide': 'Closely related glutamate-receptor pockets can still differ through constructs, interface partners and local geometry. Pocket homology does not remove the retained ligand-geometry flags.',
    'Triclosan': 'Conserved ligand shapes recur across reductases from different organisms. Phenol protonation and bound cofactors are absent from the isolated neutral ligand graph.',
    'Trimethoprim': 'DHFR homologs and resistance variants contribute different pocket contexts. Neutral stored structures do not determine the bound protonation state.',
    'Chloramphenicol': 'Source contexts include inactivating enzymes and adhesin-related proteins as well as ribosomal structures. RNA-dominated sites require care when interpreting dominant-protein pocket summaries. Both 2UXP opposite-enantiomer records are excluded.',
    'Imatinib': 'The source set includes different kinases, unrelated proteins and catalytic versus allosteric sites. Similarity of the ligand alone does not establish equivalence of binding sites.',
    'Amprenavir': 'Protease active-site complexes coexist with peripheral binding-site contexts in the source set. These rare contexts can contribute disproportionately to ligand-shape diversity.',
    'S-thalidomide': 'The ligand ensemble is tight even across different cereblon-related source contexts. Numerous remaining observations do not necessarily imply numerous distinct shape challenges.',
    'Indomethacin': 'The source set spans unrelated targets and multiple sites within some proteins. Its neutral carboxylic-acid representation leaves ionization unresolved; pocket-stratified comparisons are more informative than a single pooled mean.',
    'Nicotine': 'Receptor-related proteins are pooled with metabolic-enzyme contexts. The neutral stored graph is not an experimentally established protonation assignment.',
    'IBMX': 'Phosphodiesterase isoforms and constructs dominate the source set. Resolution and construct annotations remain relevant to confidence in individual ligand geometries.',
    'Diclofenac': 'Unrelated proteins and multiple sites on the same protein contribute substantial context diversity. The stored neutral carboxylic acid does not establish its bound charge state.',
    'Colchicine': 'Tubulin predominates in the source set, but unrelated binding contexts also occur. A common ligand identity should not be interpreted as a single pocket.',
    'Dexamethasone': 'Steroid-receptor variants, reconstructed ancestral receptors and other contexts coexist. A distinct construct need not represent a distinct physiological target state.',
    'Fluconazole': 'Different P450 homologs and variants contribute to the source set. Heme/iron coordination is omitted from isolated-ligand energy scoring.',
    'Fosmidomycin': 'Metal-binding phosphonate and hydroxamate chemistry needs explicit consideration. The incomplete 3A06 fragments were already absent from the original evaluated pickle.',
    'Bromosporine': 'This is a bromodomain panel; the original kinase-inhibitor category was misleading. Incomplete raw structures were already excluded before the audited pickle.',
    '4-Hydroxytamoxifen': 'Estrogen-related receptor contexts predominate. Amine protonation is unresolved by the neutral graph; ligand shape deduplication does not resolve pocket or construct differences.',
    'Trichostatin A': 'Multiple deacetylase contexts and constructs coexist. Hydroxamate metal coordination should be considered separately from isolated-ligand energy.',
    'Pleconaril': 'The large capsid assembly-copy redundancy is removed from representative weighting. Cluster lineage retains all original PDB experiments, including the two merged into one shape representative.',
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    return pd.read_csv(path, keep_default_na=False, dtype={'ccd': str})


def geometry_identity(mol):
    copy = Chem.Mol(mol)
    Chem.RemoveStereochemistry(copy)
    Chem.AssignStereochemistryFrom3D(copy, replaceExistingTags=True)
    return Chem.MolToSmiles(copy)


def load_dataset(source):
    old = read_csv(OLD / 'reference_audit.csv').set_index(['name', 'reference_index'])
    meta = read_csv(OLD / 'molecule_summary.csv').set_index('name')
    with Path('/mnt/weka/vtarasov/druglike_smi.pickle').open('rb') as handle:
        original = {v['names'][0]: v for v in pickle.load(handle).values()}
    records, lineage, molecules, errors = [], [], {}, []
    for path in sorted(source.glob('*.sdf')):
        mols = list(Chem.SDMolSupplier(str(path), removeHs=False))
        assert mols and all(m is not None for m in mols), path
        name = mols[0].GetProp('molecule_name')
        expected = meta.loc[name, 'smiles']
        expected = Chem.MolToSmiles(Chem.MolFromSmiles(expected))
        molecules[name] = mols
        seen = set()
        for new_index, mol in enumerate(mols):
            assert mol.GetProp('ccd') == path.stem
            assert mol.GetProp('out_align_mode') == 'anchor_triplet'
            assert all(a.GetAtomicNum() != 1 for a in mol.GetAtoms())
            assert np.isfinite(mol.GetConformer().GetPositions()).all()
            original_index = int(mol.GetProp('reference_index'))
            record = old.loc[(name, original_index)].to_dict()
            assert record['system_id'] == mol.GetProp('system_id')
            assert record['pdb_id'] == mol.GetProp('pdb_id')
            assert Chem.MolToSmiles(mol) == expected
            assert geometry_identity(mol) == expected
            original_mol = original[name]['confs'][original_index]
            error = rdMolAlign.GetBestRMS(Chem.Mol(mol), Chem.Mol(original_mol), maxMatches=100000)
            assert error < .001, (name, original_index, error)
            errors.append(error)
            members = [int(i) for i in mol.GetProp('cluster_members_ref_idx').split(',')]
            assert original_index in members and not (seen & set(members))
            assert len(members) == int(mol.GetProp('cluster_size'))
            seen.update(members)
            record.update(name=name, reference_index=new_index, original_reference_index=original_index,
                          conf_index=int(mol.GetProp('conf_index')), cluster_size=len(members),
                          cluster_members_ref_idx=','.join(map(str, members)), source_sdf=str(path),
                          source_geometry_rmsd=error, actual_smiles=expected,
                          coordinate_smiles=geometry_identity(mol), identity_matches=True,
                          coordinate_stereo_matches=True, formal_charge=Chem.GetFormalCharge(mol))
            records.append(record)
            for member in members:
                prior = old.loc[(name, member)].to_dict()
                lineage.append(dict(name=name, ccd=path.stem, representative_index=new_index,
                                    representative_original_index=original_index, member_original_index=member,
                                    **{k: prior[k] for k in ['pdb_id', 'system_id', 'ligand_asym', 'site_id',
                                                           'dominant_uniprot', 'dominant_description', 'assembly_found']}))
        excluded = {75, 76} if path.stem == 'CLM' else {53} if path.stem == 'STO' else set()
        assert seen == set(range(len(original[name]['confs']))) - excluded
    refs, members = pd.DataFrame(records), pd.DataFrame(lineage)
    assert len(molecules) == 22 and len(refs) == 1067 and len(members) == 2258
    assert 'Bortezomib' not in molecules
    return molecules, refs, members, meta, max(errors)


def distances(molecules, refs):
    matrices, orders, summary = {}, {}, []
    order_rows = []
    for name, mols in molecules.items():
        r = refs[refs.name == name]
        ccd = r.ccd.iloc[0]
        n = len(mols)
        matrix = np.zeros((n, n))
        before = [m.GetConformer().GetPositions().copy() for m in mols]
        for i in range(n):
            for j in range(i):
                # GetBestRMS moves its probe: always give it a fresh molecule.
                value = rdMolAlign.GetBestRMS(Chem.Mol(mols[i]), mols[j], maxMatches=100000,
                                             symmetrizeConjugatedTerminalGroups=True)
                matrix[i, j] = matrix[j, i] = value
        assert all(np.array_equal(x, m.GetConformer().GetPositions()) for x, m in zip(before, mols))
        assert np.isfinite(matrix).all() and (matrix >= 0).all()
        assert np.allclose(matrix, matrix.T) and not matrix.diagonal().any()
        tree = linkage(squareform(matrix, checks=True), method='complete', optimal_ordering=True)
        order = leaves_list(tree)
        assert sorted(order.tolist()) == list(range(n))
        cluster = fcluster(tree, .5, criterion='distance')
        refs.loc[r.index, 'cluster_0p5'] = cluster
        matrices[name], orders[name] = matrix, order
        np.save(OUT / 'matrices' / f'{ccd}_getbestrms.npy', matrix)
        np.save(OUT / 'matrices' / f'{ccd}_getbestrms_sorted.npy', matrix[np.ix_(order, order)])
        for position, index in enumerate(order):
            row = r.iloc[index]
            order_rows.append(dict(name=name, ccd=ccd, sorted_position=position, reference_index=int(index),
                                   original_reference_index=int(row.original_reference_index), conf_index=int(row.conf_index),
                                   pdb_id=row.pdb_id, ligand_asym=row.ligand_asym, site_id=row.site_id))
        tri = matrix[np.triu_indices(n, 1)]
        summary.append(dict(name=name, ccd=ccd, n_references=n, n_pdbs=r.pdb_id.nunique(),
                            n_native_ligands=len(r.drop_duplicates(['pdb_id', 'ligand_asym'])),
                            aligned_rmsd_min=float(tri.min()), pair_rmsd_median=float(np.median(tri)),
                            pair_rmsd_p90=float(np.quantile(tri, .9)), pair_rmsd_max=float(tri.max()),
                            pairs=len(tri), pairs_below_005=int((tri < .05).sum()),
                            clusters_0p5=int(cluster.max()),
                            best_single_reference_coverage_075=float((matrix < .75).mean(axis=1).max())))
        print(name, n, 'GetBestRMS matrix sorted', flush=True)
    pd.DataFrame(order_rows).to_csv(OUT / 'matrix_order.csv', index=False)
    return matrices, orders, pd.DataFrame(summary)


def pockets(refs):
    original = read_csv(OLD / 'pocket_pairs.csv.gz')
    kept_pairs, summaries = [], []
    refs['legacy_pocket_cluster'] = refs.pocket_cluster
    refs['pocket_cluster'] = np.nan
    for name, r in refs.groupby('name', sort=False):
        valid = r[r.assembly_found.eq(True) & r.dominant_description.ne('')]
        ids = list(dict.fromkeys(valid.site_id))
        lookup = {v: i for i, v in enumerate(ids)}
        p = original[(original.name == name) & original.site_a.isin(ids) & original.site_b.isin(ids)].copy()
        graphs = {k: np.eye(len(ids), dtype=bool) for k in ['broad', 'strict']}
        for row in p.itertuples():
            a, b = lookup[row.site_a], lookup[row.site_b]
            graphs['broad'][a, b] = graphs['broad'][b, a] = row.homologous and row.pocket_jaccard_6 >= .5
            graphs['strict'][a, b] = graphs['strict'][b, a] = row.sequence_identity >= .8 and row.alignment_coverage >= .7 and row.pocket_jaccard_6 >= .5
        counts = {}
        for kind, graph in graphs.items():
            count, labels = connected_components(graph, directed=False)
            counts[kind] = int(count)
            if kind == 'strict':
                assignments = {v: int(labels[i])+1 for v, i in lookup.items()}
                refs.loc[r.index, 'pocket_cluster'] = r.site_id.map(assignments)
        p = p.drop(columns='ligand_rmsd')  # old representative distances do not describe the new representatives
        kept_pairs.append(p)
        summaries.append(dict(name=name, broad_pocket_families=counts['broad'], pocket_clusters_j50=counts['strict'],
                              n_dominant_accession_sets=r.loc[r.dominant_uniprot.ne(''), 'dominant_uniprot'].nunique(),
                              n_dominant_sequences=r.loc[r.dominant_sequence_sha256.ne(''), 'dominant_sequence_sha256'].nunique(),
                              homologous_pocket_ca_rmsd_median=pd.to_numeric(p.loc[p.homologous.eq(True) & p.same_pdb.eq(False), 'pocket_ca_rmsd'], errors='coerce').median()))
    result = pd.concat(kept_pairs, ignore_index=True)
    result.to_csv(OUT / 'pocket_pairs.csv.gz', index=False)
    return result, pd.DataFrame(summaries)


def score_observed(job):
    name, ccd, binaries = job
    RDLogger.DisableLog('rdApp.warning')
    raw, relaxed = [], []
    for index, binary in enumerate(binaries):
        mol = Chem.Mol(binary)
        _, result = hydrogen.relax(mol)
        assert result['status'] == 'converged', (name, index, result)
        assert result['max_heavy_coordinate_change'] == 0
        energy = result['matched_unrelaxed_energy']
        base = dict(name=name, ccd=ccd, pool='observed', conformer_index=index)
        raw.append(dict(**base, energy=energy, status='evaluated', max_heavy_coordinate_change=0))
        relaxed.append(dict(**base, legacy_energy=energy, is_single_selected=False,
                            coordinate_rounding_energy_difference=0, **result))
    print(name, 'observed energies refreshed', flush=True)
    return raw, relaxed


def energies(molecules, summary, fingerprint, workers):
    energy = OUT / 'energy'
    dest = energy / 'hydrogen_relaxation'
    for folder in [energy, dest]:
        folder.mkdir(exist_ok=True)
    cache = energy / 'observed_cache.json'
    cached = json.loads(cache.read_text()) if cache.exists() else {}
    if cached.get('fingerprint') != fingerprint:
        jobs = [(name, summary.loc[summary.name == name, 'ccd'].iloc[0],
                 [m.ToBinary(Chem.PropertyPickleOptions.AllProps | Chem.PropertyPickleOptions.CoordsAsDouble) for m in mols])
                for name, mols in molecules.items()]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(score_observed, jobs))
        cached = dict(fingerprint=fingerprint, raw=[r for a, _ in results for r in a],
                      relaxed=[r for _, b in results for r in b])
        cache.write_text(json.dumps(cached) + '\n')
    generated = pd.read_csv(OLD / 'energy/per_conformer.csv.gz')
    generated = generated[generated.name.isin(molecules) & generated.pool.ne('observed')]
    hgen = pd.read_csv(OLD / 'energy/hydrogen_relaxation/per_conformer.csv.gz')
    hgen = hgen[hgen.name.isin(molecules) & hgen.pool.ne('observed')]
    assert len(generated) == len(hgen) == 44000
    pd.concat([pd.DataFrame(cached['raw']), generated], ignore_index=True).to_csv(energy / 'per_conformer.csv.gz', index=False)
    pd.concat([pd.DataFrame(cached['relaxed']), hgen], ignore_index=True).to_csv(dest / 'per_conformer.csv.gz', index=False)
    manifest = [m for m in json.loads((OLD / 'energy/generation_manifest.json').read_text()) if m['name'] in molecules]
    (energy / 'generation_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    energy_builder.OUT, energy_builder.ENERGY = OUT, energy
    hydrogen_builder.OUT, hydrogen_builder.ENERGY, hydrogen_builder.DEST = OUT, energy, dest
    es, obs, gen, _ = energy_builder.prepare()
    energy_builder.interactive(es, obs, embed_plotlyjs=False)
    hs, hdata = hydrogen_builder.prepare()
    hydrogen_builder.explorer(hs, hdata, embed_plotlyjs=False)
    return es, hs, hdata


def matrix_explorer(summary, refs, pairs, matrices, orders):
    fig = make_subplots(rows=1, cols=2, subplot_titles=['Sorted GetBestRMS (Å)', 'Pocket overlap · identical row order'], horizontal_spacing=.15)
    buttons = []
    for k, row in enumerate(summary.itertuples()):
        r = refs[refs.name == row.name].iloc[orders[row.name]]
        order = orders[row.name]
        d = matrices[row.name][np.ix_(order, order)]
        n = len(r)
        pp = pairs[pairs.name == row.name]
        lookup = {(p.site_a, p.site_b): float(p.pocket_jaccard_6) if p.homologous else 0. for p in pp.itertuples()}
        overlap = np.full((n, n), np.nan)
        sites = r.site_id.tolist()
        valid = (r.assembly_found.eq(True) & r.pocket_cluster.notna()).tolist()
        for i in range(n):
            for j in range(n):
                if valid[i] and valid[j]:
                    overlap[i, j] = 1 if sites[i] == sites[j] else lookup.get((sites[i], sites[j]), lookup.get((sites[j], sites[i]), np.nan))
        labels = [f'{z.ccd} conf {z.conf_index} · {z.pdb_id.upper()}/{z.ligand_asym} · original {z.original_reference_index}' for z in r.itertuples()]
        fig.add_trace(go.Heatmap(z=d.tolist(), x=labels, y=labels, zmin=0, zmax=max(.5, row.pair_rmsd_max),
                                colorscale='Viridis', visible=k == 0, colorbar=dict(x=.43, title='Å', len=.8),
                                hovertemplate='%{x}<br>%{y}<br>GetBestRMS %{z:.4f} Å<extra></extra>'), row=1, col=1)
        fig.add_trace(go.Heatmap(z=overlap.tolist(), x=labels, y=labels, zmin=0, zmax=1,
                                colorscale='Blues', visible=k == 0, colorbar=dict(x=1.02, title='Jaccard', len=.8),
                                hovertemplate='%{x}<br>%{y}<br>Pocket overlap %{z:.3f}<extra></extra>'), row=1, col=2)
        buttons.append(dict(label=row.name, method='update', args=[{'visible': [i//2 == k for i in range(2*len(summary))]},
                            {'title.text': f'{row.name} · {n} cleaned conformers · complete-linkage optimal leaf ordering'}]))
    fig.update_layout(template='plotly_white', height=720, title=dict(text=buttons[0]['args'][1]['title.text'],x=.02,y=.99,yanchor='top'),
                      margin=dict(l=35, r=65, t=145, b=65), updatemenus=[dict(buttons=buttons, x=0, y=1.18, xanchor='left')])
    fig.update_xaxes(showticklabels=False, title='Sorted conformer')
    fig.update_yaxes(showticklabels=False, autorange='reversed', title='Sorted conformer')
    options = dict(include_plotlyjs=True, div_id='plinder22-rmsd', config={'responsive': True, 'displaylogo': False})
    fig.write_html(OUT / 'pocket_shape_explorer.html', **options)
    (OUT / 'matrix_embed.html').write_text(fig.to_html(full_html=False, **options))


def figures(summary, matrices, orders, hs):
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 9, 'svg.fonttype': 'none'})
    folder = OUT / 'figures'
    y = np.arange(len(summary))
    fig, axes = plt.subplots(1, 3, figsize=(16, 9), sharey=True)
    axes[0].barh(y-.2, summary.original_records, height=.4, label='Original records', color='#a6b9c4')
    axes[0].barh(y+.2, summary.n_references, height=.4, label='Cleaned representatives', color='#176b92')
    axes[0].set_xscale('log'); axes[0].set_xlabel('Count (log scale)'); axes[0].legend(fontsize=8)
    axes[0].set_yticks(y, summary.name); axes[0].invert_yaxis()
    axes[1].scatter(summary.pair_rmsd_median, y, color='#176b92', label='Median')
    axes[1].scatter(summary.pair_rmsd_p90, y, color='#d65d40', label='90th percentile')
    axes[1].set_xlabel('GetBestRMS (Å)'); axes[1].legend(fontsize=8)
    axes[2].barh(y-.2, summary.n_dominant_accession_sets, height=.4, label='Accession sets', color='#188879')
    axes[2].barh(y+.2, summary.pocket_clusters_j50, height=.4, label='Strict pocket components', color='#8856a7')
    axes[2].set_xlabel('Retained representative contexts'); axes[2].legend(fontsize=8)
    for ax in axes: ax.grid(axis='x', alpha=.15); ax.set_axisbelow(True)
    fig.suptitle('PLINDER-22 · 1,067 cleaned representatives · equal weight per representative')
    fig.tight_layout(); fig.savefig(folder / 'overview.png', dpi=170); plt.close(fig)
    fig, axes = plt.subplots(6, 4, figsize=(15, 20))
    for ax, row in zip(axes.flat, summary.itertuples()):
        order = orders[row.name]
        im = ax.imshow(matrices[row.name][np.ix_(order, order)], vmin=0, vmax=3.4, cmap='viridis', interpolation='nearest')
        ax.set_title(f'{row.name} ({row.n_references})', fontsize=9); ax.set_xticks([]); ax.set_yticks([])
    for ax in axes.flat[len(summary):]: ax.axis('off')
    fig.subplots_adjust(hspace=.4, wspace=.25, right=.9, top=.95)
    fig.colorbar(im, cax=fig.add_axes([.93, .2, .015, .6]), label='GetBestRMS (Å)')
    fig.suptitle('All 22 matrices · complete-linkage clustering with optimal leaf ordering\nThe same permutation is applied to rows and columns')
    for ext in ['png', 'pdf']: fig.savefig(folder / f'sorted_rmsd_matrices.{ext}', dpi=170)
    plt.close(fig)
    h = hs.set_index('name').loc[summary.name]
    fig, ax = plt.subplots(figsize=(12, 9))
    for offset, col, label, color in [(-.24, 'observed_before_mean', 'Observed · H rebuilt', '#999999'),
                                     (-.08, 'observed_after_mean', 'Observed · H relaxed', '#176b92'),
                                     (.08, 'rdkit_raw_after_mean', 'RDKit 1,000 · H relaxed', '#d87924'),
                                     (.24, 'rdkit_minimized_after_mean', 'RDKit 1,000 · fully minimized, then H relaxed', '#248a70')]:
        ax.scatter(h[col], y+offset, label=label, color=color, s=22)
    ax.set_yticks(y, summary.name); ax.set_ylim(len(summary)+2, -1); ax.set_xscale('symlog', linthresh=10)
    ax.set_xlabel('Mean MMFF94s energy (kcal/mol; symmetric log scale)'); ax.legend(fontsize=8, loc='lower right')
    ax.grid(axis='x', alpha=.2); fig.tight_layout(); fig.savefig(folder / 'energy_comparison.png', dpi=170); plt.close(fig)


def table(frame):
    return '<div class="scroll">' + frame.to_html(index=False, border=0, float_format=lambda v: f'{v:.3f}', na_rep='unavailable', escape=True) + '</div>'


def report(summary, refs, members, es, hs, provenance):
    pocket_text = pocket_explanations.build(refs, read_csv(OUT / 'pocket_pairs.csv.gz'), OLD, OUT)
    cards = []
    for row in summary.itertuples():
        r = refs[refs.name == row.name]
        context = r.groupby(['dominant_description', 'dominant_uniprot'], dropna=False).agg(
            Representatives=('reference_index', 'size'), PDBs=('pdb_id', 'nunique')).reset_index()
        context.columns = ['Dominant contacting protein', 'UniProt', 'Representatives', 'PDBs']
        context = context.sort_values('Representatives', ascending=False)
        flags = r.loc[~r.geometry_pass | r.covalent_flag | r.has_pocket_mutation,
                      ['conf_index', 'original_reference_index', 'pdb_id', 'geometry_pass', 'covalent_flag', 'has_pocket_mutation']]
        cards.append(f'<details class="molecule"><summary>{html.escape(row.name)} ({row.ccd}) · {row.n_references} representatives · {row.n_pdbs} PDBs</summary>'
                     f'<p>{html.escape(CONTEXT_NOTES[row.name])}</p><div class="scroll"><code>{html.escape(row.smiles)}</code></div>'
                     f'<p>Original {row.original_records} records → {row.n_references} retained representatives, covering {row.represented_records} original records. '
                     f'{row.clusters_0p5} shape clusters at 0.5 Å; median / maximum GetBestRMS {row.pair_rmsd_median:.3f} / {row.pair_rmsd_max:.3f} Å. '
                     f'{row.pocket_clusters_j50} strict pocket components among retained contexts; {row.member_pdbs} PDBs are represented through cluster membership.</p>'
                     + table(context) + pocket_text[row.name]
                     + ('<p>Retained geometry, covalent-link or pocket-mutation flags:</p>' + table(flags) if len(flags) else '') + '</details>')
    w = members[members.ccd == 'W11']
    cross = w.groupby('representative_index').filter(lambda g: g.pdb_id.nunique() > 1)
    wdetail = '; '.join(f"representative {i}: {', '.join(sorted(g.pdb_id.str.upper().unique()))}" for i, g in cross.groupby('representative_index'))
    stats = dict(references=len(refs), molecules=refs.name.nunique(), pdbs=refs.pdb_id.nunique(),
                 systems=refs.system_id.nunique(), represented_records=len(members), represented_pdbs=members.pdb_id.nunique(),
                 geometry_flags=int((~refs.geometry_pass).sum()), covalent_flags=int(refs.covalent_flag.sum()),
                 mutation_flags=int(refs.has_mutation_annotation.sum()), pocket_mutation_flags=int(refs.has_pocket_mutation.sum()),
                 unverified_assemblies=int((~refs.assembly_found).sum()), aligned_pairs_below_005=int(summary.pairs_below_005.sum()))
    (OUT / 'summary.json').write_text(json.dumps(stats, indent=2) + '\n')
    overview = summary[['name', 'ccd', 'original_records', 'n_references', 'represented_records', 'n_pdbs', 'member_pdbs',
                        'clusters_0p5', 'pair_rmsd_median', 'pocket_clusters_j50', 'geometry_failures', 'covalent_refs']]
    energy_table = hs[['name', 'observed_n', 'observed_before_mean', 'observed_after_mean',
                       'rdkit_raw_before_single', 'rdkit_raw_before_mean', 'rdkit_raw_after_single', 'rdkit_raw_after_mean',
                       'rdkit_minimized_before_single', 'rdkit_minimized_before_mean',
                       'rdkit_minimized_after_single', 'rdkit_minimized_after_mean']]
    contents = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>PLINDER-22 · deduplicated conformer and pocket audit</title><style>
    body{{margin:0;background:#f5f7fa;color:#20313d;font:16px/1.6 system-ui,sans-serif}}main{{max-width:1450px;margin:auto;padding:28px}}
    h1,h2{{line-height:1.25}}h2{{margin-top:44px}}a{{color:#176b92}}nav{{display:flex;gap:20px;flex-wrap:wrap}}section,details{{background:white;border:1px solid #dbe3e9;border-radius:10px;padding:20px;margin:18px 0}}
    .scroll{{overflow:auto}}table{{border-collapse:collapse;font-size:13px;width:100%}}th,td{{padding:8px;border-bottom:1px solid #e0e6eb;text-align:left;white-space:nowrap}}th{{background:#edf3f6}}img{{max-width:100%;height:auto}}summary{{cursor:pointer;font-weight:650}}.note{{background:#eef5f8;padding:16px;border-left:4px solid #176b92}}input{{padding:10px;font:inherit;width:min(450px,90%)}}code{{font-size:13px}}
    </style></head><body><main><h1>PLINDER-22: deduplicated conformers, proteins, pockets and energies</h1>
    <p><b>22 molecules · 1,067 representatives · {stats['pdbs']} retained PDB entries · {stats['systems']} systems.</b> This report uses the current cleaned SDF directory, not the original 2,450-record pickle.</p>
    <nav><a href="#curation">Curation</a><a href="#matrices">Sorted RMSD matrices</a><a href="#energy">Energies</a><a href="#pocket-method">Pocket grouping explained</a><a href="#molecules">Molecules</a><a href="#methods">Methods and files</a></nav>
    <section id="curation"><h2>What changed</h2><p>Original 2,450 records → remove 189 bortezomib records → 2,261 records represented by 1,070 supplied deduplicated conformers → remove two chloramphenicol enantiomers and one staurosporine epimer → <b>1,067 retained representatives covering 2,258 original records</b>.</p>
    <p>Every retained graph and coordinate-derived isomeric SMILES matches its parent. All retained graphs have net formal charge zero; this does not establish experimental protonation. Geometry and pocket annotations were joined to the original reference index only after verifying the supplied geometry against that original conformer (maximum aligned discrepancy {provenance['max_source_geometry_rmsd']:.6f} Å).</p>
    <p class="note">Deduplication removes repeated shapes, not all experimental contexts. Pocket counts and energy means below give each retained representative equal weight. Cluster-member lineage preserves the original contexts without multiplying a representative's weight by its cluster size.</p>
    <p><b>Pleconaril is now 8 representatives.</b> Its cluster members still cover all {w.pdb_id.nunique()} original PDB entries: {html.escape(wdetail)}. The ninth experiment is represented inside a merged cluster rather than by its own retained conformer.</p>
    <p>Remaining review flags: <b>{stats['geometry_flags']} geometry failures, {stats['covalent_flags']} deposited covalent-link annotations, {stats['mutation_flags']} protein-variant annotations, and {stats['pocket_mutation_flags']} pocket-local variant annotations.</b> Flags overlap. Bortezomib exclusion alone does not remove every covalent annotation. No representative has been silently removed for a geometry flag.</p>
    <img src="figures/overview.png" alt="Cleaned counts, aligned conformer diversity and retained pocket diversity">{table(overview)}</section>
    <section id="matrices"><h2>Sorted conformer RMSD and pocket similarity</h2>
    <p>All within-molecule heavy-atom pairs are recomputed using <b>RDKit GetBestRMS</b>: symmetry-aware optimal rigid alignment, with uniform atom weights. Each matrix is sorted by complete-linkage hierarchical clustering with optimal leaf ordering. The same permutation is applied to rows, columns, labels and the adjacent pocket matrix. Hover identifies the retained conformer, PDB/ligand and original reference index.</p>
    <p>The supplied coordinates have a fixed anchor-triplet alignment, but these RMSDs perform optimal pairwise superposition. <b>{stats['aligned_pairs_below_005']} retained pairs are below 0.05 Å under GetBestRMS.</b> That is a validation result, not an assumption based on the directory name. Pocket cells without verified comparisons are blank; zero denotes measured dissimilarity under the original homology rule.</p>
    {(OUT / 'matrix_embed.html').read_text()}
    <p><a href="pocket_shape_explorer.html">Open matrix explorer separately</a> · <a href="matrix_order.csv">Exact sorted row/column mapping</a> · <a href="figures/sorted_rmsd_matrices.pdf">All sorted matrices (PDF)</a></p>
    <img src="figures/sorted_rmsd_matrices.png" alt="Sorted GetBestRMS matrices for all 22 molecules"></section>
    <section id="energy"><h2>Energy comparisons on the cleaned set</h2>
    <p>Observed energies were recalculated on all 1,067 supplied conformers using the same MMFF94s protocol. Hydrogens are rebuilt, then relaxed while heavy atoms remain exactly fixed. Primary comparisons exclude retained deposited covalent-link flags; flagged records remain in the downloaded tables. Geometry failures remain visible in the primary pool. Energies describe isolated ligands, not protein–ligand binding free energies.</p>
    <p>The existing deterministic RDKit pools are reused: 1,000 generated conformers and their paired full minimizations per molecule, including the same randomly selected single conformer. Orange and green baseline lines remain in the explorers. Full-minimized common-H scores rebuild hydrogens after minimization; the subsequent H-relaxed scores retain optimized H positions.</p>
    <p>Because the new SDFs were rigidly reoriented and rounded, initial hydrogen placement can differ from the old pickle. We therefore rescore the supplied observed coordinates rather than relabeling old observed energies. Generated baseline energies and seeds are unchanged.</p>
    <img src="figures/energy_comparison.png" alt="Observed and generated energy means for cleaned PLINDER-22">
    <h3>Hydrogen relaxation and RDKit baselines by pocket</h3>{(OUT / 'energy/hydrogen_relaxation/pocket_embed.html').read_text()}
    <h3>Common rebuilt-hydrogen protocol</h3>{(OUT / 'energy/pocket_energy_embed.html').read_text()}
    <p>Table fields: <code>before</code> = rebuilt H; <code>after</code> = H-only relaxed; <code>raw</code> = RDKit generated heavy geometry; <code>minimized</code> = previously fully minimized RDKit geometry. All energies are kcal/mol.</p>{table(energy_table)}
    <p><a href="energy/comparison.csv">Common-H comparison</a> · <a href="energy/hydrogen_relaxation/comparison.csv">H-relaxed comparison</a> · <a href="energy/hydrogen_relaxation/pocket_statistics.csv">Pocket energy statistics</a> · <a href="energy/observed_exclusions.csv">Primary-comparison exclusions</a></p></section>
    <section id="pocket-method"><h2>Where the pocket buckets come from</h2>
    <p><b>P1, P2, etc. are groups calculated for this report, not PDB-assigned pocket names.</b> They are computed separately for each ligand from the retained source binding sites. The P1 group for one ligand has no relationship to P1 for another. These exact labels also appear in the energy explorers.</p>
    <ol><li><b>Recover the experimental site.</b> A cleaned conformer's original reference index identifies its PDB entry, biological assembly and deposited ligand <code>label_asym_id</code>. A site ID such as <code>1hpv__1__C</code> means PDB / assembly / ligand label. Coordinates come from the cached RCSB PDB mmCIF, not the anchor-aligned isolated-ligand SDF. The extraction uses model 1 and the first generated copy of that deposited ligand in the requested assembly; it does not independently resolve every historical PLINDER symmetry-operation number.</li>
    <li><b>Identify the contacted residues.</b> A polymer residue belongs to the local pocket when any of its heavy atoms is within 6 Å of any ligand heavy atom. Contacts within 4 Å are also counted. The dominant chain is the one contacting the most residues within 4 Å, breaking ties by the 6 Å count and then chain ID. All contacting chains and nearby cofactors were recorded, but the bucket comparison uses the dominant polymer chain. Interface pockets can therefore be simplified by this choice.</li>
    <li><b>Compare two sites.</b> Dominant-chain sequences are locally aligned (proteins: BLOSUM62, gap-open −10, gap-extension −0.5). Identical sequences use an identity mapping. Non-protein polymers use the original match/mismatch alignment. Sequence identity is the fraction of aligned positions that match; coverage is aligned positions divided by the shorter sequence length. Contact overlap is the number of aligned residue pairs contacted in both sites divided by the union of their contacted-residue sets: <code>shared / (contacts A + contacts B − shared)</code>. Thus residue numbering differences are handled by sequence alignment.</li>
    <li><b>Connect and group.</b> An edge is drawn only when <b>sequence identity ≥80%, shorter-sequence coverage ≥70%, and 6 Å contact overlap ≥50%</b>. Connected components become the strict pocket buckets. A→B and B→C can put A/B/C together even if A→C fails a threshold. A singleton is a retained site without a qualifying connection, not proof of a novel biological pocket.</li></ol>
    <p><b>What does not directly decide a bucket:</b> ligand GetBestRMS, ligand energy, pocket Cα RMSD, protein name, organism name, and mutation annotations. A mutation can affect the compared sequence or contacts, but an annotation alone does not create a new group. Likewise, one protein can have several groups because different residues surround the ligand. The looser “broad pocket” counts use the archived homology rule plus 50% contact overlap; the P labels use the strict rule above.</p>
    <p>Source coordinates and residue IDs come from mmCIF atom records and assembly definitions; protein descriptions, deposited sequences, UniProt mappings, species and variant annotations come from the deposited entity, polymer, reference and sequence-difference categories. The tables below include the source PDB links, author and label chain IDs, contact counts, retained conformer IDs, and measured examples of why sites link or fail to link. The boundary example is ranked by the weakest normalized threshold score; it is illustrative, not a separate grouping algorithm.</p>
    <p><a href="pocket_bucket_explanations.csv">Every bucket and its explanation</a> · <a href="pocket_site_membership.csv">Source-site membership and PDB provenance</a> · <a href="pocket_residue_evidence.csv">Exact contacted residues and distances</a> · <a href="pocket_contacting_chains.csv">All contacting chains</a> · <a href="pocket_grouping_edges.csv.gz">Every qualifying connection</a> · <a href="pocket_boundary_examples.csv">Cross-bucket comparison examples</a> · <a href="pocket_explanations_validation.json">Grouping validation</a></p></section>
    <section id="molecules"><h2>Molecule and protein details</h2><p>Open a ligand, then its P1/P2/etc. entries to see how each pocket bucket was formed and where its evidence comes from. Protein/pocket counts describe retained representative contexts. Source-cluster members may include additional PDBs or pockets; consult the lineage table when interpreting experiment coverage.</p><input id="filter" placeholder="Filter by molecule name or CCD" aria-label="Filter molecules">{''.join(cards)}</section>
    <section id="methods"><h2>Methods, limitations and reproducibility</h2>
    <p>Input: <code>{html.escape(provenance['source_directory'])}</code>. The working copy has 1,067 records; the supplied archive had 1,070. Source SDF hashes, cached annotation inputs and software versions are recorded in provenance. The cleaning script itself was not supplied; cluster memberships are audited as supplied rather than claimed to reproduce its undocumented algorithm.</p>
    <p>GetBestRMS uses <code>maxMatches=100000</code> and <code>symmetrizeConjugatedTerminalGroups=True</code>. Every pair uses a fresh probe copy because GetBestRMS moves its probe. Stored input coordinates remain unchanged. Pocket comparisons reuse the previously audited PDB snapshots: dominant-chain residue contacts within 6 Å, local sequence alignment, and contact Jaccard overlap. Strict components are recomputed on retained sites using sequence identity ≥0.8, coverage ≥0.7, and contact overlap ≥0.5; broad components use the prior homology rule and overlap ≥0.5. These are connected components, not guarantees of identical pocket shape.</p>
    <p>Geometry flags and PDB annotations are inherited for verified original geometries, not independently re-refined structures. Current-source annotation gaps remain possible. The representative subset is not an independent sample of all original experiments, and its context distribution differs from the cluster-member distribution.</p>
    <ul><li><a href="reference_audit.csv">Retained reference audit</a> · <a href="cluster_member_lineage.csv">All 2,258 cluster members and source contexts</a></li>
    <li><a href="molecule_summary.csv">Per-molecule summary</a> · <a href="target_distribution.csv">Retained versus member target distribution</a> · <a href="pocket_pairs.csv.gz">Retained pocket comparisons</a></li>
    <li><a href="provenance.json">Provenance</a> · <a href="validation.json">Validation</a> · <a href="build_report.py">Build script</a></li>
    <li><a href="../plinder23_audit/report_plinder23_archived.html">Archived PLINDER-23 report</a></li></ul>
    <p>Rebuild with the project venv activated: <code>python docs/plinder22_audit/build_report.py</code>. All report explorers include their JavaScript directly and require no CDN or iframe.</p></section>
    </main><script>document.getElementById('filter').addEventListener('input',e=>{{const q=e.target.value.toLowerCase();document.querySelectorAll('.molecule').forEach(d=>d.style.display=d.querySelector('summary').textContent.toLowerCase().includes(q)?'':'none')}});</script></body></html>'''
    (OUT / 'report.html').write_text(contents)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('/mnt/weka/mbedrosian/data/plinder/cleaned/split_by_molecule_dedup_0.05_anchor_triplet'))
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--report-only', action='store_true', help='Refresh explanations and HTML from existing computed results.')
    args = parser.parse_args()
    if args.report_only:
        provenance = json.loads((OUT / 'provenance.json').read_text())
        for path in [Path(__file__), OUT / 'pocket_explanations.py', OLD / 'pocket_details.json',
                     OLD / 'audit_pockets.py', OLD / 'compare_pockets.py']:
            provenance['input_sha256'][str(path)] = digest(path)
        report(read_csv(OUT / 'molecule_summary.csv'), read_csv(OUT / 'reference_audit.csv'),
               read_csv(OUT / 'cluster_member_lineage.csv'), pd.read_csv(OUT / 'energy/comparison.csv'),
               pd.read_csv(OUT / 'energy/hydrogen_relaxation/comparison.csv'), provenance)
        (OUT / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
        print(OUT / 'report.html')
        return
    for folder in [OUT / 'matrices', OUT / 'figures']: folder.mkdir(exist_ok=True)
    inputs = [*sorted(args.source.glob('*.sdf')), Path(__file__), OLD / 'reference_audit.csv', OLD / 'pocket_pairs.csv.gz',
              OLD / 'molecule_summary.csv', OLD / 'energy/per_conformer.csv.gz', OLD / 'energy/hydrogen_relaxation/per_conformer.csv.gz',
              OLD / 'energy/generation_manifest.json', OLD / 'run_hydrogen_relaxation.py', OLD / 'hydrogen_relaxation_config.json',
              OLD / 'run_energy.py', OLD / 'build_energy_analysis.py', OLD / 'build_hydrogen_analysis.py',
              OLD.parent / 'energy_analysis/rescore.py', OLD.parent / 'energy_analysis/protocol.json',
              OUT / 'pocket_explanations.py', OLD / 'pocket_details.json', OLD / 'audit_pockets.py', OLD / 'compare_pockets.py']
    provenance = dict(source_directory=str(args.source), input_sha256={str(p): digest(p) for p in inputs},
                      rdkit=rdBase.rdkitVersion, rmsd_method='GetBestRMS', sorting='complete linkage with optimal leaf ordering',
                      maxMatches=100000, equal_representative_weight=True,
                      energy_protocol=hydrogen.CONFIG, generated_baselines='Reused original deterministic 1,000-conformer raw/minimized pools')
    fingerprint = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    molecules, refs, members, old_meta, max_error = load_dataset(args.source)
    provenance['max_source_geometry_rmsd'] = max_error
    matrices, orders, summary = distances(molecules, refs)
    pairs, pocket_summary = pockets(refs)
    summary = summary.merge(pocket_summary, on='name').merge(old_meta[['rank', 'smiles']].reset_index(), on='name')
    summary['original_records'] = summary.name.map(old_meta.n_references)
    summary['represented_records'] = summary.name.map(members.groupby('name').size())
    summary['member_pdbs'] = summary.name.map(members.groupby('name').pdb_id.nunique())
    summary['geometry_failures'] = summary.name.map(refs.groupby('name').geometry_pass.apply(lambda s: int((~s).sum())))
    summary['covalent_refs'] = summary.name.map(refs.groupby('name').covalent_flag.sum())
    summary = summary.sort_values('rank').reset_index(drop=True)
    refs.to_csv(OUT / 'reference_audit.csv', index=False)
    members.to_csv(OUT / 'cluster_member_lineage.csv', index=False)
    summary.to_csv(OUT / 'molecule_summary.csv', index=False)
    targets = []
    for kind, frame in [('retained_representatives', refs), ('original_cluster_members', members)]:
        for (name, description, accession), g in frame.groupby(['name', 'dominant_description', 'dominant_uniprot']):
            targets.append(dict(scope=kind, name=name, protein=description, uniprot=accession, records=len(g), pdbs=g.pdb_id.nunique()))
    pd.DataFrame(targets).to_csv(OUT / 'target_distribution.csv', index=False)
    es, hs, hd = energies(molecules, summary, fingerprint, args.workers)
    matrix_explorer(summary, refs, pairs, matrices, orders)
    figures(summary, matrices, orders, hs)
    archive = OLD / 'report_plinder23_archived.html'
    if not archive.exists(): shutil.copy2(OLD / 'report.html', archive)
    stats = report(summary, refs, members, es, hs, provenance)
    (OUT / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    validation = dict(records=1067, molecules=22, represented_records=2258, pairs=int(summary.pairs.sum()),
                      all_parent_and_coordinate_stereochemistry_match=True, all_cluster_membership_partitions_pass=True,
                      source_geometry_max_rmsd=max_error, all_matrix_permutations_valid=True,
                      all_input_coordinates_unchanged=True, all_observed_h_relaxations_converged=True,
                      generated_pool_rows_reused=44000, primary_observed_energies=int(es.observed_primary_n.sum()))
    (OUT / 'validation.json').write_text(json.dumps(validation, indent=2) + '\n')
    # Preserve the original entry point and an explicitly named archived report.
    (OLD / 'report.html').write_text('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta http-equiv="refresh" content="0;url=../plinder22_audit/report.html"><title>PLINDER-22 report</title></head><body><p><a href="../plinder22_audit/report.html">Open the updated PLINDER-22 report</a></p><p><a href="report_plinder23_archived.html">Archived PLINDER-23 report</a></p></body></html>\n')
    print(json.dumps(stats, indent=2))
    print(OUT / 'report.html')


if __name__ == '__main__':
    main()

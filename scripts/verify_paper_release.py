"""Read-only checks of the frozen current-paper evidence and experiment map."""
from pathlib import Path
import gzip
import hashlib
import json
import re
import subprocess
import sys
import shutil
import tempfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / 'paper/current'


def read_json(path):
    return json.loads(path.read_text())


def main():
    manifest = read_json(ROOT / 'paper/source-manifest.json')
    tracked = set(subprocess.check_output(
        ['git', 'ls-files', '-z'], cwd=ROOT, text=True).split('\0'))
    for row in manifest['files']:
        path = ROOT / row['path']
        data = path.read_bytes()
        assert row['path'] in tracked, f"Not tracked: {row['path']}"
        assert len(data) == row['bytes'], path
        assert hashlib.sha256(data).hexdigest() == row['sha256'], path
        if 'uncompressed_sha256' in row:
            assert hashlib.sha256(gzip.decompress(data)).hexdigest() == row['uncompressed_sha256']
    for name in manifest['tex_files']:
        text = re.sub(r'(?<!\\)%[^\n]*', '', (PAPER / name).read_text())
        for target in re.findall(r'\\(?:input|include)\{([^}]+)\}', text):
            target = target.replace('\\manuscriptroot', '').strip()
            if not target.endswith('.tex'):
                target += '.tex'
            assert target in manifest['tex_files'], (name, target)
        for target in re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}', text):
            assert (PAPER / target.replace('\\manuscriptroot', '').strip()).is_file(), target
    components = read_json(ROOT / 'paper/experiments.json')
    for component in components:
        for path in component['paths']:
            assert (ROOT / path).exists(), path
            assert path in tracked or any(p.startswith(path + '/') for p in tracked), path

    # Reconstruct the torsional annotations from saved per-sample arrays, and
    # compare nearest distances against the independent canonical PLINDER archive.
    folder = PAPER / 'results-data/torsional-diversity'
    evidence = read_json(folder / 'evidence.json')
    molecule = read_json(folder / 'molecule.json')
    entries = read_json(PAPER / 'plinder22-data/entries.json')
    with np.load(folder / 'figure_arrays.npz', allow_pickle=False) as z, np.load(
        PAPER / 'plinder22-data/nearest-distances.npz', allow_pickle=False
    ) as original:
        refs = z['reference_families']
        np.testing.assert_array_equal(np.bincount(refs, minlength=4), evidence['experimental_orientation_counts'])
        for key, label, method, color in molecule['methods']:
            group = (np.abs(z[key + '_ring']) >= 90).astype(int) * 2 + (np.abs(z[key + '_amide']) >= 90).astype(int)
            np.testing.assert_array_equal(group, z[key + '_fam'])
            record = evidence['methods'][key]
            np.testing.assert_array_equal(np.bincount(group, minlength=4), record['orientation_counts'])
            entry = next(e for e in entries if e['method'] == method and e['smiles'] == molecule['smiles'])
            for suffix in ['reference', 'generated']:
                np.testing.assert_allclose(z[key + '_' + suffix + '_minima'], original[entry['key'] + '_' + suffix], atol=1e-12, rtol=0)
            recovered = z[key + '_reference_minima'] <= .75
            np.testing.assert_array_equal(np.bincount(refs[recovered], minlength=4), record['reference_recovered_by_family'])
            np.testing.assert_allclose(recovered.mean(), record['cov_r'])
            np.testing.assert_allclose((z[key + '_generated_minima'] <= .75).mean(), record['cov_p'])
        ring_deviation = np.abs((z['nextmol_ring'] - 180 + 180) % 360 - 180)
        selected = np.flatnonzero((ring_deviation <= 5) & (np.abs(z['nextmol_amide']) <= 5))
        window = evidence['restricted_window']
        np.testing.assert_array_equal(selected, z['selected_nextmol_indices'])
        np.testing.assert_array_equal(selected, window['source_indices'])
        assert len(selected) == window['n'] == 430
        angles = np.sort((z['nextmol_cs'][selected] + 360) % 360)
        arc = 360 - np.diff(np.r_[angles, angles[0] + 360]).max()
        np.testing.assert_allclose(arc, window['sulfonyl_minimum_covering_arc_deg'])
        counts = pd.read_csv(folder / 'molecule_counts.csv')
        np.testing.assert_array_equal(z['strict_counts'], counts.rdkit_strict)
        np.testing.assert_array_equal(z['broader_counts'], counts.broader_candidate_bonds)
        assert len(counts) == 22
        assert (counts.broader_candidate_bonds == counts.rdkit_nonstrict).all()
        assert (counts.additional_bonds > 0).sum() == 10
    # Reference and optimized timing records use different measurement scopes.
    production = PAPER / 'results-data/generation-production'
    runtime = read_json(production / 'runtime-values.json')
    milestones = read_json(production / 'benchmark_data.json')['qwen_milestones']
    np.testing.assert_allclose(runtime['reference']['qwen'], milestones[0]['combined_seconds'] * 4 / 3600)
    np.testing.assert_allclose(runtime['optimized']['qwen_including_preparation'], milestones[-1]['combined_seconds'] * 4 / 3600)
    np.testing.assert_allclose(runtime['reference']['loqi_extrapolated'], 2186 * 5 * 4 / 3600)
    np.testing.assert_allclose(runtime['optimized']['loqi_allocation'], 572 * 4 / 3600)
    qwen = read_json(production / 'qwen_campaign_complete.json')
    total = sum(row['accepted_geometries'] for row in qwen['by_generation_budget'].values())
    assert total == 1260709741
    loqi = read_json(production / 'loqi_observed_statistics.json')
    loqi_total = sum(c['verification']['verified_counts']['successes'] for c in loqi['population_campaigns'])
    assert total + loqi_total == 1387930756
    assert any(e['method'] == 'qwen_1p7b_v2_coordtoken_step41054' for e in entries)
    # Check the actual manuscript inclusion order, captions, tables and source receipts.
    subprocess.run([sys.executable, str(PAPER / 'appendix-data/verify.py')], cwd=PAPER, check=True)
    for analysis in ('diversity-combined', 'plinder-energy', 'plinder-sampling',
                     'conformer-landscapes', 'cdpkit-pharmacophore-mixture'):
        subprocess.run([sys.executable, str(PAPER / 'results-data' / analysis / 'verify.py')],
                       cwd=PAPER, check=True)
    settings = PAPER / 'method-data/evaluation-settings'
    matrix_counts = subprocess.check_output([
        sys.executable, str(settings / 'check_plinder.py'),
        str(ROOT / 'paper/reproduction/plinder-matrices')])
    subprocess.run([sys.executable, str(ROOT / "scripts/paper_reproduction/verify_provenance.py")],
                   check=True)
    assert matrix_counts == (settings / 'plinder.csv').read_bytes()
    index = production / 'chembl34-index'
    subprocess.run([sys.executable, str(index / 'verify.py')], check=True)
    provenance = read_json(index / 'COMPLETION_AUDIT.json')['provenance']
    for module in ('builder', 'strict_stereo'):
        source = ROOT / 'src/casf_benchmark/chembl_index' / (module + '.py')
        assert hashlib.sha256(source.read_bytes()).hexdigest() == provenance[module + '_source_sha256']

    # Link the original sampling plan and the two downloads to the paper totals.
    archive = ROOT / 'paper/production'
    full = archive / 'chembl34-qwen-loqi-v1/dataset.json'
    properties = archive / 'chembl34-qwen-loqi-properties-v1/dataset.json'
    release = read_json(PAPER / 'results-data/production-validation/release-summary.json')
    sample = archive / release['release']
    population, subset = read_json(full), read_json(sample / 'dataset.json')
    plan = read_json(sample / 'plan.json')
    assert plan['source_sha256'] == hashlib.sha256(full.read_bytes()).hexdigest()
    assert subset['source_properties_sha256'] == hashlib.sha256(properties.read_bytes()).hexdigest()
    assert release['manifest_sha256'] == hashlib.sha256((sample / 'dataset.json').read_bytes()).hexdigest()
    assert population['valid'] == read_json(properties)['conformers'] == 1245841135
    assert population['molecules_with_valid_conformer'] == subset['molecules'] == release['combined']['structures']
    assert subset['conformers'] == release['combined']['conformers']
    # Replay allocation from all shards, including those with zero sampled rows.
    # Keep the completeness marker in scratch space: Git only holds the index metadata.
    from casf_benchmark.validation.sample_generations import _plan
    with tempfile.TemporaryDirectory() as directory:
        scratch = Path(directory)
        for filename in ('dataset.json', 'checksums.sha256', 'shards.parquet'):
            shutil.copyfile(full.parent / filename, scratch / filename)
        (scratch / 'COMPLETE').touch()
        parts, totals = _plan(scratch, plan['seed'], len(plan['parts']))
    for actual, expected in zip(parts, plan['parts'], strict=True):
        for row, recorded in zip(actual, expected, strict=True):
            assert {k: row[k] for k in recorded} == recorded, recorded['shard_id']
    assert sum(totals.values()) + release['supplement'] == subset['conformers']
    data = PAPER / 'results-data/library-design/data'
    sample_rows = pd.read_csv(data / 'figure-7.csv')
    assert len(sample_rows) == sample_rows.ligand_id.nunique() == 600
    assert set(sample_rows.ligand_id) == set(pd.read_csv(data / 'figure-7-sample.csv').ligand_id)
    assert sample_rows.groupby(['bin', 'size_block']).size().tolist() == [20] * 30
    assert (sample_rows.passing_clusters == sample_rows.q_only_clusters +
            sample_rows.l_only_clusters + sample_rows.both_clusters).all()
    print(f"PASS: {len(manifest['files'])} imported files tracked and hash-verified; "
          f"{len(components)} experiment groups; {len(manifest['tex_files'])} TeX files; "
          f"{len(manifest['figure_files'])} active figures; torsional arrays and production accounting.")


if __name__ == '__main__':
    main()

"""Read-only checks of the frozen current-paper evidence and experiment map."""
from pathlib import Path
import gzip
import hashlib
import json
import re
import subprocess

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
    # These are the costs actually plotted in the manuscript, not production
    # throughput estimates with different timing scopes.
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
    print(f"PASS: {len(manifest['files'])} imported files tracked and hash-verified; "
          f"{len(components)} experiment groups; {len(manifest['tex_files'])} TeX files; "
          f"{len(manifest['figure_files'])} active figures; torsional arrays and production accounting.")


if __name__ == '__main__':
    main()

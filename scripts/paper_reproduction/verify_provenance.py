"""Check archived release receipts without loading external model weights or coordinates."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPRO = Path(__file__).resolve().parents[2] / "paper/reproduction"
DATA = REPRO / "provenance"


def read(path):
    return json.loads(path.read_text())


def verify_masks():
    root = DATA / "plinder"
    sources = read(root / "mask-sources.json")
    generations = {
        r["method"]: r["sha256"]
        for r in read(REPRO / "plinder-inputs.json")
        if r["role"] == "generation"
    }
    frozen = pd.read_csv(REPRO.parent / "current/plinder22-data/per-molecule.csv")
    audit = pd.read_csv(root / "mask_inventory.csv")
    frame = frozen.merge(audit, on=["label", "smiles"], validate="one_to_one")
    assert len(frame) == len(audit) == len(frozen) == 220
    with np.load(root / "sensitivity-masks.npz", allow_pickle=False) as masks:
        assert set(masks.files) == set(sources)
        for row in frame.itertuples():
            key = row.label + "/" + hashlib.sha256(row.smiles.encode()).hexdigest()[:16]
            assert sources[key]["generation_sha256"] == generations[row.label]
            assert (
                masks[key].shape == (row.n_generated,) and masks[key].dtype == np.bool_
            )
            assert masks[key].sum() == row.pass_count
            assert row.n_pb_pass == row.published_n_pb_pass
            assert row.pass_count - row.n_pb_pass == row.pass_count_difference
    delta = frame.groupby("label").pass_count_difference.sum()
    assert delta[delta != 0].to_dict() == {
        "flowr_druglike": -4,
        "qwen_1p7b_v2_coordtoken_step41054": 1,
    }


def sensitivity_summary():
    """Apply the changed-index replay to frozen ref counts and distances."""
    rows = read(DATA / "ref-sensitivity.json")
    root = REPRO.parent / "current/results-data"
    runs = read(root / "qwen-size-representation/sources.json")["runs"]
    orig = pd.read_csv(root / "qwen-size-representation/casf-per-entry.csv")
    orig["method"] = orig.model.map(lambda x: runs[x][0])
    ref = pd.read_csv(root / "ref-panel/per-entry.csv")
    ref = ref[ref.method.str.endswith("41054_chembl_count")].copy()
    ref["method"] = ref.method.str.removesuffix("_chembl_count")
    ref["pb_pass_confs"] = ref.post_pb_confs
    report = []
    for tier, df in [("fixed", orig), ("chembl_count", ref)]:
        for method, d in df.groupby("method"):
            sub = [r for r in rows if tier in r and r["method"] == method]
            if not sub:
                continue
            x = d.set_index("mol_id").copy()
            old = x.casf_best_rmsd.copy()
            ndiff = 0
            for r in sub:
                i = r["molecule"]
                v = r[tier]
                assert x.loc[i, "pb_pass_confs"] == v["before"]
                if not np.isclose(
                    old[i],
                    float("nan") if v["before_best"] is None else v["before_best"],
                    atol=1e-9,
                    rtol=0,
                    equal_nan=True,
                ):
                    ndiff += 1
                x.loc[i, "casf_best_rmsd"] = v["after_best"]
                x.loc[i, "pb_pass_confs"] = v["after"]
            new = x.casf_best_rmsd
            report.append(
                {
                    "method": method,
                    "tier": tier,
                    "n": len(x),
                    "changed_pools": len(sub),
                    "old_best_discrepancies": ndiff,
                    "pass_before": int(d.pb_pass_confs.sum()),
                    "pass_after": int(x.pb_pass_confs.sum()),
                    "hits05_before": int((old <= 0.5).sum()),
                    "hits05_after": int((new <= 0.5).sum()),
                    "hits075_before": int((old <= 0.75).sum()),
                    "hits075_after": int((new <= 0.75).sum()),
                    "mean_before": old.mean(),
                    "mean_after": new.mean(),
                }
            )
    return pd.DataFrame(report)


def main():
    for record in (DATA / "checksums.sha256").read_text().splitlines():
        digest, path = record.split("  ", 1)
        assert hashlib.sha256((DATA / path).read_bytes()).hexdigest() == digest, path
    verify_masks()
    checked = read(DATA / "ref-sensitivity.json")
    assert len(checked) == 133 and sum(r["changed"] for r in checked) == 2043
    sensitivity = sensitivity_summary()
    assert sensitivity.old_best_discrepancies.eq(0).all()
    pd.testing.assert_frame_equal(sensitivity, pd.read_csv(DATA / "ref-summary.csv"))
    qwen = read(DATA / "qwen.json")
    runs = read(
        REPRO.parent
        / "current/results-data/qwen-size-representation/generation-metadata.json"
    )
    assert set(qwen) == set(runs)
    for name, record in qwen.items():
        assert record["run_id"] == runs[name]["core"]["run_id"]
        assert sorted(j["seed"] for j in record["jobs"]) == [42, 42, 42, 43, 44, 45]
        for entry in record["verified_export_files"]:
            if entry["name"] in ("config.json", "generation_config.json"):
                config = DATA / "sources/qwen" / name / entry["name"]
                assert (
                    hashlib.sha256(config.read_bytes()).hexdigest() == entry["sha256"]
                )
    expected = read(DATA / "query-manifest.json")
    actual = read(DATA / "rebuilt-queries.json")
    assert not actual["mismatches"]
    assert all(
        actual["rebuilt"][k] == v
        for k, v in expected.items()
        if not k.endswith("_implementation_sha256")
    )
    screen = read(DATA / "primary-screen.json")
    assert sum(r["queries"] for r in screen["ligands"]) == 601
    assert sum(r["comparisons"] for r in screen["ligands"]) == 2404000
    assert all(r["mismatches"] == 0 for r in screen["ligands"])
    pools = pd.read_csv(DATA / "raw-pools.csv.gz")
    assert (
        len(pools) == 14512
        and not pools.duplicated(["panel", "method", "molecule"]).any()
    )
    recovered = pools[pools.raw_source.notna()]
    assert len(recovered) == 5536 and recovered.sha256.str.len().eq(64).all()
    assert recovered.status.eq("verified").all()
    print(
        "Verified generator receipts, coordinate inventory, PLINDER masks and CDPKit comparisons."
    )


if __name__ == "__main__":
    main()

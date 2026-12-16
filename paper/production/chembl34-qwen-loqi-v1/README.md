# ChEMBL34 combined Qwen v22 and LoQI index

Keep the source releases and their coordinate stores in place. This index uses the original Zarr arrays and SDF topologies on YSU.

Look up a ligand_id in molecules.parquet. Its qwen_shard_id and loqi_shard_id select the two files in attempts/<shard_id>.parquet. Filter both by ligand_id. The entire attempts directory is also one Parquet dataset. Each row retains its generator, run_id, zero-based attempt_id, seed and validation results. Use generation_succeeded for saved conformers or structural_valid for strict passes. Generation failures have no coordinates. Counts in molecules.parquet are per method.

Join shard_id to shards.parquet for coordinates and topologies. Slice the indicated Zarr array from coordinate_offset for coordinate_count rows. Each row is one XYZ triple in angstroms. Use the generator-specific zero-based topology_index in the corresponding SDF with hydrogens preserved. The two atom orders can differ.

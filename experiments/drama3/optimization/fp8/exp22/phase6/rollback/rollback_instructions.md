# Experiment 22.6 — S4_A Rollback Procedure

To immediately restore production `src/drama3_optimized_engine.py` to byte-identical `S4_A` (`cache_cap=160`, `adaptive_lfu`):

1. Restore `src/drama3_optimized_engine.py` from the immutable Phase 6 backup:
   - Backup source: `experiments/exp22/phase6/promotion/drama3_optimized_engine.s4a_backup.py`
   - Secondary preserved backup: `experiments/exp21a/promotion/drama3_optimized_engine.s4a_backup.py`
   - Use an IDE-aware file write/restore so no stale editor buffer overwrites the restored disk file.

2. Verify protected SHA-256 hashes immediately:
   ```bash
   sha256sum src/drama3_optimized_engine.py src/inference.py src/dac_codec.py
   ```
   Expected exact hashes:
   - `src/drama3_optimized_engine.py`: `48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402`
   - `src/inference.py`: `e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a`
   - `src/dac_codec.py`: `da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4`

3. Execute minimal `S4_A` smoke test (`Hello world!`, `seed=42`) verifying:
   - `319` tokens (`29` frames), natural EOS `248046`
   - WAV SHA-256 `4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092`
   - `resident_count() == 0` after `close()`

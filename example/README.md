# PlasTracker example run

A small simulated community (10 MAGs, 13 plasmid contigs) for checking that PlasTracker installs and runs.
This example is for testing the software only. It is subsampled, so its copy-number estimates do not reproduce the published results.

## Files

| File | Contents |
|---|---|
| `contigs.fa` | Co-assembly contigs (755) |
| `plasmids.fa` | Plasmid contigs (13) |
| `bins/*.fa` | One FASTA per MAG (10) |
| `selected_bins.txt` | MAGs to test as plasmid hosts |
| `hic_vs_contigs.querysorted.bam` | Hi-C reads aligned to `contigs.fa`, sorted by read name |
| `shotgun_vs_contigs.sorted.bam` | Shotgun reads aligned to `contigs.fa`, sorted by coordinate |
| `make_example_bams.py` | Script that made the two BAMs from the full alignments |

## How the BAMs were reduced

The full alignments (6.7 GB Hi-C, 2.4 GB shotgun) are too large for GitHub. `make_example_bams.py` shrank them as follows:

- **Hi-C:** kept read pairs whose mates map to different contigs (the only contacts PlasTracker models), then a deterministic 20% subsample of those pairs (2.8 M pairs).
- **Shotgun:** kept primary mapped reads, then a deterministic 6% subsample (3.0 M reads).
- **Both:** removed SEQ, QUAL and optional tags, replaced read names with short IDs, and wrote a clean header.

Mapping positions, flags, MAPQ, CIGAR and template length are unchanged.

To make your own example from full alignments:

```
python make_example_bams.py hic  full_hic.querysorted.bam  hic_vs_contigs.querysorted.bam  0.20
python make_example_bams.py sg   full_shotgun.sorted.bam   shotgun_vs_contigs.sorted.bam   0.06
```

## Running it

From the repo root:

```bash
python example/run_example.py
```

The simulated Hi-C library used two restriction enzymes, so the script passes `enzymes=["Sau3AI", "MluCI"]`. Results go to `example/output/`.

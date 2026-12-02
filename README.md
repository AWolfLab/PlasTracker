# PlasTracker

**PlasTracker** links plasmids to their bacterial hosts in metagenomes and estimates each plasmid's **copy number per host**, using metagenomic Hi-C contacts together with shotgun sequencing depth.

Given an assembly, a set of metagenome-assembled genomes (MAGs / bins), a list of plasmid contigs, and Hi-C read alignments, PlasTracker fits a negative-binomial model of Hi-C contact counts that corrects for contig length, restriction-site density and abundance. It then reports, for every plasmid–MAG pair:

- an estimated plasmid copy number (cp) in that host,
- a bootstrap 95% confidence interval,
- a likelihood-ratio test p-value and a Benjamini–Hochberg q-value for whether the association is real (`CONFIRMED`) or background noise (`NOISE`).

> Developed by Jonathan Chiu-Chun Chou, [AWolfLab](https://github.com/AWolfLab).

---

## Contents

- [Installation](#installation)
- [Input files](#input-files)
- [Quick start](#quick-start)
- [Parameters](#parameters)
- [Output](#output)
- [Version history](#version-history)
- [Citation](#citation)
- [License](#license)

---

## Installation

PlasTracker runs on CPU and needs Python ≥ 3.9.

```bash
git clone https://github.com/AWolfLab/PlasTracker.git
cd PlasTracker

# with conda (recommended, pysam installs cleanly from bioconda)
conda create -n plastracker -c conda-forge -c bioconda \
    python=3.11 numpy pandas scipy statsmodels biopython pysam pytorch
conda activate plastracker

# or with pip
pip install numpy pandas scipy statsmodels biopython pysam torch
```

---

## Input files

| Input | Description |
|---|---|
| **Assembly FASTA** | All contigs of the metagenome assembly (chromosomal and plasmid). |
| **Hi-C BAM** | Hi-C reads aligned to the assembly, **sorted by read name** (`samtools sort -n`). PlasTracker checks for `SO:queryname` in the header. |
| **Shotgun BAM** | Shotgun (WGS) reads aligned to the assembly. Used to compute contig and MAG abundance (reads per kb). |
| **Plasmid FASTA** | Contigs classified as plasmids (for example with [geNomad](https://github.com/apcamargo/genomad)). Contig names must match the assembly. |
| **Bin directory** | One FASTA per MAG (`.fa` or `.fasta`), produced by a Hi-C-aware binner such as [MetaCC](https://github.com/dyxstat/MetaCC). The file name (without extension) is used as the MAG name. |
| **Selected-bin list** | Plain-text file with one MAG name per line, the MAGs to consider as candidate hosts (for example, only high-quality bins). |
| **Restriction enzyme(s)** | Name(s) of the enzyme(s) used for the Hi-C library, as recognised by Biopython (e.g. `"DpnII"`, or `["DpnII", "HinfI"]`). |

Example preprocessing:

```bash
# Hi-C reads: align without mate rescue / pairing assumptions, then name-sort
bwa mem -5SP assembly.fa hic_R1.fq.gz hic_R2.fq.gz \
  | samtools view -b -F 0x904 - \
  | samtools sort -n -o hic.namesorted.bam -

# Shotgun reads
bwa mem assembly.fa wgs_R1.fq.gz wgs_R2.fq.gz \
  | samtools sort -o wgs.sorted.bam -
```

---

## Quick start

```python
from contact_map_extract import ContactMap
from copyN_pytorch_v2_3 import copyN_pytorch

# 1. Build the Hi-C contact map
cm = ContactMap(
    bam_file="hic.namesorted.bam",
    ref_file="assembly.fa",
    plasmid_file="plasmids.fa",
    bin_fasta_path="bins/",
    enzymes=["DpnII"],
    selected_bin_file="selected_bins.txt",
    min_mapq=30,       # minimum mapping quality
    min_match=30,      # minimum leading aligned bases (M) at the read start
)
print(cm.read_count)   # read-pair QC summary

# 2. Add shotgun abundance (reads per kb) for contigs and MAGs
cm.update_abundance("wgs.sorted.bam")

# 3. Fit the model, test associations and bootstrap CIs
df, df_betas, pair_results, boot_betas = copyN_pytorch(
    cm,
    B=100,                  # bootstrap iterations
    fdr_alpha=0.05,
    length_threshold=3000,
    target_cp_null=0.05,
)

pair_results.to_csv("plasmid_host_copy_number.tsv", sep="\t", index=False)
df_betas.to_csv("model_coefficients.tsv", sep="\t", index=False)

# Confirmed plasmid-host links
print(pair_results.query("status == 'CONFIRMED'")
                  .sort_values("cp_estimate", ascending=False))
```

---

## Parameters

### `ContactMap(...)`

| Argument | Default | Description |
|---|---|---|
| `bam_file` | — | Name-sorted Hi-C BAM. |
| `ref_file` | — | Assembly FASTA. |
| `plasmid_file` | — | Plasmid contig FASTA. |
| `bin_fasta_path` | — | Directory of MAG FASTA files. |
| `enzymes` | — | Restriction enzyme name or list of names. |
| `selected_bin_file` | — | Text file of candidate host MAGs. |
| `min_mapq` | `30` | Minimum mapping quality for both reads of a pair. |
| `min_len` | `1000` | Minimum contig length (stored; filtering is applied later via `length_threshold`). |
| `min_match` | `30` | Minimum number of matched bases at the start of the alignment. |

`ContactMap.update_abundance(bam_file)` counts primary, MAPQ-filtered shotgun reads per contig, converts them to reads per kb, and sets each MAG's abundance as the length-weighted mean of its contigs.

### `copyN_pytorch(contact_map, ...)`

| Argument | Default | Description |
|---|---|---|
| `B` | `10` | Number of cluster-bootstrap iterations. Use ≥ 100 for publication-quality intervals. |
| `fdr_alpha` | `0.05` | FDR level for Benjamini–Hochberg. |
| `length_threshold` | `3000` | Contigs shorter than this (bp) are excluded from model fitting. |
| `target_cp_null` | `0.05` | Copy number under the null hypothesis; pairs must exceed this to be called. |
| `max_epochs` | `2000` | Maximum optimisation epochs for the main fit (early stopping applies). |
| `boot_epochs` | `300` | Optimisation epochs per bootstrap replicate. |
| `num_threads` | all cores | CPU threads used by PyTorch. |

---

## Output

`copyN_pytorch` returns four pandas DataFrames:

| Object | Contents |
|---|---|
| `df` | Every contig pair used in the fit: `pair_type` (`host_host` / `host_plasmid`), `bin`, lengths, cut sites, abundance, observed contacts `H`, and `pair_id`. |
| `df_betas` | Fitted coefficients `b0`, `bl`, `bs`, `ba` and dispersion `alpha` on the original (unstandardised) scale, with bootstrap 95% CIs. |
| `pair_results` | One row per plasmid–MAG pair (see below). |
| `boot_betas` | Coefficient estimates from each bootstrap replicate. |

**`pair_results` columns**

| Column | Description |
|---|---|
| `plasmid_name`, `bin_name`, `pair_key` | Plasmid contig, candidate host MAG, and their combined key. |
| `status` | `CONFIRMED` if the BH-adjusted test rejects the null at `fdr_alpha`, otherwise `NOISE`. |
| `cp_estimate` | Estimated plasmid copy number in that host. |
| `ci_lower`, `ci_upper` | Bootstrap 95% confidence interval for the copy number. |
| `p_value`, `q_value` | Raw and BH-adjusted p-values from the one-sided LRT. |
| `total_contacts` | Total Hi-C contacts between the plasmid and the MAG. |
| `low_confidence` | `True` when `total_contacts < 10`; treat these estimates with caution. |

---

## Version history

| Version | File | Main changes |
|---|---|---|
| **v2.3** (current) | `copyN_pytorch_v2_3.py` | Hard shotgun-depth constraint via closed-form reparametrisation; early stopping; cluster bootstrap by MAG; `total_contacts` and `low_confidence` columns; bootstrap CIs for all pairs. |
| v2.1 | `copyN_pytorch_v2_1.py` | Intermediate PyTorch release. |
| v2.0 | `plastracker_pytorch.py` | Single-stage PyTorch model with intra-/inter-MAG noise terms, vectorised LRT and row-level bootstrap. |
| v1 | `copyN.py` | Original two-step approach: fit the background model on within-MAG pairs, then solve for copy number from summed plasmid–MAG contacts. |

---

## Citation

A manuscript describing PlasTracker is in preparation. Until then, please cite this repository:

```
Chou, J. C.-C. PlasTracker: Hi-C-based plasmid host assignment and copy-number
estimation in metagenomes. https://github.com/AWolfLab/PlasTracker
```

## License

See [LICENSE](LICENSE).

## Contact

Questions and bug reports: please open an [issue](https://github.com/AWolfLab/PlasTracker/issues).

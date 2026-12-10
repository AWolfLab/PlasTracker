"""Run PlasTracker on the bundled example. From the repo root: python example/run_example.py"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from contact_map_extract import ContactMap
from copyN_pytorch_v2_3 import copyN_pytorch

cm = ContactMap(
    bam_file=os.path.join(HERE, "hic_vs_contigs.querysorted.bam"),
    ref_file=os.path.join(HERE, "contigs.fa"),
    plasmid_file=os.path.join(HERE, "plasmids.fa"),
    bin_fasta_path=os.path.join(HERE, "bins"),
    enzymes=["Sau3AI", "MluCI"],   # the simulated Hi-C library used both enzymes
    selected_bin_file=os.path.join(HERE, "selected_bins.txt"),
)
print("Read-pair QC:", cm.read_count)
cm.update_abundance(os.path.join(HERE, "shotgun_vs_contigs.sorted.bam"))

df, df_betas, pair_results, boot_betas = copyN_pytorch(cm, B=10)

out = os.path.join(HERE, "output")
os.makedirs(out, exist_ok=True)
pair_results.to_csv(os.path.join(out, "plasmid_host_copy_number.tsv"), sep="\t", index=False)
df_betas.to_csv(os.path.join(out, "model_coefficients.tsv"), sep="\t", index=False)

print(df_betas.to_string(index=False))
print(pair_results.query("status == 'CONFIRMED'")
      [["plasmid_name", "bin_name", "cp_estimate", "ci_lower", "ci_upper", "q_value"]]
      .sort_values("cp_estimate", ascending=False).to_string(index=False))
print("Results written to", out)

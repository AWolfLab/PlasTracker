import pysam as ps
import scipy.sparse as sp
from Bio.Restriction import Restriction
import Bio.SeqIO as SeqIO
import os
import itertools

class SiteCounter:
    def __init__(self, enzymes):
        if isinstance(enzymes, str):
            enzymes = [enzymes]
        self.enzymes = [getattr(Restriction, en) for en in enzymes]

    def count_sites(self, sequence):
        count = 0
        for enzyme in self.enzymes:
            sites = enzyme.search(sequence)
            count += len(sites)
        return count


class RefSequence:
    def __init__(self, name, sequence):
        self.name = name
        self.sequence = sequence #Bio.Seq object
        self.is_plasmid = False
        self.bin = None
        self.sites = 0
        self.length = len(sequence)
        self.read_count = 0
        self.abundance = 0 #Reads per kb
    
    def assign_bin(self, bin):
        if self.bin is not None:
            raise ValueError(f"Sequence {self.name} already assigned to bin {self.bin.name}")
        self.bin = bin
    
    def count_sites(self, site_counter):
        self.sites = site_counter.count_sites(self.sequence)

    def assign_plasmid(self):
        self.is_plasmid = True

    def add_read_count(self, count=1):
        self.read_count += count

    def calculate_abundance(self):
        self.abundance = self.read_count / (self.length / 1000)


class Bin:
    def __init__(self, name):
        self.name = name
        self.sequences = []
        self.abundance = 0
    
    def add_sequence(self, sequence):
        self.sequences.append(sequence)

    def calculate_abundance(self):
        total_length = sum(seq.length for seq in self.sequences)
        if total_length > 0:
            self.abundance = sum(seq.abundance * seq.length for seq in self.sequences) / total_length
        else:
            self.abundance = 0


class ContactCounter:
    def __init__(self, N):
        self.shape = (N, N)
        self.mat = {}

    def setitem(self, index, value):
        i, j = index
        if i > j:
            index = (j, i)
        self.mat[index] = value

    def getitem(self, index):
        i, j = index
        if i > j:
            index = (j, i)

        if index in self.mat:
            return self.mat[index]
        else:
            return 0
        
    def add(self, index, value):
        i, j = index
        if i > j:
            index = (j, i)

        if index in self.mat:
            self.mat[index] += value
        else:
            self.mat[index] = value
        
    def get_coo(self):
        rows = []
        cols = []
        data = []
        for key, value in self.mat.items():
            rows.append(key[0])
            cols.append(key[1])
            data.append(value)
        coo = sp.coo_matrix((data, (rows, cols)), shape=self.shape)
        
        m = coo + coo.T - sp.diags(coo.diagonal())
        
        return m.tocoo()


class ContactMap:

    def __init__(self, bam_file, ref_file, plasmid_file, bin_fasta_path, enzymes, selected_bin_file, min_mapq=30, min_len=1000, min_match=30):
        self.bam_file = bam_file
        self.ref_file = ref_file
        self.plasmid_file = plasmid_file
        self.bin_fasta_path = bin_fasta_path
        self.selected_bin_file = selected_bin_file
        self.min_mapq = min_mapq
        self.min_len = min_len
        self.min_match = min_match

        self.site_counter = SiteCounter(enzymes)
        self.ref_seq = []

        # 1. Fast Indexing with Dictionary Mapping
        with open(self.ref_file, "r") as f:
            for record in SeqIO.parse(f, "fasta"):
                seq_obj = RefSequence(record.id, record.seq)
                seq_obj.count_sites(self.site_counter)
                self.ref_seq.append(seq_obj)

        # Dictionary lookup avoids O(N * M) nested loop traversals
        seq_dict = {seq.name: seq for seq in self.ref_seq}

        # 2. Optimized Bin Parsing
        self.bins = []
        for file in os.listdir(self.bin_fasta_path):
            if file.endswith((".fasta", ".fa")):
                bin_name = os.path.splitext(file)[0]
                bin_obj = Bin(bin_name)
                with open(os.path.join(self.bin_fasta_path, file), "r") as f:
                    for record in SeqIO.parse(f, "fasta"):
                        if record.name in seq_dict:
                            seq = seq_dict[record.name]
                            bin_obj.add_sequence(seq)
                            seq.assign_bin(bin_obj)
                self.bins.append(bin_obj)

        # 3. Optimized Plasmid Parsing
        self.plasmid_contigs = []
        with open(self.plasmid_file, "r") as f:
            for record in SeqIO.parse(f, "fasta"):
                if record.name in seq_dict:
                    seq = seq_dict[record.name]
                    seq.assign_plasmid()
                    self.plasmid_contigs.append(seq)

        self.selected_bins = set()
        with open(self.selected_bin_file, "r") as f:
            for line in f:
                self.selected_bins.add(line.strip())

        self.ref_seq.sort(
            key=lambda x: (x.bin.name if x.bin else "", -x.length)
        )
        self.bins.sort(key=lambda x: x.name)
        self.ref_seq_idx_map = {
            seq.name: idx for idx, seq in enumerate(self.ref_seq)
        }

        self.bin_map = {}
        current_idx = 0
        for bin_obj in self.bins:
            start_idx = current_idx
            current_idx += len(bin_obj.sequences)
            self.bin_map[bin_obj.name] = (start_idx, current_idx)

        self.contact_counter = ContactCounter(len(self.ref_seq))
        read_count = {
            "unpaired": 0,
            "missing_ref": 0,
            "poor_align": 0,
            "WGS": 0,
            "HiC_same_contig": 0,
            "HiC_diff_contig": 0,
        }
        self.total_reads = 0

        # Helper evaluation for match quality
        def is_match(r):
            if r.mapping_quality < self.min_mapq or r.cigarstring is None:
                return False
            cig = r.cigartuples[-1] if r.is_reverse else r.cigartuples[0]
            return cig[0] == 0 and cig[1] >= self.min_match

        # 4. Streamlined BAM Iteration using itertools.groupby
        with ps.AlignmentFile(self.bam_file, "rb", threads=8) as bam:
            if (
                "SO" not in bam.header["HD"]
                or bam.header["HD"]["SO"] != "queryname"
            ):
                raise ValueError(
                    "BAM file must be sorted by query name (SO:queryname)"
                )

            # Filter valid mapped reads generator-style
            valid_reads = (
                r
                for r in bam.fetch(until_eof=True)
                if not r.is_unmapped
                and not r.is_secondary
                and not r.is_supplementary
            )

            # Group alignments by query name
            for qname, group in itertools.groupby(
                valid_reads, key=lambda x: x.query_name
            ):
                reads = list(group)
                self.total_reads += 1

                if len(reads) < 2:
                    read_count["unpaired"] += 1
                    continue

                r1, r2 = reads[0], reads[1]

                r1_in = r1.reference_name in self.ref_seq_idx_map
                r2_in = r2.reference_name in self.ref_seq_idx_map

                if not r1_in or not r2_in:
                    read_count["missing_ref"] += 1
                    continue

                if not is_match(r1) or not is_match(r2):
                    read_count["poor_align"] += 1
                    continue

                if r1.reference_name == r2.reference_name:
                    if -1000 < r1.template_length < 1000:
                        read_count["WGS"] += 1
                    else:
                        read_count["HiC_same_contig"] += 1
                else:
                    read_count["HiC_diff_contig"] += 1

                r1_idx = self.ref_seq_idx_map[r1.reference_name]
                r2_idx = self.ref_seq_idx_map[r2.reference_name]
                self.contact_counter.add((r1_idx, r2_idx), 1)

        self.contact_map = self.contact_counter.get_coo()
        self.read_count = read_count

    def update_abundance(self, bam_file):
        for seq in self.ref_seq:
            seq.read_count = 0

        with ps.AlignmentFile(bam_file, 'rb', threads=8) as bam:
            for read in bam.fetch(until_eof=True):
                if read.is_unmapped or read.is_secondary or read.is_supplementary:
                    continue
                if read.mapping_quality < self.min_mapq:
                    continue
                if read.reference_name not in self.ref_seq_idx_map:
                    continue
                idx = self.ref_seq_idx_map[read.reference_name]
                self.ref_seq[idx].add_read_count()
        
        for seq in self.ref_seq:
            seq.calculate_abundance()
        
        for bin in self.bins:
            bin.calculate_abundance()

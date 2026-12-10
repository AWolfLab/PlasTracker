"""Make small PlasTracker example BAMs: subsampled, SEQ/QUAL/tags removed, clean header."""
import pysam, sys, time, zlib
mode, src, out, frac = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
b = pysam.AlignmentFile(src, 'rb')
so = 'queryname' if mode == 'hic' else 'coordinate'
desc = ('Hi-C pairs with mates on different contigs, %.0f%% subsample' if mode == 'hic'
        else 'primary mapped shotgun reads, %.0f%% subsample') % (frac * 100)
HDR = pysam.AlignmentHeader.from_dict({
    'HD': {'VN': '1.6', 'SO': so},
    'SQ': [{'SN': n, 'LN': l} for n, l in zip(b.references, b.lengths)],
    'PG': [{'ID': 'plastracker_example', 'PN': 'subsample.py',
            'DS': desc + '; SEQ, QUAL and tags removed; read names replaced'}]})
o = pysam.AlignmentFile(out, 'wb', header=HDR)
thr = int(frac * 2**32)
def keep(name): return zlib.crc32(name.encode()) < thr
def strip(r, name):
    a = pysam.AlignedSegment(HDR)
    a.query_name = name; a.flag = r.flag; a.reference_id = r.reference_id
    a.reference_start = r.reference_start; a.mapping_quality = r.mapping_quality
    a.cigartuples = r.cigartuples; a.next_reference_id = r.next_reference_id
    a.next_reference_start = r.next_reference_start; a.template_length = r.template_length
    return a
t = time.time(); n = kept = 0
prim = (r for r in b.fetch(until_eof=True)
        if not (r.is_unmapped or r.is_secondary or r.is_supplementary))
if mode == 'hic':
    prev = None
    for r in prim:
        if prev is not None and prev.query_name == r.query_name:
            n += 1
            if prev.reference_id != r.reference_id and keep(r.query_name):
                name = '%010x' % kept; kept += 1
                o.write(strip(prev, name)); o.write(strip(r, name))
            prev = None
        else:
            prev = r
else:
    for r in prim:
        n += 1
        if keep(r.query_name):
            o.write(strip(r, '%08x' % kept)); kept += 1
o.close()
print(mode, 'input', n, 'kept', kept, 'seconds', round(time.time() - t), 'DONE', flush=True)

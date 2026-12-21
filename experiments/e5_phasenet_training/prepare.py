import h5py
from common import PACK, PHASE, CACHE, NTRAIN, JOB, frozen, load, save, spec, verify, np, pd

PACK.mkdir(exist_ok=False)
manifest = load(CACHE)
sources = {key: verify(value) for key, value in manifest['sources'].items()}
assert manifest['sources']['hdf5']['sha256'] == frozen.HDF_SHA
assert manifest['sources']['metadata']['sha256'] == frozen.METADATA_SHA
assert manifest['sources']['paired']['sha256'] == frozen.PAIR_SHA
paired = pd.read_csv(sources['paired'], sep='\t', dtype={'record_id': str})
metadata = pd.read_csv(sources['metadata'], dtype={'trace_name':str,'source_id':str,'split':str}, low_memory=False)
frames, census = frozen.make_frames(metadata, pd.read_parquet(sources['records']), paired.copy())
assert census == manifest['S_census']
assert [census[role]['S_missing'] for role in frozen.COUNTS] == [39157,3421,3206]
assert paired.window_npts.eq(3001).all() and paired.crop_seed.eq(2026120601).all()
store = frozen.WaveStore(CACHE)
for arm in 'AB':
    pd.testing.assert_frame_equal(frames[arm], store.frames[arm], check_dtype=False)
train = np.flatnonzero(paired.partition == 'train')
select = np.flatnonzero(paired.partition == 'dev_select')
parent = paired.p_parent_sample.to_numpy(np.int64)
npts = paired.record_npts.to_numpy(np.int64)
assert (parent >= 2993).all() and (parent - 7 + 3001 <= npts).all()
bins = np.bincount((paired.A_p_sample.to_numpy()[train] - 300) // 200, minlength=12)
assert bins.tolist() == [7994]*5+[7993]*7
np.testing.assert_array_equal(paired.sort_values('record_id').B_p_sample, np.random.default_rng(2026120601).integers(7,2994,len(paired)))
expanded = frames['A'].iloc[select].copy().reset_index(drop=True)
expanded['window_start'] = paired.B_start.to_numpy()[select]
expanded['p_sample'] = paired.B_p_sample.to_numpy()[select]
expanded['p_rel_ns'] = expanded.reference_P_ns - expanded.trace_start_ns - expanded.window_start * 10_000_000
expanded['s_sample'] += frames['A'].window_start.to_numpy()[select] - expanded.window_start.to_numpy()
expanded['window_id'] = 'expanded|dev_select|' + expanded.record_id
expanded['cache_row'] = np.arange(len(select))
assert (expanded.p_rel_ns == expanded.p_sample * 10_000_000).all()
expanded.to_parquet(PACK / 'expanded.parquet', index=False)
train_slot = np.full(len(paired), -1)
train_slot[train] = np.arange(len(train))
select_slot = np.full(len(paired), -1)
select_slot[select] = np.arange(len(select))
union = np.empty((NTRAIN,3,5987),dtype='<f4')
validation = np.empty((len(select),3,3001),dtype='<f4')
refs = paired.record_id.str.extract(frozen.REF)
assert refs.notna().all().all() and refs[2].eq('3').all()
np.testing.assert_array_equal(refs[3].astype(int), npts)
starts = {arm:frames[arm].window_start.to_numpy() for arm in 'AB'}
expanded_start = expanded.window_start.to_numpy()
count = 0
with h5py.File(sources['hdf5'],'r') as hdf:
    for bucket, ids in refs.groupby(0).indices.items():
        dataset = hdf['data/'+bucket]
        slots = refs[1].to_numpy()[ids].astype(int)
        assert dataset.ndim == 3 and dataset.shape[1] == 3 and dataset.shape[2] >= npts[ids].max()
        assert slots.min() >= 0 and slots.max() < len(dataset) and len(set(slots)) == len(ids)
        for block in np.unique(slots//512):
            raw = dataset[block*512:(block+1)*512]
            for index in np.flatnonzero(slots//512 == block):
                row = ids[index]
                wave = np.asarray(raw[slots[index]%512,:,:npts[row]], dtype='<f4')
                for arm in 'AB':
                    start = starts[arm][row]
                    assert np.array_equal(wave[:,start:start+3001],store.arrays[arm][row])
                if train_slot[row] >= 0:
                    union[train_slot[row]] = wave[:,parent[row]-2993:parent[row]-7+3001]
                elif select_slot[row] >= 0:
                    slot = select_slot[row]
                    start = expanded_start[slot]
                    validation[slot] = wave[:,start:start+3001]
                count += 1
        print(bucket, count)
assert count == len(paired)
store.close()
for name, array in [('union', union), ('expanded',validation)]:
    for low in range(0,len(array),256):
        assert np.isfinite(array[low:low+256]).all()
    np.save(PACK / (name+'.npy'), array, allow_pickle=False)
save(PACK/'proof.json',dict(job=JOB, sources=manifest['sources'], S_census=census, bins=bins.tolist(),
    training_records=len(train), parents_verified=count, static_waveforms_matched=2*count,
    min_parent_p=int(parent.min()), min_right_margin_at_p7=int((npts-parent+7-3001).min()),
    min_left_margin_at_p2993=int((parent-2993).min()), all_positions_feasible=True,
    changed_validation_starts=int((expanded_start != starts['A'][select]).sum()),
    union_interval='[parent_P - 2993, parent_P - 7 + 3001)',
    files={name:spec(PACK/name) for name in ['union.npy','expanded.npy','expanded.parquet']}))

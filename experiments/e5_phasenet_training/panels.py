import hashlib
from common import ROOT, PHASE, CACHE, JOB, np, pd, load, save, spec, sha, verify, frozen

E7 = ROOT.parent/'E7'
JOINT = ROOT.parents[1]/'JEPA_esin_joint_20261217'
DETAIL = {'CRLBD_A':PHASE/'detail/CRLBD_windows_A.parquet','CRLBD_B':PHASE/'detail/CRLBD_windows_B.parquet',
          'BR':PHASE/'detail/BR_windows.parquet','CEED':PHASE.parent/'ceed_compute/CEED_windows.parquet',
          'PNSN':JOINT/'inputs/PNSN_windows.parquet','BR_dense':JOINT/'replay_1329089/replay_inputs/BR_dense_windows.parquet'}
COUNTS = dict(CRLBD_A=7979,CRLBD_B=7979,BR=11640,CEED=141842,PNSN=71508,BR_dense=37715)


def order(frame):
    return hashlib.sha256(('\n'.join(frame.window_id.astype(str))+'\n').encode()).hexdigest()


def detail(panel):
    frame = pd.read_parquet(DETAIL[panel]).reset_index(drop=True)
    assert frame.window_id.is_unique and len(frame)==COUNTS[panel]
    assert frame[['event_id','station_id','record_id','window_id']].notna().all().all()
    np.testing.assert_array_equal(frame.reference_P_ns-frame.core_start_ns,frame.p_rel_ns)
    assert frame.p_rel_ns.between(70000000,29930000000).all()
    return frame


def prepare_dense():
    path = ROOT/'dense'
    path.mkdir(exist_ok=False)
    source = ROOT.parents[2]/'jepa_exp110_brazil_br_20261212'
    assert sha(DETAIL['BR_dense'])=='63dac71e28659d32b75fb5ae3a5824a8394bc5fc031960a21615d3e7e8399650'
    dense = detail('BR_dense')
    fixed = detail('BR')
    parents = pd.read_csv(source/'data/DENSE_OFFSET_PARENT_SUBSET.tsv',sep='\t').set_index('parent_id').loc[dense.record_id]
    for field in ['shard_file','shard_index','event_id']:
        np.testing.assert_array_equal(parents[field],dense[field])
    np.testing.assert_array_equal(parents.p_pick_utc_ns,dense.reference_P_ns)
    np.testing.assert_array_equal(np.rint((dense.reference_P_ns.to_numpy()-parents.start_utc_ns.to_numpy()-np.rint(dense.target_offset_s.to_numpy()*1e9))/1e7),dense.window_start)
    fixed_raw = np.load(verify(load(PHASE/'br/BR.json')['waves']),mmap_mode='r')
    waves = np.empty((len(dense),3,3001),dtype='<f4')
    sources = []
    for name in sorted(set(fixed.shard_file)|set(dense.shard_file)):
        asset = source/name
        sources.append(spec(asset))
        with np.load(asset,allow_pickle=False) as shard:
            raw, offsets = shard['waveforms_zne'], shard['sample_offsets']
            times, lengths = shard['start_utc_ns'],shard['n_samples']
            for table in [dense,fixed]:
                for row in table.loc[table.shard_file==name].itertuples():
                    slot = row.shard_index
                    start = row.window_start
                    assert 0<=start<=lengths[slot]-3001 and offsets[slot+1]-offsets[slot]==lengths[slot]
                    assert times[slot]+start*10000000==row.core_start_ns
                    low = offsets[slot]+start
                    wave = raw[:,low:low+3001]
                    if table is dense:
                        waves[row.Index] = wave
                    else:
                        assert np.array_equal(wave,fixed_raw[row.Index])
    assert np.isfinite(waves).all() and (np.ptp(waves,axis=-1)>0).all()
    np.save(path/'waves.npy',waves)
    save(path/'proof.json',dict(job=JOB,ordered_ids=order(dense),detail=spec(DETAIL['BR_dense']),sources=sources,
                                fixed_windows_matched=len(fixed),windows=len(dense),waves=spec(path/'waves.npy')))


def raw_panel(panel,frame):
    if panel.startswith('CRLBD'):
        arm = panel[-1]
        item = load(CACHE)['artifacts'][arm]
        aligned = frozen.aligned_rows(PHASE/'detail',panel,pd.read_parquet(verify(item['rows'])))
        assert order(aligned)==order(frame)
        return np.load(item['waves']['path'],mmap_mode='r')[aligned.cache_row.to_numpy()]
    if panel=='BR':
        metadata = load(PHASE/'br/BR.json')
        assert metadata['channel_order']=='ZNE' and frozen.order_sha(frame)==metadata['order_sha256']
        path = verify(metadata['waves'])
    elif panel=='BR_dense':
        metadata = load(ROOT/'dense/proof.json')
        assert metadata['ordered_ids']==order(frame) and verify(metadata['detail'])==DETAIL[panel]
        path = verify(metadata['waves'])
    else:
        metadata = load(E7/f'{panel}_input.json')
        path = E7/f'{panel}_raw.npy'
        assert metadata['status']=='PASS' and metadata['layout']=='ZNE fp32 3x3001 100 Hz'
        assert metadata['detail']==sha(DETAIL[panel]) and metadata['ordered_ids']==order(frame)
        assert metadata['raw_sha256']==sha(path) and metadata['windows']==len(frame)
    return np.load(path,mmap_mode='r')


if __name__=='__main__':
    prepare_dense()

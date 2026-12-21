import os
import numpy as np
import pandas as pd

from assets import E7, OLD, PHASE, DETAILS, MODELS, detail, read, save, sha, order, prob_path
from windowing import analysis

KEYS = ['window_id','record_id','event_id','station_id','p_rel_ns','p_rel_s','bin','weight']
RANGES = [('7_2993',7,2994),('0_3000',0,3001)]


def decode(panel):
    external = panel in ('CEED','PNSN')
    frame = detail(panel)
    count = len(frame)
    weights = analysis.hierarchical_weights(frame)
    np.testing.assert_allclose(frame.weight,weights,atol=1e-14,rtol=0)
    if external:
        source = read(E7/f'{panel}_input.json')
        assert order(frame)==source['ordered_ids'] and sha(DETAILS[panel])==source['detail']
    results = {field:frame[field] for field in KEYS}
    curves = {}
    for model in MODELS:
        directory = PHASE/'eval'/model
        if external:
            receipt = read(E7/f'{model}.json')
            assert receipt['status']=='PASS' and receipt['model']==model
            pin = receipt['files'][panel]
            path = prob_path(panel,model)
            assert str(path)==pin['path'] and count==pin['rows']
        else:
            ref = read(directory/'inference.json')
            assert ref['status']=='COMPLETE' and ref['protocol']['labels']=='NPS'
            assert ref['panels'][panel]['detail_sha256']==sha(DETAILS[panel])
            path = directory/f'{panel}_probabilities.npy'
            pin, = [item for item in ref['outputs'] if item['path']==str(path)]
            gold = pd.read_parquet(directory/f'{panel}_decoders.parquet')
            for field in KEYS[:3]:
                np.testing.assert_array_equal(frame[field],gold[field])
        assert path.stat().st_size==pin['bytes'] and sha(path)==pin['sha256']
        curves[model]=pin
        source = np.load(path,mmap_mode='r',allow_pickle=False)
        assert source.dtype==np.float32 and source.shape==((count,3001) if external else (count,3,3001))
        scores = source if external else source[:,1,:]
        for suffix,low,high in RANGES:
            picks = np.empty(count,dtype=np.int64)
            peaks = np.empty(count,dtype=np.float32)
            for start in range(0,count,1024):
                segment = slice(start,start+1024)
                batch = scores[segment,low:high]
                assert np.isfinite(batch).all() and (batch>=0).all() and (batch<=1).all()
                picks[segment] = low+batch.argmax(axis=1)
                peaks[segment] = batch.max(axis=1)
                np.testing.assert_array_equal(peaks[segment], scores[segment][np.arange(len(batch)),picks[segment]])
            errors = np.abs(picks*10000000-frame.p_rel_ns.to_numpy(np.int64))
            results[f'{model}_pred_sample_{suffix}'] = picks.astype(np.int16)
            results[f'{model}_pred_s_{suffix}'] = picks/100
            results[f'{model}_peak_prob_{suffix}'] = peaks
            results[f'{model}_abs_err_{suffix}_s'] = errors/1e9
            if not external:
                np.testing.assert_array_equal(gold['P_argmax_restricted' if low else 'P_argmax_full'],picks)
        detected = peaks>=np.float32(.30)
        results[f'{model}_detected_030'] = detected
        results[f'{model}_pred_s_thr030'] = np.where(detected,picks/100,np.nan)
        if not external:
            np.testing.assert_array_equal(gold.P_threshold,np.where(detected,picks,-1))
            np.testing.assert_array_equal(gold.P_max_probability,peaks)
        source._mmap.close()
        print(panel,model,count,int(detected.sum()),flush=True)
    path = (E7/'out' if external else E7)/f'E7_phasenet_{panel}_predictions.parquet'
    output = pd.DataFrame(results)
    output.to_parquet(path,index=False,compression='zstd')
    pd.testing.assert_frame_equal(pd.read_parquet(path),output.reset_index(drop=True),check_exact=True)
    save(E7/f'{panel}_replay.json',dict(status='PASS',panel=panel,job=os.environ['SLURM_JOB_ID'],windows=count,
        records=frame.record_id.nunique(),events=frame.event_id.nunique(),stations=frame.station_id.nunique(),
        detail=sha(DETAILS[panel]),order=order(frame),weight_sum=float(frame.weight.sum()),curves=curves,
        prediction_path=str(path),prediction_sha256=sha(path),prior_decoders_checked=not external))


if __name__=='__main__':
    if 'SLURM_ARRAY_TASK_ID' in os.environ:
        decode(list(DETAILS)[int(os.environ['SLURM_ARRAY_TASK_ID'])])
    else:
        for name in ['CRLBD_A','CRLBD_B','BR']:
            decode(name)

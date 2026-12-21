import sys
from common import (ROOT, PHASE, JOB, THREADS, SEEDS, frozen, trainpath, checkpoint,
                    np, torch, pd, sha, spec, load, save, verify)
from panels import E7, DETAIL, order, detail, raw_panel

RULES = ('restricted_A','expanded_B')
BASE = ('CRLBD_A','CRLBD_B','BR')
FIELDS = ['P_argmax_restricted','P_argmax_full','P_threshold','P_max_probability']


def selection(regime,arm,seed):
    folder = trainpath(regime,arm,seed) if regime=='Dynamic' else ROOT/'static'/arm/f'seed{seed}'
    value = load(folder/'selection.json')
    assert (value['regime'],value['arm'],value['seed'])==(regime,arm,seed)
    history = load(verify(value['history']))
    assert len(history)==40
    for rule, item in value['choices'].items():
        assert item['epoch']==1+np.argmin([row[f'val_{rule}_MAE_s'] for row in history])
        assert item['val']==history[item['epoch']-1][f'val_{rule}_MAE_s']
        assert verify(item['checkpoint'])==trainpath(regime,arm,seed)/f"epoch-{item['epoch']:03d}.pt"
    return value


def static_reference(panel,arm,seed,frame):
    if panel in BASE:
        folder = PHASE/'eval'/f'{arm}_{seed}'
        receipt = load(folder/'inference.json')
        item = next(item for item in receipt['outputs'] if item['path'].endswith(panel+'_decoders.parquet'))
        record = pd.read_parquet(verify(item))
        assert order(record)==order(frame)
        return record[FIELDS].to_dict('list'),item
    if panel in ['CEED','PNSN'] and (E7/f'{arm}_{seed}.json').exists():
        receipt = load(E7/f'{arm}_{seed}.json')
        assert receipt['status']=='PASS' and receipt['model']==f'{arm}_{seed}'
        item = receipt['files'][panel]
        assert item['rows']==len(frame)
        return np.load(verify(item),mmap_mode='r'),item
    return None,None


@torch.inference_mode()
def evaluate(model, raw, ref):
    assert raw.dtype==np.float32 and raw.shape[1:]==(3,3001)
    predictions = {key:[] for key in FIELDS}
    for low in range(0,len(raw),64):
        batch = torch.from_numpy(np.array(raw[low:low+64],copy=True))
        prob = model(model.annotate_batch_pre(batch,{})).numpy()
        decoded = frozen.decode(prob)
        if isinstance(ref,np.ndarray):
            saved = ref[low:low+64]
            assert np.max(np.abs(prob[:,1]-saved)) < 1e-6
            np.testing.assert_array_equal(7+saved[:,7:2994].argmax(1),decoded[FIELDS[0]])
            np.testing.assert_array_equal(saved.argmax(1),decoded[FIELDS[1]])
            np.testing.assert_array_equal(np.where(saved.max(1)>=.30,saved.argmax(1),-1),decoded[FIELDS[2]])
        for key in FIELDS:
            predictions[key].append(decoded[key])
    result = {key:np.concatenate(parts) for key,parts in predictions.items()}
    if isinstance(ref,dict):
        for key in FIELDS:
            np.testing.assert_array_equal(result[key],ref[key])
    return result


def score(regime, arm, seed):
    frozen.configure('cpu',THREADS)
    for policy in 'AB':
        for run in SEEDS:
            selection(regime,policy,run)
    selected = selection(regime,arm,seed)
    dest = ROOT/'eval'/f'{regime}_{arm}_{seed}'/JOB
    dest.mkdir(parents=True,exist_ok=False)
    records = []
    cache = {}
    for rule in RULES:
        epoch = selected['choices'][rule]['epoch']
        state = checkpoint(trainpath(regime,arm,seed),epoch)
        assert state['arm']==arm and state['seed']==seed
        model = frozen.new_model().eval()
        model.load_state_dict(state['model'],strict=True)
        for panel in (DETAIL if rule==RULES[0] else BASE):
            if (epoch,panel) not in cache:
                frame = detail(panel)
                reference,item = static_reference(panel,arm,seed,frame) if regime=='Static' and rule==RULES[0] else (None,None)
                raw = raw_panel(panel,frame)
                assert len(raw)==len(frame)
                predictions = evaluate(model,raw,reference)
                path = dest/f'{panel}_epoch{epoch}.npz'
                np.savez_compressed(path,**predictions)
                cache[epoch,panel] = dict(panel=panel,epoch=epoch,predictions=spec(path),reference=item,
                                          windows=len(frame),ordered_ids=order(frame),detail=spec(DETAIL[panel]))
                print(regime,arm,seed,rule,panel,epoch,len(raw),flush=True)
                del reference,raw
            records.append(dict(rule=rule,**cache[epoch,panel]))
    assert len(records)==9
    save(dest/'receipt.json',dict(job=JOB,selection=selected,records=records))
    save(dest.parent/'complete.json',spec(dest/'receipt.json'))


if __name__=='__main__':
    score(sys.argv[1],sys.argv[2],int(sys.argv[3]))

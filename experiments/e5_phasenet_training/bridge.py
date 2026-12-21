from argparse import Namespace
from common import ROOT, CACHE, JOB, THREADS, checkpoint, trainpath, state_hash, frozen, save, torch, digest

assert THREADS == 32
frozen.configure('cpu',THREADS)
store = frozen.WaveStore(CACHE,'cpu','both')
args = Namespace(out=ROOT/'bridge'/JOB, cache=CACHE, device='cpu', resume=False)
seed = 20261106
factory = frozen.new_model


def instantiate():
    global initial
    start = digest(torch.get_rng_state().numpy())
    model = factory()
    initial = state_hash(model.state_dict())
    save(args.out/'init.json',dict(before=start,after=digest(torch.get_rng_state().numpy()),model=initial))
    print('initial',initial)
    return model


class Replayed(Exception):
    pass


def compare(path, payload):
    original = checkpoint(trainpath('Static','A',seed),1)
    assert payload['epoch'] == 1 and payload['context'] == original['context']
    before, after = original['history'][0], payload['history'][0]
    save(args.out/'comparison.json',dict(before=before,after=after,initial=initial,
         torch_rng_equal=torch.equal(payload['torch_rng'],original['torch_rng']),reference=state_hash(original['model']),actual=state_hash(payload['model'])))
    print(before,after)
    for key in before.keys()-{'seconds'}:
        assert before[key] == after[key], (key,before[key],after[key])
    torch.testing.assert_close(payload['model'], original['model'], rtol=0, atol=0)
    torch.testing.assert_close(payload['optimizer'], original['optimizer'], rtol=0, atol=0)
    assert payload['numpy_rng'] == original['numpy_rng'] and torch.equal(payload['torch_rng'], original['torch_rng'])
    proof = dict(job=JOB, initial_sha256=initial, reference=state_hash(original['model']),
                 replay=state_hash(payload['model']), original=before, actual=after,
                 model_optimizer_rng_exact=True, arm='A', seed=seed)
    save(ROOT/'bridge'/JOB/'proof.json',proof)
    print(proof)
    raise Replayed


frozen.new_model = instantiate
frozen.save_checkpoint = compare
try:
    frozen.train_one(store,'A',seed,args)
except Replayed:
    store.close()
    save(ROOT/'bridge.json',frozen.spec(ROOT/'bridge'/JOB/'proof.json'))

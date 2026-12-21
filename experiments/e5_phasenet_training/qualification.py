from common import (ROOT, PHASE, CACHE, JOB, THREADS, SEEDS, checkpoint, trainpath, state_hash, frozen,
                    save, load, torch, np, pd, digest, verify)

assert THREADS==32
frozen.configure('cpu',THREADS)
assert torch.backends.cpu.get_cpu_capability()=='AVX2'
prior = load(ROOT/'bridge/1428406/comparison.json')
assert prior['torch_rng_equal'] and prior['before']['train_order_sha256']==prior['after']['train_order_sha256']
initial = {}
checks = []
data = load(CACHE)['artifacts']['A']
frame = pd.read_parquet(verify(data['rows']))
raw = np.load(data['waves']['path'],mmap_mode='r')
audit = frozen.aligned_rows(PHASE/'detail','CRLBD_A',frame)
inputs = torch.from_numpy(raw[audit.cache_row.to_numpy()[:64]])
for seed in SEEDS:
    for arm in 'AB':
        torch.manual_seed(seed)
        model = frozen.new_model()
        identity = state_hash(model.state_dict())
        assert initial.setdefault(str(seed),identity)==identity
        if seed==SEEDS[0]:
            assert identity==prior['initial']
        folder = trainpath('Static',arm,seed)
        old = checkpoint(folder,1)
        assert torch.equal(old['torch_rng'],torch.get_rng_state())
        chosen = load(folder/'selection.json')
        model.load_state_dict(checkpoint(folder,chosen['best_epoch'])['model'])
        model.eval()
        with torch.inference_mode():
            actual = model(model.annotate_batch_pre(inputs.clone(),{})).numpy()
        original = np.load(PHASE/f'eval/{arm}_{seed}/CRLBD_A_probabilities.npy',mmap_mode='r')[:64]
        assert np.array_equal(actual,original)
        checks.append(dict(seed=seed,arm=arm,initialization_rng_matches_epoch1=True,exact_NPS_replay_windows=64,probability_hash=digest(actual)))
        print(checks[-1])
save(ROOT/'qualification.json',dict(job=JOB,initial=initial,checks=checks,first_epoch_bitwise=False,
     replay_failure_jobs=[1427581,1428406],replay_1_MAE_s=0.4252653344582396,replay_2=prior,
     scope='Same comp/venv/AVX2/threads; reproducible initial states and exact frozen-model output checks. Epoch-1 training equality FAILED, not a bitwise training replication.'))

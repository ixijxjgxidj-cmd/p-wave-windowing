import hashlib
from itertools import product
from common import (ROOT, PHASE, CACHE, JOB, PACK, STATIC, SEEDS, NTRAIN, frozen, load, save, sha,
                    spec, verify, np, pd, torch, trainpath, checkpoint, digest, state_hash)
from evaluate import selection, RULES
from learning import draw


def audit():
    out = ROOT/'audit'/JOB
    out.mkdir(parents=True,exist_ok=False)
    proof = load(PACK/'proof.json')
    qualification = load(ROOT/'qualification.json')
    assert proof['static_waveforms_matched']==224412 and proof['training_records']==NTRAIN
    assert proof['all_positions_feasible'] and proof['changed_validation_starts']==8302
    raw = pd.read_csv(verify(proof['sources']['paired']),sep='\t')
    raw = raw[raw.partition.eq('train')]
    parent = raw.p_parent_sample.to_numpy(np.int64)
    lengths = raw.record_npts.to_numpy(np.int64)
    assert raw.record_id.is_unique and len(raw)==NTRAIN
    exposure, validation, checkpoints, histogram, runs = [], [], [], [], []
    maximum = 0.
    for regime,arm,seed in product(['Static','Dynamic'],'AB',SEEDS):
        selected = selection(regime,arm,seed)
        folder = trainpath(regime,arm,seed)
        history = load(verify(selected['history']))
        reference = load(trainpath('Static',arm,seed)/'history.json')
        environment = load(ROOT/'runtime'/selected['job']/'run.json')
        assert environment['completed'] and environment['env']['SLURM_JOB_PARTITION']=='comp'
        if regime=='Dynamic':
            assert environment['env']['SLURM_CPUS_PER_TASK']=='32'
        runs.append(dict(regime=regime,arm=arm,seed=seed,choices=selected['choices'],job=selected['job'],
                         node=environment['node'],cpu=environment['cpu'],runtime=spec(ROOT/'runtime'/selected['job']/'run.json')))
        seen = np.zeros((NTRAIN,2994),dtype=bool)
        counts = np.zeros(3001,dtype=np.int64)
        distinct = 0
        assert len(list(folder.glob('epoch-*.pt')))==40
        for epoch,row in enumerate(history,1):
            assert row['epoch']==epoch and row['seed']==seed and row['arm']==arm
            path = folder/f'epoch-{epoch:03d}.pt'
            seal = load(path.with_suffix('.pt.seal.json'))
            assert verify(seal)==path
            checkpoints.append(dict(regime=regime,arm=arm,seed=seed,epoch=epoch,**seal))
            validation.append(dict(regime=regime,**{field:row[field] for field in ['arm','seed','epoch','train_loss','val_restricted_A_MAE_s','val_expanded_B_MAE_s']}))
            if regime=='Static':
                assert row['val_restricted_A_MAE_s']==reference[epoch-1]['select_event_equal_mae_s']
                positions = raw[arm+'_p_sample'].to_numpy(np.int64)
            else:
                positions = np.load(folder/f'positions-{epoch:03d}.npy').astype(np.int64)
                np.testing.assert_array_equal(positions,draw(arm,seed,epoch,proof['bins']))
                assert row['train_order_sha256']==reference[epoch-1]['train_order_sha256']
                assert row['n_train_windows']==NTRAIN and row['optimizer_steps']==1499
                starts = parent-positions
                assert (starts>=0).all() and (starts+3001<=lengths).all()
                assert row['window_start_sha256']==digest(starts.astype('<i8'))
                assert row['min_left_margin']==starts.min() and row['min_right_margin']==(lengths-starts-3001).min()
                assert positions.min()>=(300 if arm=='A' else 7) and positions.max()<=(2699 if arm=='A' else 2993)
                keys = (np.arange(NTRAIN),positions)
                distinct += int(np.count_nonzero(~seen[keys]))
                seen[keys] = True
                assert distinct==row['unique_crops_cumulative']
                inside = np.count_nonzero((positions>=300)&(positions<2700))
                assert row['n_interior_windows']==inside
                bins = np.histogram(positions[positions<2700],bins=np.arange(300,2701,200))[0]
                assert bins.tolist()==[row[f'p_bin_{index:02d}'] for index in range(12)]
                assert bins.min()==row['12_bin_min_count'] and bins.max()==row['12_bin_max_count']
                seconds = positions/100
                other = dict(interior_fraction=inside/NTRAIN,leading_fraction=(seconds<3).mean(),trailing_fraction=(seconds>=27).mean(),
                             mean_p_s=seconds.mean(),std_p_s=seconds.std(),median_p_s=np.median(seconds),
                             unique_crops_cumulative_fraction=distinct/(NTRAIN*epoch))
                maximum = max(maximum,max(abs(row[field]-expected) for field,expected in other.items()))
                assert maximum<2e-12
                exposure.append(row)
            counts += np.bincount(positions,minlength=3001)
        if regime=='Dynamic':
            assert seen.sum()==distinct
            final = checkpoint(folder,40)
            assert final['history']==history and final['context']['initial_sha256']==qualification['initial'][str(seed)]
            assert final['best_epoch']==selected['choices']['restricted_A']['epoch']
            assert final['context']['parent_proof_sha256']==sha(PACK/'proof.json')
            assert final['context']['source_sha256']==sha(ROOT/'learning.py')
        assert counts.sum()==NTRAIN*40
        for index,value in enumerate(counts):
            histogram.append(dict(regime=regime,arm=arm,seed=seed,p_sample=index,windows=value))
        print(regime,arm,seed,selected['choices']['restricted_A']['epoch'],selected['choices']['expanded_B']['epoch'])
    assert len(exposure)==240 and len(checkpoints)==len(validation)==480
    for name,table in [('epoch_exposure_statistics',exposure),('validation_curves',validation),('checkpoint_manifest',checkpoints),('position_histogram',histogram)]:
        pd.DataFrame(table).to_csv(out/f'E5_{name}.csv',index=False)
    config = dict(experiment='EXP-116 E5/E4',reference='EXP-113',protocol=frozen.PROTOCOL,
        calibration=qualification,platform=load(ROOT/'runtime'/qualification['job']/'run.json'),
        static_submission=spec(PHASE/'train_1322589_submitted.slurm'),static_ledger=spec(PHASE/'train/selections.json'),
        static_nodes=[load(PHASE/f'lifecycle/train_{arm}_{seed}.created.json')['hostname'] for arm,seed in product('AB',SEEDS)],
        cache=spec(CACHE),source=spec(frozen.__file__),parent_proof=proof,runs=runs,
        sample_scheme=dict(order='PCG64(seed).permutation(train_indices) sequential; all 240 hashes match EXP-113',
            sampler='Independent NumPy PCG64([seed, epoch_1_based, ord(arm)]) each epoch. Sampling with replacement across epochs.',
            A='Uniform permutation of EXP-113 bin capacities 7994 x 5, 7993 x 7; independent uniform integer within 200-sample bin, positions 300..2699.',
            B='Independent discrete uniform 7..2993 inclusive for every training record.',
            no_padding='max(7,P+3001-npts) <= q <= min(2993,P); entire interval feasible for all records. Start=P-q. Audited every saved start and matched every static waveform.',
            diversity='Distinct record/start pairs through epoch e divided by 95921*e; population standard deviation (ddof=0).',
            S='Crop-relative S = q + S_parent - P_parent. All annotated S retained, including Gaussian tails; NaN S marginalized.'),
        selection='Both dev_select panels use the same 8306 records. B rebuilt using paired.tsv.gz B_start, not the A-substituted EXP-113 B cache. Minimize event-equal MAE using 7..2993; first tie. Primary A, sensitivity B.',
        proof_totals=dict(unique_training_records_per_epoch=NTRAIN,epochs_checked=240,positions_replayed=240*NTRAIN,
            violations=0,static_checkpoints_verified=240,dynamic_checkpoints_verified=240,max_abs_exposure_difference=maximum,
            minimum_left_margin=min(row['min_left_margin'] for row in exposure),minimum_right_margin=min(row['min_right_margin'] for row in exposure)),
        dense_proof=load(ROOT/'dense/proof.json'),source_files=[spec(path) for path in sorted(ROOT.glob('*.py'))+sorted(ROOT.glob('*.sh'))])
    save(out/'E5_static_dynamic_training_config.json',config)
    save(ROOT/'audited.json',dict(job=JOB,files=[spec(path) for path in out.iterdir()]))


if __name__=='__main__':
    audit()

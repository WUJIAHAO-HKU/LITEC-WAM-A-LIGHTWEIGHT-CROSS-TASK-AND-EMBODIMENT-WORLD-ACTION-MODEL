from types import SimpleNamespace
import torch
from train_tape_isolated_adapter import augmented_training_pairs, RATE_AUGMENTATIONS


def test_purging():
    labels=torch.tensor([0,0,0,0,0,1,1,1,0,0,0,0,0])
    data=SimpleNamespace(h=2,episodes=[{'frame_split':labels}])
    def plan(t):return {'state':[t-1,t],'camera':[[t-1,t],[t-1,t]]}
    temporal=SimpleNamespace(plans={'extra':{(0,t):plan(t) for t in [2,3,8,10]}})
    assert augmented_training_pairs(data,temporal,'extra')==[(0,2),(0,10)]
    temporal.plans['extra']={(0,2):{'state':[1,2],'camera':[[1,3],[1,2]]}}
    try:augmented_training_pairs(data,temporal,'extra')
    except RuntimeError:pass
    else:raise AssertionError('Future input was not rejected')
    assert all(v[:2] not in [(6.5,9.),(9.,7.5)] for v in RATE_AUGMENTATIONS.values())
    assert len({v[3] for v in RATE_AUGMENTATIONS.values()})==len(RATE_AUGMENTATIONS)


if __name__=='__main__':
    test_purging();print('PASS: purged training-only windows, no future inputs, distinct augmentation seeds/rates')

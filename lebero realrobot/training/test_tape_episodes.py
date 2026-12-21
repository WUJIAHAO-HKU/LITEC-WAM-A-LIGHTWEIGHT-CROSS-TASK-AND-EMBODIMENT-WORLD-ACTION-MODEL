import unittest
from types import SimpleNamespace
import torch
from multitask_wam import MultiTaskWAM
from multitask_data import RealDataset
from so101_wam import SparseRouteWAM
from train_tape_episodes import episode_pairs, evaluate


class TapeEpisodeTests(unittest.TestCase):
    def test_same_task_multiple_episodes_are_not_merged_or_omitted(self):
        torch.set_num_threads(1)
        data = RealDataset.__new__(RealDataset)
        data.c, data.h, data.device = 5, 8, torch.device('cpu')
        data.episodes = [
            {'recording':f'episode{i}', 'task_id':1, 'visual':torch.randn(22, 2, 32),
             'state':torch.randn(22, 12)*.1, 'action':torch.randn(22, 12)*.1}
            for i in range(3)]
        train, held = episode_pairs(data, [0, 1]), episode_pairs(data, [2])
        self.assertFalse(set(train) & set(held))
        self.assertEqual(len(train), 20)
        self.assertTrue(all(i != 2 for i, _ in train))
        model = MultiTaskWAM(SparseRouteWAM(hidden=32, experts=4, top_k=2, use_wrist=True), rank=8)
        result = evaluate(model, data, [0, 1])
        self.assertEqual(set(result), {'episode0', 'episode1', 'macro'})
        self.assertEqual(result['episode0']['windows'], 10)
        self.assertEqual(result['episode1']['windows'], 10)


if __name__ == '__main__':
    unittest.main()

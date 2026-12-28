"""The torch-free validation loss the TPU job computes from MaxText weights equals our trainer's, source by source."""

from dataclasses import replace
import unittest

import jax
import numpy as np
import torch

from storygpt.jax_eval import model_params, source_losses
from storygpt.maxtext import to_state_dict
from storygpt.model import StoryGPT, summed_loss
from storygpt.tokenizer import END, PAD
from tests.test_v3_maxtext import TINY, random_params, shape_of

jax.config.update("jax_default_matmul_precision", "highest")


def rows(rng, count, length):
    batch = rng.integers(4, TINY.vocab_size, (count, length)).astype("<u2")
    batch[:, 7] = END
    batch[::2, 15] = END
    batch[::2, 16:] = PAD
    return batch


class SourceLossTests(unittest.TestCase):
    def test_matches_the_trainer_per_source(self):
        rng = np.random.default_rng(3)
        sources = {"alpha": rows(rng, 5, TINY.context + 1), "beta": rows(rng, 2, TINY.context + 1)}
        for config in (TINY, replace(TINY, tied=False)):
            params = random_params(config, seed=4)
            model = StoryGPT(config)
            model.load_state_dict(to_state_dict(params, config))
            result = source_losses(params, shape_of(config), sources, batch=2)
            for name, batch in sources.items():
                with torch.no_grad():
                    loss, count = summed_loss(model, torch.from_numpy(batch.astype(np.int64)), documents=True)
                with self.subTest(tied=config.tied, source=name):
                    self.assertAlmostEqual(result[name], (loss / count).item(), places=4)
            self.assertAlmostEqual(result["mean_loss"], (result["alpha"] + result["beta"]) / 2)


class ParamsTests(unittest.TestCase):
    def test_takes_the_weights_not_the_optimizer_moments(self):
        weights = random_params(TINY)
        state = {"step": 7, "opt_state": [{"mu": weights, "nu": weights}], "params": weights}
        self.assertIs(model_params(state), weights)
        self.assertIs(model_params({"params": {"params": weights["params"], "other": 1}})["params"],
                      weights["params"])

    def test_refuses_a_tree_without_weights(self):
        with self.assertRaisesRegex(ValueError, "token_embedder"):
            model_params({"opt_state": {}, "step": 1})


if __name__ == "__main__":
    unittest.main()

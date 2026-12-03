"""Boundary checks for teaching code; these do not reproduce paper scores."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from examples.workshops2026.contracts import (fit_mfr, predict_mfr,
    normalization_scores, read_aligned_tsv)
from examples.workshops2026.neural import (CharCNN, DifficultyRegressor,
    CharTransducer, DialectClassifier, greedy_decode)

torch.set_num_threads(1)
torch.manual_seed(42)
rows = read_aligned_tsv('head\theadache\nache\t\nima\ti am going to\n\n')
assert rows[0]['norm'] == ['headache', '', 'i am going to']
lexicon = fit_mfr(rows)
assert predict_mfr(rows[0]['raw'], lexicon) == rows[0]['norm']
assert predict_mfr(['unseen'], lexicon) == ['unseen']
assert normalization_scores([['x','a','b','c']], [['y','a','z','c']],
                            [['wrong','broken','z','c']]) == {
    'TP':1,'FP':1,'FN':1,'TN':1,'ERR':0.0,'accuracy':0.5}
assert normalization_scores([['x']], [['x']], [['x']])['ERR'] is None
for raw,gold,pred in [([['a','b']],[['a']],[['a']]), ([['a']],[['a']],[])]:
    try:
        normalization_scores(raw,gold,pred)
        raise AssertionError('Lost alignment was accepted')
    except ValueError:
        pass

char_ids = torch.tensor([[2,3,4],[5,6,0]])
padded_chars = torch.nn.functional.pad(char_ids,(0,5))
chars = CharCNN(32).eval()
torch.testing.assert_close(chars(char_ids), chars(padded_chars))
difficulty = DifficultyRegressor(32).eval()
numeric = torch.randn(2,8)
torch.testing.assert_close(difficulty(char_ids,numeric), difficulty(padded_chars,numeric))
difficulty.train()
difficulty(char_ids,numeric).square().mean().backward()
for branch in [difficulty.chars.embedding, difficulty.numeric[0], difficulty.head[-1]]:
    assert branch.weight.grad is not None and branch.weight.grad.abs().sum() > 0

transducer = CharTransducer(32).eval()
source = torch.tensor([[6,7,8],[9,10,0]])
target = torch.tensor([[2,11,12],[2,13,14]])
changed_future = target.clone();changed_future[:,-1] = 19
torch.testing.assert_close(transducer(source,target)[:,:2],
                          transducer(source,changed_future)[:,:2],atol=2e-6,rtol=2e-5)
torch.testing.assert_close(transducer(source,target),
                          transducer(torch.nn.functional.pad(source,(0,4)),target),
                          atol=2e-6,rtol=2e-5)
transducer.train()
torch.nn.functional.cross_entropy(transducer(source,target).transpose(1,2),
                                  torch.tensor([[11,12,3],[13,14,3]])).backward()
assert transducer.embedding.weight.grad.abs().sum() > 0

class AlwaysEOS(torch.nn.Module):
    def forward(self,source,target):
        output = torch.zeros(source.size(0),target.size(1),32)
        output[...,3] = 10
        return output
assert greedy_decode(AlwaysEOS(),source).tolist() == [[2,3],[2,3]]

dialect = DialectClassifier(64,32,8).eval()
words = torch.tensor([[2,3,4],[5,6,0]])
lengths = torch.tensor([3,2])
torch.testing.assert_close(dialect(words,lengths,char_ids),
                          dialect(torch.nn.functional.pad(words,(0,6)),lengths,padded_chars))
dialect.train()
torch.nn.functional.cross_entropy(dialect(words,lengths,char_ids),torch.tensor([0,3])).backward()
assert dialect.sequence.weight_ih_l0.grad.abs().sum() > 0
assert dialect.characters.embedding.weight.grad.abs().sum() > 0
assert all(torch.isfinite(p.grad).all() for p in dialect.parameters() if p.grad is not None)
print('PASS: alignment/split/merge/empty output; ERR edge cases; padding invariance; causal decoding; branch gradients; EOS termination.')

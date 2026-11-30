from tokenizers import Tokenizer, models, trainers, pre_tokenizers
corpus=['battery life is good','screen is dim','battery is not good']
tok=Tokenizer(models.BPE(unk_token='[UNK]'))
tok.pre_tokenizer=pre_tokenizers.Whitespace()
tok.train_from_iterator(corpus,trainers.BpeTrainer(vocab_size=80,
    special_tokens=['[PAD]','[UNK]','[CLS]','[SEP]','[ASP]','[/ASP]']))
e=tok.encode('battery life is good')
assert len(e.ids)==len(e.offsets)
print(list(zip(e.tokens,e.offsets)))
print('vocab',tok.get_vocab_size())

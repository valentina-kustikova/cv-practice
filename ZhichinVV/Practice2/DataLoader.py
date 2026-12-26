from torchvision import datasets
import random
import json

rng = random.Random(42)
ds = datasets.Caltech101(root='data', download=False)

TRAIN_PER_CLASS = 30
TEST_PER_CLASS = 20  # same test size for every class, so the test set is balanced

classes = [[] for _ in range(101)]
for idx, label in enumerate(ds.y):
    classes[label].append(idx)

train_idx, test_idx = [], []

for i in classes:
    rng.shuffle(i)
    train_idx.extend(i[:TRAIN_PER_CLASS])
    test_idx.extend(i[TRAIN_PER_CLASS:TRAIN_PER_CLASS + TEST_PER_CLASS])

print(f'train: {len(train_idx)}, test: {len(test_idx)}, '
      f'min class size: {min(len(c) for c in classes)}, max: {max(len(c) for c in classes)}')

with open('split.json', 'w') as f:
    json.dump({'train': train_idx, 'test': test_idx}, f)

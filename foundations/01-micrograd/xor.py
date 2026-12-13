"""Run with python xor.py after installing torch."""
import torch
from torch import nn

torch.manual_seed(42)
torch.set_num_threads(1)
print("PyTorch", torch.__version__)
a, b, c, d = [torch.tensor(x, requires_grad=True) for x in (2., -3., 10., -2.)]
((a*b + c)*d).backward()
assert [x.grad.item() for x in (a, b, c, d)] == [6, -4, -2, 4]

X = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
y = torch.tensor([[0.], [1.], [1.], [0.]])
model = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1))
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
for epoch in range(1000):
    optimizer.zero_grad()
    logits = model(X)
    loss = criterion(logits, y)
    loss.backward()
    optimizer.step()
    if epoch % 100 == 0:
        print(epoch, loss.item())

model.eval()
with torch.no_grad():
    p = model(X).sigmoid()
    print("Probabilities", p.tolist())
    assert torch.equal((p > .5).float(), y)

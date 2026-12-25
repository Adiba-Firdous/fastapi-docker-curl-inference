"""Train the small demo model on reproducible synthetic data (not real-world labels)."""
from pathlib import Path
import sys
import json
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.model import Classifier

def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    x = torch.randn(1200, 2)
    y = (x[:, 0] + 0.8 * x[:, 1] > 0).float()
    train_x, test_x = x[:1000], x[1000:]
    train_y, test_y = y[:1000], y[1000:]
    model = Classifier()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    for _ in range(250):
        optimizer.zero_grad()
        loss = loss_fn(model(train_x), train_y)
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        accuracy = ((model(test_x) >= 0).float() == test_y).float().mean().item()
    folder = Path(__file__).resolve().parents[1] / 'models'
    folder.mkdir(exist_ok=True)
    torch.save(model.state_dict(), folder / 'classifier.pt')
    (folder / 'metrics.json').write_text(json.dumps({'dataset': 'synthetic two-feature binary classification', 'seed': 42, 'train_samples': 1000, 'test_samples': 200, 'test_accuracy': accuracy}, indent=2) + '\n')
    print('Test accuracy:', accuracy)

if __name__ == '__main__':
    main()

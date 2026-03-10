import torch
import torch.nn as nn
from torchvision import datasets, transforms
from sklearn.metrics import accuracy_score, precision_score
from torch.utils.data import DataLoader





transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])

train_data = datasets.ImageFolder(root='./train', transform=transform)
train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
test_data = datasets.ImageFolder(root='./test', transform=transform)
test_loader = DataLoader(test_data, batch_size=32, shuffle=False)


class SimpleCNN(nn.Module):
    def __init__(self, num_classes=2): 
        super(SimpleCNN, self).__init__()
        
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        
        self.fc_layers = nn.Sequential(
            nn.Linear(64 * 32 * 32, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)  
        x = self.fc_layers(x)
        return x
    
    

model = SimpleCNN()

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

def train(model, dataloader, criterion, optimizer, epoch):
    model.train()
    running_loss = 0.0
    
    for batch_idx, (images, labels) in enumerate(dataloader):
        
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # обновление весов
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
    
    avg_loss = running_loss / len(dataloader)

    return avg_loss



for epoch in range(10):
    loss = train(model, train_loader, criterion, optimizer, epoch)
    print(f"Epoch {epoch+1}, Loss: {loss}")


model.eval()
all_preds = []
all_labels = []

for images, labels in test_loader:
    outputs = model(images)
    preds = torch.argmax(outputs, dim=1)
    all_preds.extend(preds.numpy())
    all_labels.extend(labels.numpy())

acc = accuracy_score(all_labels, all_preds)
prec = precision_score(all_labels, all_preds)  

print(f"Accuracy:  {acc}")
print(f"Precision: {prec}")
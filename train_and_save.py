import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split

# 1. قراءة البيانات
df = pd.read_csv(r"C:\Users\Quick tech\Downloads\Dataset\sign_language_data.csv", header=None)
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# 2. تعريف نفس المودال
class SignModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(42, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 3)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

model = SignModel()

# 3. التدريب
x_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)
x_train = torch.FloatTensor(x_train.values)
y_train = torch.LongTensor(y_train.values)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(50):
    y_pred = model(x_train)
    loss = criterion(y_pred, y_train)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# 4. حفظ المودال الجاهز
torch.save(model.state_dict(), "sign_model.pth")
print("تم حفظ المودال بنجاح في sign_model.pth")
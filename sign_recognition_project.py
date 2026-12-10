import cv2
import mediapipe as mp
import torch
import torch.nn as nn
import pandas as pd
from sklearn.model_selection import train_test_split



# قراءة CSV
df = pd.read_csv(r"C:\Users\Quick tech\Downloads\Dataset\sign_language_data.csv", header=None)

X = df.iloc[:, :-1]
y = df.iloc[:, -1]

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
x_train,x_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)
x_train = torch.FloatTensor(x_train.values)
y_train = torch.LongTensor(y_train.values)
x_test = torch.FloatTensor(x_test.values)
y_test = torch.LongTensor(y_test.values)
criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

epochs = 50

for epoch in range(epochs):

    y_pred = model(x_train)

    loss = criterion(y_pred, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 5 == 0:
        print(f"Epoch {epoch+1}/{epochs} - Loss: {loss.item():.4f}")


# with torch.no_grad():

#     y_test_pred = model(x_test)

#     predicted = torch.argmax(y_test_pred, dim=1)

#     correct = (predicted == y_test).sum().item()

#     accuracy = correct / len(y_test)

# print("Test Accuracy:", accuracy)


mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hand_model  =mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    model_complexity=0,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


cap=cv2.VideoCapture(0)
lmList=[]
while True :
    succes, frame = cap.read()
    if not succes:
        break
    frame = cv2.flip(frame, 1)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hand_model.process(frame_rgb)
    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame, 
                hand_landmarks, 
                mp_hands.HAND_CONNECTIONS
            )
        # print("----- HAND -----")

        # for id, landmark in enumerate(hand_landmarks.landmark):

        #     x = int(landmark.x * frame.shape[1])
        #     y = int(landmark.y * frame.shape[0])

        #     print(f"Point {id:2d} → X: {x:3d} | Y: {y:3d}")
        wrist = hand_landmarks.landmark[0]
        features = []
        for id, landmark in enumerate(hand_landmarks.landmark):

            relative_x = landmark.x - wrist.x
            relative_y = landmark.y - wrist.y

            features.append(relative_x)
            features.append(relative_y)
        x_test= torch.FloatTensor(features)
        output = model(x_test)
        class_index = torch.argmax(output).item()
        class_names = ["hello", "yes", "peace"]
        
        cv2.putText(frame, class_names[class_index], (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # print(features)
        # print("Number of features:", len(features))
    cv2.imshow("video", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()



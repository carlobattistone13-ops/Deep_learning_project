from torch import nn


class CNN(nn.Module):

    def __init__(self, feature_dim=256):
        super().__init__()
        self.feature_dim = feature_dim
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)
        self.fc = nn.Linear(128, feature_dim)

    def features(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.pool(self.relu(self.conv3(x)))
        x = x.mean(dim=(2, 3))
        return self.fc(x)


def make_cnn():
    layers = []
    for c_in, c_out in [(3, 16), (16, 32), (32, 64)]:
        layers += [nn.Conv2d(c_in, c_out, 3, padding=1, padding_mode="circular"), nn.ReLU(), nn.MaxPool2d(2)]
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.0), nn.Linear(64, 10))


def make_mlp(depth, width, activation=nn.ReLU, dropout=0.0):
    layers = [nn.Flatten()]
    in_size = 3 * 64 * 64
    for _ in range(depth):
        layers.append(nn.Linear(in_size, width))
        layers.append(activation())
        layers.append(nn.Dropout(dropout))
        in_size = width
    layers.append(nn.Linear(in_size, 10))
    return nn.Sequential(*layers)


class Encoder(nn.Module):

    def __init__(self, classifier):
        super().__init__()
        self.body = classifier[:-1]
        self.feature_dim = classifier[-1].in_features

    def features(self, x):
        return self.body(x)

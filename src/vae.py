import torch
import torch.nn as nn
import torch.nn.functional as F

class VAE(nn.Module):
    def __init__(self, seq_len=1000, latent_dim=32):
        super(VAE, self).__init__()
        
        # Encoder
        self.conv1 = nn.Conv1d(1, 16, kernel_size=7, stride=2, padding=3)
        self.conv2 = nn.Conv1d(16, 32, kernel_size=7, stride=2, padding=3)
        self.conv3 = nn.Conv1d(32, 64, kernel_size=7, stride=2, padding=3)
        
        self.fc_mu = nn.Linear(64 * (seq_len // 8), latent_dim)
        self.fc_logvar = nn.Linear(64 * (seq_len // 8), latent_dim)
        
        # Decoder
        self.fc_dec = nn.Linear(latent_dim, 64 * (seq_len // 8))
        self.deconv1 = nn.ConvTranspose1d(64, 32, kernel_size=7, stride=2, padding=3, output_padding=1)
        self.deconv2 = nn.ConvTranspose1d(32, 16, kernel_size=7, stride=2, padding=3, output_padding=1)
        self.deconv3 = nn.ConvTranspose1d(16, 1, kernel_size=7, stride=2, padding=3, output_padding=1)

    def encode(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = x.view(x.size(0), -1)
        return self.fc_mu(x), self.fc_logvar(x)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        x = F.relu(self.fc_dec(z))
        x = x.view(x.size(0), 64, -1)
        x = F.relu(self.deconv1(x))
        x = F.relu(self.deconv2(x))
        x = torch.sigmoid(self.deconv3(x)) 
        return x

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z)
        return recon_x, mu, logvar
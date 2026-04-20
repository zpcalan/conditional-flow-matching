import os

import matplotlib.pyplot as plt
import torch
import torchsde
from torchdyn.core import NeuralODE
from torchvision import datasets, transforms
from torchvision.transforms import ToPILImage
from torchvision.utils import make_grid
from tqdm import tqdm

from torchcfm.conditional_flow_matching import *
from torchcfm.models.unet import UNetModel


savedir = "models/mnist"
os.makedirs(savedir, exist_ok=True)
use_cuda = torch.cuda.is_available()
device = torch.device("cuda" if use_cuda else "cpu")
batch_size = 128
n_epochs = 10

os.makedirs(f"./{n_epochs}", exist_ok=True)

trainset = datasets.MNIST(
    "../data",
    train=True,
    download=True,
    transform=transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))]),
)

train_loader = torch.utils.data.DataLoader(
    trainset, batch_size=batch_size, shuffle=True, drop_last=True
)

sigma = 0.0
model = UNetModel(dim=(1, 28, 28), num_channels=32, num_res_blocks=1, class_cond=True, num_classes=10).to(device)

# Flow match
optimizer = torch.optim.Adam(model.parameters())
FM = ExactOptimalTransportConditionalFlowMatcher(sigma=sigma)
node = NeuralODE(model, solver="dopri5", sensitivity="adjoint", atol=1e-4, rtol=1e-4)
for epoch in range(n_epochs):
    for i, data in tqdm(enumerate(train_loader)):
        optimizer.zero_grad()
        x1 = data[0].to(device)
        x0 = torch.randn_like(x1)
        t, xt, ut = FM.sample_location_and_conditional_flow(x0, x1)
        vt = model(t, xt, y=data[1].to(device))
        loss = torch.mean((vt - ut) ** 2)
        loss.backward()
        optimizer.step()
torch.save(model.state_dict(), f'epoch_{n_epochs}_model.pth')



# model.load_state_dict(torch.load(f'epoch_{n_epochs}_model.pth'))
# num_steps = 50
# dt = torch.tensor(1.0 / num_steps, dtype=torch.float32, device=device)
# noise = torch.randn(1, 1, 28, 28, device=device)
# x = noise
# t = torch.tensor(0.0, dtype=torch.float32, device=device)
# traj = []
# for i in range(num_steps):
#     v_cond = model(t, x, torch.tensor([9], device=device))
#     x = x + dt * v
#     t = t + dt
#     traj.append(x)
# traj = torch.stack(traj)
# grid = make_grid(
#     traj.view([-1, 1, 28, 28]).clip(-1, 1), value_range=(-1, 1), padding=0, nrow=10
# )
# img = ToPILImage()(grid)
# plt.imshow(img)
# img.save(f"zpc.jpg")


# Diffusion DDPM
# T = 500
# betas = torch.linspace(1e-4, 0.02, T, device=device)
# alphas = 1.0 - betas
# alphas_bar = torch.cumprod(alphas, dim=0)

# optimizer = torch.optim.Adam(model.parameters())
# FM = ExactOptimalTransportConditionalFlowMatcher(sigma=sigma)
# for epoch in range(n_epochs):
#     for i, data in tqdm(enumerate(train_loader)):
#         optimizer.zero_grad()

#         x1 = data[0].to(device)
#         x0 = torch.randn_like(x1)
#         t = torch.randint(0, T, (x1.shape[0],), device=device)
#         eps = torch.randn_like(x0)
#         alpha_bar = alphas_bar[t]
#         xt = torch.sqrt(alpha_bar).view(-1,1,1,1)*x1 + \
#             torch.sqrt(1 - alpha_bar).view(-1,1,1,1)*eps
#         eps_pred = model(t, xt, y=data[1].to(device))

#         loss = torch.mean((eps_pred - eps) ** 2)
#         loss.backward()
#         optimizer.step()
# torch.save(model.state_dict(), f'diffusion_epoch_{n_epochs}_model.pth')


# model.load_state_dict(torch.load(f'diffusion_epoch_{n_epochs}_model.pth'))
# for j in range(20):
#     noise = torch.randn(1, 1, 28, 28, device=device)
#     x = noise
#     traj = []
#     for i in reversed(range(500)):
#         eps = model(torch.tensor([i], device=device), x, torch.tensor([9], device=device))

#         alpha = alphas[i]
#         alpha_bar = alphas_bar[i]
#         beta = betas[i]
#         noise = torch.randn_like(x)
#         x = (
#             1 / torch.sqrt(alpha) *
#             (x - (1 - alpha) / torch.sqrt(1 - alpha_bar) * eps)
#             + torch.sqrt(beta) * noise
#         )
#         traj.append(x)
#     traj = torch.stack(traj)
#     grid = make_grid(
#         traj.view([-1, 1, 28, 28]).clip(-1, 1), value_range=(-1, 1), padding=0, nrow=10
#     )
#     img = ToPILImage()(grid)
#     plt.imshow(img)
#     img.save(f"zpc_diffusion_{j}.jpg")



# Diffusion continuous DDPM
# num_steps = 1000

# optimizer = torch.optim.Adam(model.parameters())
# FM = ExactOptimalTransportConditionalFlowMatcher(sigma=sigma)
# for epoch in range(n_epochs):
#     for i, data in tqdm(enumerate(train_loader)):
#         optimizer.zero_grad()

#         x1 = data[0].to(device)
#         x0 = torch.randn_like(x1)
#         t = torch.rand((x1.shape[0],), device=device)
#         alpha_bar = torch.exp(-t)
#         eps = torch.randn_like(x0)
#         xt = torch.sqrt(alpha_bar).view(-1,1,1,1) * x1 + \
#             torch.sqrt(1 - alpha_bar).view(-1,1,1,1) * eps
#         eps_pred = model(t, xt, y=data[1].to(device))

#         loss = torch.mean((eps_pred - eps) ** 2)
#         loss.backward()
#         optimizer.step()
# torch.save(model.state_dict(), f'diffusion_epoch_{n_epochs}_model.pth')

# model.load_state_dict(torch.load(f'diffusion_epoch_{n_epochs}_model.pth'))

# beta = torch.linspace(1.0, 0.0, num_steps, device=device)
# for j in range(20): 
#     noise = torch.randn(1, 1, 28, 28, device=device)
#     x = noise
#     traj = []
#     import pdb
#     pdb.set_trace()
#     for i in reversed(range(num_steps)):
#         eps = model(torch.tensor([beta[i]], device=device), x, torch.tensor([9], device=device))

#         alpha_bar = torch.exp(-beta[i])
#         noise = torch.randn_like(x)
#         x = (x - (1 - alpha_bar).view(-1, 1, 1, 1) * eps) / torch.sqrt(alpha_bar).view(-1, 1, 1, 1)
#         traj.append(x)
#     traj = torch.stack(traj)
#     grid = make_grid(
#         traj.view([-1, 1, 28, 28]).clip(-1, 1), value_range=(-1, 1), padding=0, nrow=10
#     )
#     img = ToPILImage()(grid)
#     plt.imshow(img)
#     img.save(f"zpc_diffusion_{j}.jpg")

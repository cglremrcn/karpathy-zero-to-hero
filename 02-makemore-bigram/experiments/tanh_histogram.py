import torch
import matplotlib.pyplot as plt
for mult, isim in [(0.5,'katman A'), (1.0,'katman B'), (3.0,'katman C')]:
    t = torch.tanh(torch.randn(10000)*mult)
    hy, hx = torch.histogram(t, density=True)
    plt.plot(hx[:-1].detach(), hy.detach(), label=isim)
plt.legend()
plt.show()
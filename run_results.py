import numpy as np
import skrf as rf
from skrf.media import MLine
from skrf.constants import mil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

freq = rf.Frequency(start=0.1, stop=10.0, npoints=501, unit='GHz')
h, t, ep_r, rho = 60*mil, 1.4*mil, 4.4, 1.72e-8
w_high, w_low = 15*mil, 180*mil

media_high_z = MLine(frequency=freq, w=w_high, h=h, t=t, ep_r=ep_r, rho=rho)
media_low_z  = MLine(frequency=freq, w=w_low,  h=h, t=t, ep_r=ep_r, rho=rho)

# Characteristic impedance of each line state
print("=== Line characteristics ===")
z0h = np.asarray(media_high_z.z0).squeeze()
z0l = np.asarray(media_low_z.z0).squeeze()
eeh = np.asarray(media_high_z.ep_reff).squeeze()
eel = np.asarray(media_low_z.ep_reff).squeeze()
print(f"High-Z line (w={w_high/mil:.0f} mil): Z0 = {np.real(z0h).flat[0]:8.2f} ohm, "
      f"eps_eff = {np.real(eeh).flat[0]:.3f}")
print(f"Low-Z  line (w={w_low/mil:.0f} mil): Z0 = {np.real(z0l).flat[0]:8.2f} ohm, "
      f"eps_eff = {np.real(eel).flat[0]:.3f}")

length_L1, length_C2, length_L3 = 350*mil, 450*mil, 350*mil
stage1 = media_high_z.line(d=length_L1, unit='mil', name='L1')
stage2 = media_low_z.line(d=length_C2, unit='mil', name='C2')
stage3 = media_high_z.line(d=length_L3, unit='mil', name='L3')

filter_network = stage1 ** stage2 ** stage3
filter_network.name = 'Stepped Impedance LPF'

f = filter_network.frequency.f / 1e9
s11 = filter_network.s[:, 0, 0]
s21 = filter_network.s[:, 1, 0]
s21_db = 20*np.log10(np.abs(s21))
s11_db = 20*np.log10(np.abs(s11))

print("\n=== Impulse spot checks ===")
for fg in [0.1, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0]:
    i = np.argmin(np.abs(f - fg))
    print(f"  {f[i]:5.2f} GHz : S21 = {s21_db[i]:7.2f} dB | S11 = {s11_db[i]:7.2f} dB")

i3 = np.argmin(np.abs(s21_db + 3.0))
print(f"\n-3 dB cutoff frequency ~ {f[i3]:.2f} GHz")

fig, ax = plt.subplots(figsize=(9, 5.5))
ax.plot(f, s21_db, label='$S_{21}$ (transmission)', lw=2)
ax.plot(f, s11_db, label='$S_{11}$ (reflection)', lw=2)
ax.axhline(-3, color='gray', ls='--', lw=1, label='-3 dB')
ax.set_xlabel('Frequency (GHz)')
ax.set_ylabel('Magnitude (dB)')
ax.set_title('Stepped Impedance LPF — S-parameters')
ax.grid(True, alpha=0.3)
ax.legend()
ax.set_ylim(-60, 5)
fig.tight_layout()
fig.savefig('/home/elfo/Documents/ELEC5404/stepped_impedance_lpf.png', dpi=130)
print("\nSaved plot -> stepped_impedance_lpf.png")

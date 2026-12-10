"""
Stepped-impedance low-pass filter, properly synthesized.

Method (standard stepped-impedance LPF design):
  1. Choose a low-pass prototype (Butterworth) with order N.
  2. Each series inductor  L_k  -> a short HIGH-impedance line section.
     Each shunt  capacitor C_k  -> a short LOW-impedance  line section.
  3. Convert prototype g-values to electrical lengths with the small-angle
     transmission-line approximations:
        series (high-Z):  beta*l = g_k * Z0 / Z0h
        shunt  (low-Z) :  beta*l = g_k * Z0l / Z0
  4. Physical length:  l = (beta*l) / (2*pi*fc*sqrt(eps_eff)/c)
  5. Renormalize every section to 50 ohm, then cascade.

Key point: the sections are electrically SHORT (a few tens of degrees),
which is what makes this behave as a filter instead of a long-line resonator.
"""

import numpy as np
import skrf as rf
from skrf.media import MLine
from skrf.constants import mil, c

# ----------------------------------------------------------------------
# 1. Substrate (same as the original design)
# ----------------------------------------------------------------------
h     = 60 * mil
t     = 1.4 * mil
ep_r  = 4.4
rho   = 1.72e-8

# ----------------------------------------------------------------------
# 2. Design targets
# ----------------------------------------------------------------------
Z0    = 50.0          # system impedance (ohm)
fc    = 3.0e9         # cutoff frequency (Hz)
N     = 7             # filter order (Butterworth)

w_high = 6 * mil      # narrow line  -> ~145 ohm  (series L)
w_low  = 320 * mil    # wide line    -> ~25 ohm   (shunt C)

freq = rf.Frequency(start=0.1, stop=12.0, npoints=1201, unit='GHz')

media_high = MLine(frequency=freq, w=w_high, h=h, t=t, ep_r=ep_r, rho=rho)
media_low  = MLine(frequency=freq, w=w_low,  h=h, t=t, ep_r=ep_r, rho=rho)

# Evaluate Z0 / eps_eff at the cutoff frequency (design point)
def at_fc(media, prop):
    v = np.real(np.asarray(getattr(media, prop)).squeeze())
    return v.flat[np.argmin(np.abs(freq.f - fc))]

Z0h, eeh = at_fc(media_high, 'z0'), at_fc(media_high, 'ep_reff')
Z0l, eel = at_fc(media_low,  'z0'), at_fc(media_low,  'ep_reff')
print(f"High-Z: Z0={Z0h:6.1f} ohm  eps_eff={eeh:.3f}   (w={w_high/mil:.0f} mil)")
print(f"Low-Z : Z0={Z0l:6.1f} ohm  eps_eff={eel:.3f}   (w={w_low/mil:.0f} mil)")

# ----------------------------------------------------------------------
# 3. Butterworth prototype g-values
# ----------------------------------------------------------------------
g = np.array([2*np.sin((2*k-1)*np.pi/(2*N)) for k in range(1, N+1)])
print("\nButterworth g:", np.round(g, 4))

# ----------------------------------------------------------------------
# 4. Electrical lengths and physical lengths
# ----------------------------------------------------------------------
sections = []
print("\n sec  type     g       beta*l(deg)   length(mil)")
for k in range(1, N+1):
    if k % 2 == 1:                       # odd  -> series L  -> high-Z line
        bl = g[k-1] * Z0 / Z0h
        z0s, ees = Z0h, eeh
        kind, media = "high-Z", media_high
    else:                                # even -> shunt C   -> low-Z line
        bl = g[k-1] * Z0l / Z0
        z0s, ees = Z0l, eel
        kind, media = "low-Z",  media_low

    length_m = bl * c / (2*np.pi*fc*np.sqrt(ees))
    length_mil = length_m / mil
    print(f"  {k}   {kind:6s}  {g[k-1]:6.3f}   {np.degrees(bl):8.2f}   {length_mil:9.1f}")

    n = media.line(d=length_m, unit='m', name=f'sec{k}')
    n.renormalize(Z0)                    # common 50 ohm reference
    sections.append(n)

# ----------------------------------------------------------------------
# 5. Cascade
# ----------------------------------------------------------------------
filt = sections[0]
for s in sections[1:]:
    filt = filt ** s
filt.name = 'Stepped Impedance LPF (N=7 Butterworth)'

# ----------------------------------------------------------------------
# 6. Results
# ----------------------------------------------------------------------
f   = filt.frequency.f / 1e9
s21 = 20*np.log10(np.abs(filt.s[:, 1, 0]))
s11 = 20*np.log10(np.abs(filt.s[:, 0, 0]))

print(f"\n=== Response ===")
for fg in [0.5, 1, 2, 3, 4, 5, 6, 8, 10, 12]:
    i = np.argmin(np.abs(f - fg))
    print(f"  {f[i]:5.2f} GHz : S21={s21[i]:7.2f} dB | S11={s11[i]:7.2f} dB")

# actual -3 dB point (first crossing)
idx = np.where(s21 <= -3.0)[0]
if len(idx):
    print(f"\n  Actual -3 dB cutoff ~ {f[idx[0]]:.2f} GHz (design target {fc/1e9:.2f} GHz)")

# ----------------------------------------------------------------------
# 7. Plot
# ----------------------------------------------------------------------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(9, 5.5))
ax.plot(f, s21, lw=2, label='$S_{21}$ (transmission)')
ax.plot(f, s11, lw=2, label='$S_{11}$ (reflection)')
ax.axhline(-3, color='gray', ls='--', lw=1, label='-3 dB')
ax.axvline(fc/1e9, color='red', ls=':', lw=1, label=f'design $f_c$ = {fc/1e9:.1f} GHz')
ax.set_xlabel('Frequency (GHz)')
ax.set_ylabel('Magnitude (dB)')
ax.set_title(f'Stepped-Impedance LPF  (Butterworth N={N}, $f_c$={fc/1e9:.1f} GHz)')
ax.set_ylim(-45, 5)
ax.grid(True, alpha=0.3)
ax.legend(loc='lower left')
fig.tight_layout()
fig.savefig('/home/elfo/Documents/ELEC5404/design_si_lpf.png', dpi=130)
print("Saved plot -> design_si_lpf.png")

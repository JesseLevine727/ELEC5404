import numpy as np
import skrf as rf
from skrf.media import MLine
from skrf.constants import mil

# 1. Define the simulation frequency sweep (e.g., 0.1 to 10 GHz)
freq = rf.Frequency(start=0.1, stop=10.0, npoints=501, unit='GHz')

# 2. Define substrate properties (Example: Rogers RO4003C or thick FR4)
h = 60 * mil         # Substrate height
t = 1.4 * mil        # Conductor copper thickness (1 oz)
ep_r = 4.4           # Relative permittivity 
rho = 1.72e-8        # Copper resistivity

# 3. Define the widths to establish high and low impedances
w_high = 15 * mil    # Narrow line (High Impedance -> Inductive element)
w_low  = 180 * mil   # Wide line  (Low Impedance  -> Capacitive element)

# 4. Instantiate separate media environments for the two line states
media_high_z = MLine(frequency=freq, w=w_high, h=h, t=t, ep_r=ep_r, rho=rho)
media_low_z  = MLine(frequency=freq, w=w_low,  h=h, t=t, ep_r=ep_r, rho=rho)

# 5. Define physical lengths (synthesized from your target filter cutoff)
# These represent your individual filter stages (L1 - C2 - L3)
length_L1 = 350 * mil  # Series Inductor 1
length_C2 = 450 * mil  # Shunt Capacitor 2
length_L3 = 350 * mil  # Series Inductor 3

# 6. Generate the transmission line networks
stage1 = media_high_z.line(d=length_L1, unit='mil', name='L1')
stage2 = media_low_z.line(d=length_C2, unit='mil', name='C2')
stage3 = media_high_z.line(d=length_L3, unit='mil', name='L3')

# 7. Cascade the filter stages sequentially using the power operator (**)
# scikit-rf networks chain seamlessly from left to right
filter_network = stage1 ** stage2 ** stage3
filter_network.name = 'Stepped Impedance LPF'

# 8. Plot the performance
filter_network.plot_s_db()

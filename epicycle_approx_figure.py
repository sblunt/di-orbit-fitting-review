# create a system object that tracks perturbations
# plot the epicycle orbit of the star
# plot the orbit of the star due to pl 1 & pl 2
# plot the orbits of both companions (use system.compute_all_orbits, but check it should be the same as orbit around barycenter)

import os

import matplotlib.pyplot as plt
import numpy as np
from astropy import table
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from orbitize import DATADIR, kepler, read_input, system

# large parts of this code stolen from an orbitize unit test in test_multiplanet.py
# generate planet b orbital parameters
b_params = [1, 0, 0, 0, 0, 0]
tau_ref_epoch = 0
mass_b = 0.1  # Msun
m0 = 1  # Msun
plx = 1  # mas

# generate planet c orbital parameters
# at 0.3 au, and starts on the opposite side of the star relative to b
c_params = [0.3, 0, 0, np.pi, 0, 0]
mass_c = 0.1  # Msun

mtot = m0 + mass_b + mass_c

# period_c = np.sqrt(c_params[0] ** 3 / mtot)
period_b = np.sqrt(b_params[0] ** 3 / mtot)

epochs = np.linspace(0, period_b * 365.25, int(1e3)) + tau_ref_epoch

ra_model, dec_model, vz_model = kepler.calc_orbit(
    epochs,
    b_params[0],
    b_params[1],
    b_params[2],
    b_params[3],
    b_params[4],
    b_params[5],
    plx,
    mtot,
    tau_ref_epoch=tau_ref_epoch,
)

# generate some fake measurements just to feed into system.py to test bookkeeping
# just make a 1 planet fit for now
t = table.Table(
    [
        epochs,
        np.ones(epochs.shape, dtype=int),
        ra_model,
        np.zeros(ra_model.shape),
        dec_model,
        np.zeros(dec_model.shape),
    ],
    names=["epoch", "object", "raoff", "raoff_err", "decoff", "decoff_err"],
)
filename = os.path.join(DATADIR, "multiplanet_fake_1planettest.csv")
t.write(filename, overwrite=True)

# create the orbitize system and generate model predictions using the standard 1
# body model for b, and the 2 body model for b and c
astrom_dat = read_input.read_file(filename)

sys_1body = system.System(
    1, astrom_dat, m0, plx, tau_ref_epoch=tau_ref_epoch, fit_secondary_mass=True
)
sys_2body = system.System(
    2, astrom_dat, m0, plx, tau_ref_epoch=tau_ref_epoch, fit_secondary_mass=True
)

# model predictions for the 1 body case
# we had put one measurements of planet b in the data table, so compute_model
# only does planet b measurements
params = np.append(b_params, [plx, mass_b, m0])
radec_1body, _ = sys_1body.compute_model(params)
ra_1body = radec_1body[:, 0]
dec_1body = radec_1body[:, 1]

# model predictions for the 2 body case
# still only generates predictions of b's location, but including the
# perturbation for c
params = np.append(b_params, np.append(c_params, [plx, mass_b, mass_c, m0]))
ra_2body, dec_2body, _, _ = sys_2body.compute_all_orbits(
    params,
)

# calculate barycenter position at every epoch
bary_starandinner_ra = ra_2body[:, 0, :] * m0 / (m0 + mass_c) + ra_2body[
    :, 2, :
] * mass_c / (m0 + mass_c)
bary_starandinner_dec = dec_2body[:, 0, :] * m0 / (m0 + mass_c) + dec_2body[
    :, 2, :
] * mass_c / (m0 + mass_c)


# elapsed time since the reference epoch, in years, used to color each orbit
# by time so the direction/phase of motion can be read off the plot
elapsed_time = (epochs - tau_ref_epoch) / 365.25
time_norm = Normalize(vmin=elapsed_time.min(), vmax=elapsed_time.max())


def add_time_gradient_line(ax, ra, dec, cmap):
    """Plot a 2D trajectory as a line whose color tracks elapsed time."""
    ra = np.ravel(ra)
    dec = np.ravel(dec)
    points = np.array([ra, dec]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    lc = LineCollection(segments, cmap=cmap, norm=time_norm)
    lc.set_array(elapsed_time)
    lc.set_linewidth(2)
    ax.add_collection(lc)
    return lc


fig, ax = plt.subplots(figsize=(9, 5))
ax.set_aspect("equal")

objects = [
    ("star", ra_2body[:, 0, :], dec_2body[:, 0, :], "Blues"),
    (
        "outer",
        ra_2body[:, 1, :] + ra_2body[:, 0, :],
        dec_2body[:, 1, :] + dec_2body[:, 0, :],
        "Oranges",
    ),  # orbitize returns motion relative to star; add back in motion of star
    (
        "inner",
        ra_2body[:, 2, :] + ra_2body[:, 0, :],
        dec_2body[:, 2, :] + dec_2body[:, 0, :],
        "Greens",
    ),
]

# reserve room on the right for the colorbars, then place them as explicit
# axes so all three share exactly the same height as the main plot (letting
# fig.colorbar auto-shrink `ax` on an equal-aspect axes gives mismatched
# heights, since each shrink re-triggers the aspect adjustment)
main_pos = ax.get_position()
ax.set_position([main_pos.x0, main_pos.y0, main_pos.width * 0.72, main_pos.height])
main_pos = ax.get_position()

cbar_width = 0.02
cbar_gap = 0.018
cbar_lefts = [
    main_pos.x0 + main_pos.width + cbar_gap + i * (cbar_width + cbar_gap)
    for i in range(len(objects))
]

cbars = []
for i, (name, ra, dec, cmap) in enumerate(objects):
    lc = add_time_gradient_line(ax, ra, dec, cmap)
    cax = fig.add_axes([cbar_lefts[i], main_pos.y0, cbar_width, main_pos.height])
    cbar = fig.colorbar(lc, cax=cax)
    cbar.ax.set_title(name, fontsize=8)
    cbars.append(cbar)

# only the outermost colorbar gets tick number labels; the others just show
# the time-color mapping and object name
cbars[-1].set_label("Elapsed time [yr]")
for cbar in cbars[:-1]:
    cbar.ax.set_yticklabels([])

ax.autoscale_view()
ax.set_xlabel("$\\Delta$R.A. [mas]")
ax.set_ylabel("$\\Delta$decl. [mas]")
plt.savefig("epicycle_figure.png", dpi=250, bbox_inches="tight")

# NOTE: jacobi coords means we compute separation for a given companion relative to the barycenter of all interior companions

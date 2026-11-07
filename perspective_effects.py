# NOTE: this technically subtlely changes the definitions of the orbital parameters-- they're defined in the initial reference
# frame.

import matplotlib.pyplot as plt
import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from matplotlib.gridspec import GridSpec
from orbitize import kepler


def compute_perspective_corrected_ra_dec(
    sma=10,
    ecc=0.5,
    inc=np.pi / 8,
    tau=0,
    pan=np.pi / 4,
    aop=np.pi / 4,
    tau_ref_epoch=0,
    m1=1,
    m2=2,
    plx=10,
    epoch0=0,
    ra=89.014303,
    dec=80,
    pm_ra_cosdec=0,
    pm_dec=0,
    rv=0,
):
    """
    Compute the RA and decl offsets of a binary star, corrected for perpsective effects.

    Args:
        sma (float): the binary semimajor axis [au]
        ecc (float): the eccentricity
        inc (float): the inclination [rad]
        tau (float): periastron passage time, expressed as fraction of orbital period past tau_ref_epoch
        pan (float): position angle of nodes [rad]
        aop (float): argument of periastron [rad]
        tau_ref_epoch (float): reference epoch for tau (see above) [mjd]
        m1 (float): primary mass [Msol]
        m2 (float): secondary mass [Msol]
        plx (float): initial parallax [mas]
        epoch0 (float): starting epoch [mjd]
        ra (float): starting RA [deg]
        dec (float): starting decl [deg]
        pm_ra_cosdec (float): initial proper motion in RAcos(delta0) direction [mas/yr]
        pm_dec (float): initial proper motion in decl direction [mas/yr]
        rv (float): initial radial velocity [km/s]

    Returns:
        tuple of:
            np.array of float: RA offset (corrected for perspective effects)
            np.array of float: decl offset (corrected for perspective effects)
            np.array of float: RA offset (uncorrected for perspective effects)
            np.array of float: decl offset (uncorrected for perspective effects)
            np.array of float: epochs of simulated observations
    """

    mtot = m1 + m2
    period = (np.sqrt(sma**3 / mtot) * u.yr).to(u.day).value

    epochs = np.linspace(epoch0, 3 * period + epoch0, int(1e3)) + tau_ref_epoch

    delta_ra, delta_dec, _ = kepler.calc_orbit(
        epochs,
        sma,
        ecc,
        inc,
        aop,
        pan,
        tau,
        plx,
        mtot,
        tau_ref_epoch=tau_ref_epoch,
    )

    delta_z = (
        np.sin(np.radians(inc))
        * (np.cos(np.radians(aop)) * delta_ra + np.sin(np.radians(aop)) * delta_dec)
        / plx  # [au]
    )

    ra1 = (
        delta_ra * m2 / mtot / plx * u.au
    )  # divide by parallax to put into Cartesian coordinates. this has same units as sma, so au
    ra2 = -delta_ra * m1 / mtot / plx * u.au
    dec1 = delta_dec * m2 / mtot / plx * u.au
    dec2 = -delta_dec * m1 / mtot / plx * u.au

    z1 = delta_z * m2 / mtot / plx * u.au
    z2 = -delta_z * m1 / mtot / plx * u.au

    dist = (1 / (1e-3 * plx)) * u.pc

    xyz_coord = SkyCoord(
        ra=ra * u.degree,
        dec=dec * u.degree,
        distance=dist,
        pm_ra_cosdec=pm_ra_cosdec * u.mas / u.yr,
        pm_dec=pm_dec * u.mas / u.yr,
        radial_velocity=rv * (u.km / u.s),
        frame="icrs",
    )

    v_x = xyz_coord.velocity.d_x
    v_y = xyz_coord.velocity.d_y
    v_z = xyz_coord.velocity.d_z

    a, d = np.radians(ra), np.radians(dec)
    east = np.array([-np.sin(a), np.cos(a), 0.0])  # local east
    north = np.array(
        [-np.sin(d) * np.cos(a), -np.sin(d) * np.sin(a), np.cos(d)]
    )  # local north
    los = np.array(
        [np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)]
    )  # local radial

    delta_ra_corrected = np.zeros_like(delta_ra)
    delta_dec_corrected = np.zeros_like(delta_ra)

    for i, epoch in enumerate(epochs):
        delta_time = (epoch - epochs[0]) * u.day
        comp1 = ra1[i] * east + dec1[i] * north + z1[i] * los
        comp2 = ra2[i] * east + dec2[i] * north + z2[i] * los

        component1_x_coord = xyz_coord.cartesian.x + v_x * delta_time + comp1[0]
        component2_x_coord = xyz_coord.cartesian.x + v_x * delta_time + comp2[0]

        component1_y_coord = xyz_coord.cartesian.y + v_y * delta_time + comp1[1]
        component2_y_coord = xyz_coord.cartesian.y + v_y * delta_time + comp2[1]

        component1_z_coord = xyz_coord.cartesian.z + v_z * delta_time + comp1[2]
        component2_z_coord = xyz_coord.cartesian.z + v_z * delta_time + comp2[2]

        c1 = SkyCoord(
            x=component1_x_coord,
            y=component1_y_coord,
            z=component1_z_coord,
            representation_type="cartesian",
        )
        c2 = SkyCoord(
            x=component2_x_coord,
            y=component2_y_coord,
            z=component2_z_coord,
            representation_type="cartesian",
        )

        # convert back to ICRS
        r, d = c2.spherical_offsets_to(c1)
        delta_ra_corrected[i] = r.mas
        delta_dec_corrected[i] = d.mas

    return delta_ra_corrected, delta_dec_corrected, delta_ra, delta_dec, epochs


def label_curve_ends(ax, labels, t, title, floor, min_sep_dex=0.8):
    """
    Label each curve at its right-hand end, nudging labels apart (in log
    space) where curves converge. `labels` is a list of (y_end, text, color).
    The y axis is cut off at `floor`; curves ending below it are not labelled.
    """
    labels = sorted((lab for lab in labels if lab[0] > floor), key=lambda lab: lab[0])
    label_logy = [np.log10(y) for y, _, _ in labels]
    for j in range(1, len(label_logy)):
        label_logy[j] = max(label_logy[j], label_logy[j - 1] + min_sep_dex)
    for (_, text, color), logy in zip(labels, label_logy):
        ax.text(
            t[-1] * 1.03,
            10**logy,
            text,
            va="center",
            ha="left",
            fontsize=8,
            color=color,
        )
    ax.set_yscale("log")
    ax.set_ylim(bottom=floor)
    ax.set_xlim(right=t[-1] * 1.35)  # room for the labels
    ax.set_title(title, fontsize=9, color="rebeccapurple")


fig = plt.figure(figsize=(10, 10), layout="constrained")
gs = GridSpec(3, 3, figure=fig)
ax_normal = fig.add_subplot(gs[0, 1])
ax_pm_vis = fig.add_subplot(gs[1, 0])
ax_pm_mag = fig.add_subplot(gs[2, 0])
ax_rv_vis = fig.add_subplot(gs[1, 1])
ax_rv_mag = fig.add_subplot(gs[2, 1])
ax_ncp_vis = fig.add_subplot(gs[1, 2])
ax_ncp_mag = fig.add_subplot(gs[2, 2])

n_iterations = 6

# offset floor: the corrected-vs-uncorrected difference with zero proper motion
# and RV is not caused by the effects being illustrated, so hide anything below it
rc0, dc0, r0, d0, _ = compute_perspective_corrected_ra_dec()
offset_floor = np.hypot(r0 - rc0, d0 - dc0).max()  # [mas]
pm_labels = []
pm_ra_cosdec_array = np.logspace(2, 7, n_iterations)
pm_mag_max = 1e4  # [mas/yr] largest value shown in the bottom panel
n_pm_mag = np.sum(pm_ra_cosdec_array <= pm_mag_max)
for i, pm_ra_cosdec in enumerate(pm_ra_cosdec_array):
    (delta_ra_corrected, delta_dec_corrected, delta_ra, delta_dec, epochs) = (
        compute_perspective_corrected_ra_dec(pm_ra_cosdec=pm_ra_cosdec)
    )
    if i == n_iterations - 1:
        ax_pm_vis.plot(delta_ra_corrected, delta_dec_corrected, color="rebeccapurple")

        ax_normal.plot(delta_ra, delta_dec, color="rebeccapurple")
        ax_pm_vis.scatter(
            delta_ra_corrected[0],
            delta_dec_corrected[0],
            marker="*",
            s=50,
            color="k",
            zorder=20,
        )

    diff_ra = delta_ra - delta_ra_corrected
    diff_dec = delta_dec - delta_dec_corrected
    total_diff = np.hypot(diff_ra, diff_dec)
    if pm_ra_cosdec <= pm_mag_max:
        color = plt.cm.Purples(0.35 + 0.65 * i / (n_pm_mag - 1))
        ax_pm_mag.plot((epochs - epochs[0]) / 365.25, total_diff, color=color)
        pm_labels.append(
            (total_diff[-1], f"$10^{{{np.log10(pm_ra_cosdec):g}}}$", color)
        )

label_curve_ends(
    ax_pm_mag,
    pm_labels,
    (epochs - epochs[0]) / 365.25,
    r"$\mu_{\alpha*}$ [mas/yr]",
    offset_floor,
)
for a in [ax_pm_mag, ax_rv_mag, ax_ncp_mag]:
    a.set_xlabel("$\\Delta$t [yr]")
    a.set_ylabel("$\\Delta$r [mas]")


for a in [ax_normal, ax_pm_vis, ax_rv_vis, ax_ncp_vis]:
    a.set_xlabel("$\\Delta$R.A. [mas]")
    a.set_ylabel("$\\Delta$decl [mas]")
    a.set_xlim(-200, 100)
    a.set_ylim(-150, 150)
    a.set_aspect("equal")  # same mas scale on both axes

n_iterations = 5
rv_array = np.logspace(2, 6, n_iterations)
rv_mag_max = 1e3  # [km/s] largest value shown in the bottom panel
n_rv_mag = np.sum(rv_array <= rv_mag_max)
rv_labels = []
for i, rv in enumerate(rv_array):
    (delta_ra_corrected, delta_dec_corrected, delta_ra, delta_dec, epochs) = (
        compute_perspective_corrected_ra_dec(rv=rv)
    )
    if i == n_iterations - 1:
        ax_rv_vis.plot(delta_ra_corrected, delta_dec_corrected, color="rebeccapurple")

        ax_rv_vis.scatter(
            delta_ra_corrected[0],
            delta_dec_corrected[0],
            marker="*",
            s=50,
            color="k",
            zorder=20,
        )

    diff_ra = delta_ra - delta_ra_corrected
    diff_dec = delta_dec - delta_dec_corrected
    total_diff = np.hypot(diff_ra, diff_dec)
    if rv <= rv_mag_max:
        color = plt.cm.Purples(0.35 + 0.65 * i / (n_rv_mag - 1))
        ax_rv_mag.plot((epochs - epochs[0]) / 365.25, total_diff, color=color)
        rv_labels.append((total_diff[-1], f"$10^{{{np.log10(rv):g}}}$", color))

label_curve_ends(
    ax_rv_mag, rv_labels, (epochs - epochs[0]) / 365.25, "RV [km/s]", offset_floor
)

n_iterations = 6
eps_array = np.logspace(0, -5, n_iterations)
ncp_labels = []
for i, eps in enumerate(eps_array):
    (delta_ra_corrected, delta_dec_corrected, delta_ra, delta_dec, epochs) = (
        compute_perspective_corrected_ra_dec(dec=(90 - eps))
    )
    if i == n_iterations - 1:
        ax_ncp_vis.plot(delta_ra_corrected, delta_dec_corrected, color="rebeccapurple")

        ax_ncp_vis.scatter(
            delta_ra_corrected[0],
            delta_dec_corrected[0],
            marker="*",
            s=50,
            color="k",
            zorder=20,
        )

    diff_ra = delta_ra - delta_ra_corrected
    diff_dec = delta_dec - delta_dec_corrected
    total_diff = np.hypot(diff_ra, diff_dec)
    # i == 0 (dec = 80 deg, the default) is identical to the offset floor
    if 0 < i < n_iterations - 1:
        color = plt.cm.Purples(0.35 + 0.65 * (i - 1) / (n_iterations - 3))
        ax_ncp_mag.plot((epochs - epochs[0]) / 365.25, total_diff, color=color)
        ncp_labels.append((total_diff[-1], f"$10^{{{np.log10(eps):g}}}$", color))

label_curve_ends(
    ax_ncp_mag,
    ncp_labels,
    (epochs - epochs[0]) / 365.25,
    r"$90^\circ - \epsilon$ [deg]",
    offset_floor,
)

for a in fig.axes:
    a.set_box_aspect(1)  # all panels square

plt.savefig("perspective_effects.png", dpi=250)

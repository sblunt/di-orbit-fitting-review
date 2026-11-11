import matplotlib.pyplot as plt
import numpy as np
from astropy import constants as cst
from astropy import units as u
from astropy.coordinates import SkyCoord, get_body_barycentric
from astropy.time import Time
from orbitize import kepler

sma = 10
ecc = 0.5
inc = np.pi / 4
tau = 0
pan = np.pi / 4
aop = np.pi / 4
tau_ref_epoch = 0
m1 = 1
m2 = 2
mtot = m1 + m2
plx = 10

period = np.sqrt(sma**3 / mtot)
epoch0 = 58400
epochs = np.linspace(epoch0, epoch0 + 10 * 365.25, int(1e3)) + tau_ref_epoch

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


ra = 89.014303 * u.degree
dec = 45 * u.degree
dist = (1 / (1e-3 * plx)) * u.pc
pm_ra_cosdec = 0 * (u.mas / u.yr)
pm_dec = 0 * (u.mas / u.yr)

ltt_per_year_array = []
rv_array = np.logspace(-1, 4, int(1e2)) * u.km / u.s
for rv in rv_array:
    xyz_coord = SkyCoord(
        ra=ra,
        dec=dec,
        distance=dist,
        pm_ra_cosdec=pm_ra_cosdec,
        pm_dec=pm_dec,
        radial_velocity=rv,
        frame="icrs",
    )

    v_x = xyz_coord.velocity.d_x
    v_y = xyz_coord.velocity.d_y
    v_z = xyz_coord.velocity.d_z

    # add changing distance between Earth and barycenter due to Earth's orbit
    earth_pos = get_body_barycentric("earth", Time(epochs, format="mjd"))

    # calculate LOS distance between Earth and barycenter at each epoch
    x_at_epochs = (
        xyz_coord.cartesian.x + xyz_coord.velocity.d_x * (epochs - epochs[0]) * u.day
    )
    y_at_epochs = (
        xyz_coord.cartesian.y + xyz_coord.velocity.d_y * (epochs - epochs[0]) * u.day
    )
    z_at_epochs = (
        xyz_coord.cartesian.z + xyz_coord.velocity.d_z * (epochs - epochs[0]) * u.day
    )
    distance_no_earth = np.sqrt(
        (x_at_epochs) ** 2 + (y_at_epochs) ** 2 + (z_at_epochs**2)
    )
    distance_plus_earth = np.sqrt(
        (x_at_epochs - earth_pos.x) ** 2
        + (y_at_epochs - earth_pos.y) ** 2
        + ((z_at_epochs - earth_pos.z) ** 2)
    )

    # compute light travel time vs epoch
    ltt_noearth = (distance_no_earth - distance_no_earth[0]) / cst.c
    ltt = (distance_plus_earth - distance_plus_earth[0]) / cst.c

    ltt_per_year = (ltt / ((epochs - epochs[0]) * u.day)).to(u.hr / u.yr).value
    ltt_per_year_array.append(np.nanmedian(ltt_per_year))

    # compute emission times
    # NOTE: positive RV means moving away from the observer, which makes ltt > 0, which means
    # photon was observed later than it was emitted (correct)

    emission_epochs = (epochs * u.day - ltt).to(u.day)
    emission_epochs_noearth = (epochs * u.day - ltt_noearth).to(u.day)
    emission_epochs_noearth_yr = Time(emission_epochs_noearth, format="mjd").decimalyear

    epochs_yr = Time(epochs, format="mjd").decimalyear
    emission_epochs_yr = Time(emission_epochs, format="mjd").decimalyear

    if rv == rv_array[-1]:
        fig, ax = plt.subplots(3, 1, sharex=True, figsize=(8, 8))
        plt.subplots_adjust(hspace=0)
        ax[0].plot(epochs_yr, delta_ra, color="rebeccapurple", label="no LTT (1)")
        ax[1].plot(epochs_yr, delta_dec, color="rebeccapurple")
        ax[0].plot(
            emission_epochs_yr,
            delta_ra,
            color="grey",
            ls="--",
            label="with LTT, including Earth motion (2)",
        )
        ax[1].plot(emission_epochs_yr, delta_dec, color="grey", ls="--")
        ax[0].plot(
            emission_epochs_noearth_yr,
            delta_ra,
            color="grey",
            ls="-",
            alpha=0.5,
            label="with LTT, excluding Earth motion (3)",
        )
        ax[1].plot(
            emission_epochs_noearth_yr,
            delta_dec,
            color="grey",
            ls="-",
            alpha=0.5,
        )

        # plot the differences
        delta_ra_emission_times = np.interp(emission_epochs_yr, epochs_yr, delta_ra)
        delta_dec_emission_times = np.interp(emission_epochs_yr, epochs_yr, delta_dec)
        delta_ra_emission_times_noearth = np.interp(
            emission_epochs_yr,
            emission_epochs_noearth_yr,
            delta_ra_emission_times,
        )
        delta_dec_emission_times_noearth = np.interp(
            emission_epochs_yr,
            emission_epochs_noearth_yr,
            delta_dec_emission_times,
        )

        ax[2].plot(
            emission_epochs_yr,
            np.hypot(
                delta_ra_emission_times - delta_ra, delta_dec_emission_times - delta_dec
            ),
            color="rebeccapurple",
            ls="--",
            label="(2) - (1)",
        )

        ax[2].plot(
            emission_epochs_yr,
            np.hypot(
                delta_ra_emission_times - delta_ra_emission_times_noearth,
                delta_dec_emission_times - delta_dec_emission_times_noearth,
            ),
            color="grey",
            alpha=0.5,
            label="(2) - (3)",
        )
        ax[2].set_yscale("log")
        ax[2].set_ylabel("O-C [mas]")

        ax[1].set_xlabel("$\\Delta$t [jday]")
        ax[0].set_ylabel("$\\Delta$RA [mas]")
        ax[1].set_ylabel("$\\Delta$decl [mas]")
        ax[0].legend(loc="upper right")
        ax[2].legend(loc="upper right")

        ax[2].set_ylim(2e-5, 1e2)
        ax[2].set_xlabel("epoch [year]")
        plt.savefig("ltt_visual.png", dpi=250)

figure = plt.figure(figsize=(5, 5))
plt.plot(rv_array, ltt_per_year_array, color="k")
plt.xscale("log")
plt.yscale("log")
plt.xlabel("barycenter RV [km s$^{-1}$]")
plt.ylabel("$\\Delta$light travel time [hrs yr$^{-1}$]")
plt.savefig("ltt_magnitudes.png", dpi=250)

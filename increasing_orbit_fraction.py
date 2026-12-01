import time

start = time.perf_counter()


import copy
import multiprocessing as mp
from pathlib import Path

import corner
import matplotlib.pyplot as plt
import numpy as np
from astropy import table
from orbitize import kepler, marginalizer, priors, read_input, results, sampler, system

script_dir = Path(__file__).resolve().parent

np.random.seed(5)

run_fits = False
make_plots = True
n_cpu = mp.cpu_count()

mtot = 1
mtot_err = 0.1
plx = 50
ecc = 0.5
inc_deg = 45
omega_deg = 45
Omega_deg = 45
tau = 0.8
sma_prior_min = 0.1  # au
sma_prior_max = 200  # au
period_prior_min_yr = np.sqrt(sma_prior_min**3 / mtot)  # [yr]
period_prior_max_yr = np.sqrt(sma_prior_max**3 / mtot)  # [yr]

orbit_fracs = [1, 15, 100]
indices_to_run = [0, 2]
true_smas = np.zeros(len(orbit_fracs))
markers = ["o", "^", "+"]
colors = ["rebeccapurple", "grey", "hotpink"]
labels = [f"{orbit_frac}% orbital coverage" for orbit_frac in orbit_fracs]
tau_ref_epoch = 0


def generate_synthetic_data(
    orbit_frac,
    mtot,
    plx,
    ecc=0.5,
    inc=np.pi / 4,
    argp=np.pi / 4,
    lan=np.pi / 4,
    tau=0.8,
    num_obs=4,
    unc=2,
    tau_ref_epoch=0,
):
    """Generate an orbitize-table of synethic data

    Args:
        orbit_frac (float): percentage of orbit covered by synthetic data
        mtot (float): total mass of the system [M_sol]
        plx (float): parallax of system [mas]
        num_obs (int): number of observations to generate
        unc (float): uncertainty on all simulated RA & Dec measurements [mas]
        TODO: fill in other params

    Returns:
        2-tuple:
            - `astropy.table.Table`: data table of generated synthetic data
            - float: the semimajor axis of the generated data
    """

    # calculate RA/Dec at three observation epochs
    # `num_obs` epochs between ~2000 and ~2003 [MJD]
    observation_epochs = np.linspace(51550.0, 52650.0, num_obs)
    num_obs = len(observation_epochs)

    # calculate the orbital fraction
    orbit_coverage = (max(observation_epochs) - min(observation_epochs)) / 365.25
    period = 100 * orbit_coverage / orbit_frac
    sma = (period**2 * mtot) ** (1 / 3)

    # calculate RA/Dec at three observation epochs
    # `num_obs` epochs between ~2000 and ~2003 [MJD]
    ra, dec, _, _ = kepler.calc_orbit(
        observation_epochs,
        sma,
        ecc,
        inc,
        argp,
        lan,
        tau,
        plx,
        mtot,
        tau_ref_epoch=tau_ref_epoch,
    )

    # add Gaussian noise to simulate measurement
    ra += np.random.normal(scale=unc, size=num_obs)
    dec += np.random.normal(scale=unc, size=num_obs)

    # define observational uncertainties
    ra_err = dec_err = np.ones(num_obs) * unc

    data_table = table.Table(
        [observation_epochs, [1] * num_obs, ra, ra_err, dec, dec_err],
        names=("epoch", "object", "raoff", "raoff_err", "decoff", "decoff_err"),
    )
    # read into orbitize format
    data_table = read_input.read_file(data_table)

    return data_table, sma


if __name__ == "__main__":
    fig, ax = plt.subplots(2, 1, sharex=True)
    fig.subplots_adjust(hspace=0)

    corner_fig = None

    for i, orbit_frac in enumerate(orbit_fracs):  # % coverage
        if i in indices_to_run:
            data_table, true_smas[i] = generate_synthetic_data(
                orbit_frac,
                mtot,
                plx,
                ecc=ecc,
                inc=np.radians(inc_deg),
                argp=np.radians(omega_deg),
                lan=np.radians(Omega_deg),
                tau=tau,
                num_obs=10,
                unc=1,
                tau_ref_epoch=tau_ref_epoch,
            )

            print(f"generated sma: {true_smas[i]:.2f} au")

            num_secondary_bodies = 1

            sys = system.System(
                num_secondary_bodies,
                data_table,
                mtot,
                plx,
                mass_err=mtot_err,
                tau_ref_epoch=tau_ref_epoch,
                fitting_basis="OFTeIBasis",
            )

            sys.convert_data_table_radec2seppa()

            epochs = sys.data_table["epoch"]
            seps = sys.data_table["quant1"]
            pas = sys.data_table["quant2"]
            sep_errs = sys.data_table["quant1_err"]
            pa_errs = sys.data_table["quant2_err"]
            sep_pa_covars = np.zeros(len(seps))

            if make_plots:
                ax[0].errorbar(
                    epochs,
                    seps,
                    sep_errs,
                    ls="",
                    marker=markers[i],
                    color=colors[i],
                    label=labels[i],
                )
                ax[1].errorbar(
                    epochs, pas, pa_errs, ls="", marker=markers[i], color=colors[i]
                )
                if i == len(orbit_fracs) - 1:
                    ax[1].set_xlabel("mjd")
                    ax[1].set_ylabel("PA [deg]")
                    ax[0].set_ylabel("sep [mas]")
                    ax[0].legend()
                    fig.savefig(f"{script_dir}/orbit_frac_comp.png", dpi=250)

            ntemps = 20
            nwalkers = 1_000
            n_burn_steps = 10_000  # 10,000 is orbitize standard pre v4
            nsteps = 20_000 * nwalkers  # 50,000 * nwalkers is orbitize standard pre v4
            thin = 10
            n_threads = mp.cpu_count()

            sma_prior = priors.LogUniformPrior(sma_prior_min, sma_prior_max)

            period_prior = priors.LogUniformPrior(
                period_prior_min_yr,
                period_prior_max_yr,
            )

            sys.sys_priors[sys.param_idx["sma1"]] = priors.LogUniformPrior(
                sma_prior_min, sma_prior_max
            )
            sys.sys_priors[sys.param_idx["per1"]] = priors.LogUniformPrior(
                period_prior_min_yr, period_prior_max_yr
            )

            if run_fits:
                num_prevrun_steps = 16000
                prev_result_filename = f"{script_dir}/interrupted_oftEi_mc_results_{orbit_frac}percent_coverage_{num_prevrun_steps}steps.hdf5"

                mySampler = sampler.MCMC(
                    sys,
                    num_temps=ntemps,
                    num_walkers=nwalkers,
                    num_threads=n_threads,  # OFTeI marginalizer is automatically constructed
                    prev_result_filename=prev_result_filename,
                )
                assert type(mySampler.marginalizers[0]) == marginalizer.OFTeI_seppa

                output_filename = (
                    f"{script_dir}/oftEi_mc_results_{orbit_frac}percent_coverage.hdf5"
                )

                mySampler.run_sampler(
                    10,  # nsteps,
                    burn_steps=0,  # n_burn_steps,
                    thin=thin,
                    periodic_save_freq=200,
                    output_filename=output_filename,
                )

                mySampler.results.save_results(output_filename)
            print(f"The fit took: {(time.perf_counter() - start) / 60:.1f} mins.\n")

            if make_plots:
                # load results
                myResults = results.Results()
                myResults.load_results(
                    f"{script_dir}/oftEi_mc_results_{orbit_frac}percent_coverage.hdf5"
                )

                post2plot = copy.copy(myResults.post[:, :-2])
                post2plot[:, 0] *= true_smas[0] / true_smas[i]
                for j in [2, 3, 4]:
                    post2plot[:, j] = np.degrees(
                        post2plot[:, j]
                    )  # convert angles from rad to deg
                # add mtot so we can plot it
                mtot_post = (
                    myResults.post[:, 0] ** 3 / myResults.post[:, 6] ** 2
                ).reshape(-1, 1)
                post2plot = np.append(post2plot, mtot_post, axis=1)

                corner_fig = corner.corner(
                    post2plot,
                    hist_kwargs={"density": True, "lw": (i + 1), "alpha": 0.5},
                    color=colors[i],
                    range=[
                        (20, 120),
                        (0, 1),
                        (0, 180),
                        (0, 360),
                        (0, 360),
                        (0, 1),
                        # (0, period_prior_max_yr),
                        (0, 2),
                    ],
                    plot_datapoints=False,
                    plot_density=False,
                    bins=30 if orbit_frac == 100 else 50,
                    levels=[0.5, 0.8],
                    smooth=True,
                    contour_kwargs={"alpha": [0.25, 0.5], "lw": (i + 1)},
                    fig=corner_fig,
                    labels=[
                        "a [au]",
                        "e",
                        "$i$ [deg]",
                        "$\\omega_{{\\mathrm{{P}}}}$ [deg]",
                        "$\\Omega$ [deg]",
                        "$\\tau_{{0}}$",
                        # "P$_{{\\rm orb}}$ [yr]",
                        "M$_{\\mathrm{{tot}}}$ [M$_{{\\odot}}$]",
                    ],
                    # truths=[
                    #     true_smas[i],
                    #     ecc,
                    #     inc_deg,
                    #     omega_deg,
                    #     Omega_deg,
                    #     tau,
                    ##  np.sqrt(true_smas[i] ** 3 / mtot),
                    #     mtot,
                    # ],
                )
    corner_fig.savefig(f"{script_dir}/orbit_frac_comp_corner.png", dpi=250)

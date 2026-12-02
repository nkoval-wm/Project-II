"""Starter script for PHYS690 Project 2.

Complete the TODOs so this file independently reproduces the analysis in the
notebook. Run it from the repository root. Do not depend on notebook state.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib.pyplot as plt
import emcee
import numpy as np
import pandas as pd
from scipy.constants import c
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import least_squares
from scipy.linalg import cholesky, cho_factor, cho_solve
from scipy.optimize import minimize
from numpy.polynomial.legendre import leggauss

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
FIGURE_DIR = ROOT / "figures"
OUTPUT_DIR = ROOT / "outputs"
DATA_URL = "https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/main/Pantheon%2B_Data/4_DISTANCES_AND_COVAR/Pantheon%2BSH0ES.dat"
COV_URL = "https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/main/Pantheon%2B_Data/4_DISTANCES_AND_COVAR/Pantheon%2BSH0ES_STAT%2BSYS.cov"
H0 = 70.0  # km s^-1 Mpc^-1; its degeneracy with M_B is absorbed by M_B.
C_KM_S = c / 1000.0
PARAMETER_NAMES = ["Omega_m", "w0", "wa", "M_B"]
BOUNDS = np.array([[0.05, 0.60], [-2.5, -0.3], [-5.0, 5.0], [-20.0, -18.0]])


def load_data():
    """Download the public files and return selected data and covariance."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    data_path = DATA_DIR / "Pantheon+SH0ES.dat"
    cov_path = DATA_DIR / "Pantheon+SH0ES_STAT+SYS.cov"
    if not data_path.exists():
        urlretrieve(DATA_URL, data_path)
    if not cov_path.exists():
        urlretrieve(COV_URL, cov_path)
    table = pd.read_csv(data_path, sep=r"\s+")
    raw = np.fromstring(cov_path.read_text(), sep=" ")
    n_cov = int(raw[0])
    covariance = raw[1:].reshape(n_cov, n_cov)
    if n_cov != len(table):
        raise ValueError(f"Covariance dimension {n_cov} != table rows {len(table)}")
    
    mask = (table["IS_CALIBRATOR"] == 0) & (table["zHD"] > 0.01)
    selected = table.loc[mask]
    cov_selected = covariance[np.ix_(mask, mask)]
    return selected, cov_selected



def e_of_z(z, omega_m, w0, wa):
    return np.sqrt(
        omega_m * (1 + z)**3
        + (1 - omega_m) * (1 + z)**(3 * (1 + w0 + wa))
        * np.exp(-3 * wa * z / (1 + z))
    )

def apparent_magnitude_model(z, parameters, n_quad=32):
    omega_m, w0, wa, M_B = parameters
    nodes, weights = leggauss(n_quad)
    z = np.asarray(z, dtype=float)

    z_nodes = (z[:, None] / 2) * (nodes + 1)
    integral = (z / 2) * np.sum(
        weights / e_of_z(z_nodes, omega_m, w0, wa),
        axis=1,
    )
    d_l = (1 + z) * C_KM_S / H0 * integral
    return 5 * np.log10(d_l) + 25 + M_B


def whitened_residual(parameters, z, magnitude, L):
    r = magnitude - apparent_magnitude_model(z, parameters)
    return solve_triangular(L, r, lower=True)


def chi_square(parameters, z, magnitude, L):
    r = magnitude - apparent_magnitude_model(z, parameters)
    if not np.isfinite(r).all():
        return np.inf

    y = solve_triangular(L, r, lower=True, check_finite=False)
    return y @ y


def log_prior(parameters):
    for p in range(len(BOUNDS)):
        if not BOUNDS[p][0] < parameters[p] < BOUNDS[p][1]:
            return -np.inf
    return 0

def log_likelihood(parameters, z, magnitude, L):
    chi2 = chi_square(parameters, z, magnitude, L)
    log_det_C = 2 * np.log(np.diag(L)).sum()
    return -0.5 * (chi2 + log_det_C + len(magnitude) * np.log(2 * np.pi))


def log_posterior(parameters, z, magnitude, L):
    prior = log_prior(parameters)
    if not np.isfinite(prior):
        return -np.inf

    return prior + log_likelihood(parameters, z, magnitude, L)


def run_emcee_ensemble(initial_positions, z, magnitude, L,
                       burnin_steps, production_steps, seed):
    np.random.seed(seed)
    n_walkers, n_parameters = initial_positions.shape

    sampler = emcee.EnsembleSampler(
        n_walkers, n_parameters, log_posterior,
        args=(z, magnitude, L),
    )
    burnin_state = sampler.run_mcmc(initial_positions, burnin_steps)
    sampler.reset()
    sampler.run_mcmc(burnin_state, production_steps)
    return sampler

def negative_log_likelihood(parameters, z, magnitude, L):
    return -log_likelihood(parameters, z, magnitude, L)

def split_rhat(chains_by_run):
    chains = np.asarray(chains_by_run)
    n_chains, n_draws, n_parameters = chains.shape
    half = n_draws // 2
    split = np.concatenate([chains[:, :half], chains[:, -half:]], axis=0)
    n = split.shape[1]
    within = np.mean(np.var(split, axis=1, ddof=1), axis=0)
    between = n * np.var(np.mean(split, axis=1), axis=0, ddof=1)
    variance_estimate = ((n - 1) / n) * within + between / n
    return np.sqrt(variance_estimate / within)

def run(args): 
    # TODO: Complete the full pipeline:
    # 1. Load selected data and Cholesky-factor the full covariance submatrix.
    # 2. Fit LambdaCDM [Omega_m, M_B] and w0waCDM [Omega_m,w0,wa,M_B]
    #    with bounded scipy.optimize.least_squares on whitened residuals.
    # 3. Run four independent emcee ensembles, each with >= 48 walkers for
    #    this four-dimensional problem. Use burn-in then reset before production.
    # 4. Inspect acceptance fractions and traces. Use sampler.get_autocorr_time()
    #    for integrated autocorrelation time; estimate ESS and split-Rhat across
    #    independent ensemble runs, not by treating coupled walkers as chains.
    # 5. Compare the broad wa prior with a narrower -2 < wa < 2 prior by
    #    rejection-filtering broad-prior draws if those chains sample that range.
    # 6. Save Hubble, covariance, MCMC diagnostic, posterior, and predictive
    #    plots; save posterior draws plus summary, diagnostic, and sensitivity CSVs.
    


    selected, cov_selected = load_data()
    print(f"Selected {len(selected)} entries (IS_CALIBRATOR == 0, zHD > 0.01).")

    OUTPUT_DIR.mkdir(exist_ok=True)
    z = selected["zHD"].to_numpy()
    magnitude = selected["m_b_corr"].to_numpy()
    L = cholesky(cov_selected, lower=True)
    midpoint = BOUNDS.mean(axis=1)
    lcdm_bounds = BOUNDS.copy()
    lcdm_bounds[1] = [-1.0, -1.0]
    lcdm_bounds[2] = [0.0, 0.0]

    lcdm_midpoint = midpoint.copy()
    lcdm_midpoint[1] = -1.0
    lcdm_midpoint[2] = 0.0

    mag_err = np.sqrt(np.diag(cov_selected))
    fig, ax = plt.subplots()
    ax.errorbar(
        selected["zHD"],
        selected["m_b_corr"],
        yerr=mag_err,
        fmt=".",
        markersize=3,
        capsize=0,
        alpha=0.5,
        label="Diagonal uncertainties",
    )
    ax.set_xscale("log")
    ax.set_xlabel("Redshift (zHD)")
    ax.set_ylabel("Standardized apparent magnitude (m_b_corr)")
    ax.set_title("Pantheon+ Hubble diagram")
    ax.legend()
    fig.tight_layout()
    figures_dir = FIGURE_DIR
    figures_dir.mkdir(exist_ok=True)
    fig.savefig(figures_dir / "pantheon_hubble_diagram.png", dpi=200)
    plt.close(fig)

    R = cov_selected / np.outer(mag_err, mag_err)

    fig, ax = plt.subplots()
    image = ax.imshow(
        R[:25, :25], cmap="coolwarm", vmin=-0.1, vmax=0.1,
        interpolation="nearest",
    )
    ax.grid(False)
    ax.set_xlabel("Selected entry index")
    ax.set_ylabel("Selected entry index")
    ax.set_title("Pantheon+ magnitude error correlations")
    fig.colorbar(image, ax=ax, label="Correlation coefficient")
    fig.tight_layout()
    fig.savefig(figures_dir / "pantheon_covariance.png", dpi=200)
    plt.close(fig)

    fit_lcdm = minimize(
        negative_log_likelihood,
        x0=lcdm_midpoint,
        args=(z, magnitude, L),
        bounds=lcdm_bounds,
        method="L-BFGS-B",
    )

    fit_w0wa = minimize(
        negative_log_likelihood,
        x0=midpoint,
        args=(z, magnitude, L),
        bounds=BOUNDS,
        method="L-BFGS-B",
    )
    N_WALKERS = 48
    N_ENSEMBLES = 4
    burnin_steps = args.warmup
    production_steps = args.steps
    walker_rng = np.random.default_rng(args.seed)
    rows = []
    walker_center = fit_w0wa.x
    n_parameters = len(walker_center)

    J = least_squares(
        whitened_residual,
        x0=fit_w0wa.x,
        args=(z, magnitude, L),
        max_nfev=1,
    ).jac

    parameter_covariance = np.linalg.inv(J.T @ J)

    walker_spread = np.linalg.cholesky(parameter_covariance)

    for N in range(N_ENSEMBLES):
        seed = args.seed + N + 1
        offsets = walker_rng.normal(size=(N_WALKERS, n_parameters))
        init_positions = walker_center + 0.01 * (offsets @ walker_spread.T)


        sampler = run_emcee_ensemble(
            init_positions, z, magnitude, L,
            burnin_steps, production_steps, seed,
        )
        rows.append({
            "sampler": sampler,
            "chains": sampler.get_chain(),
            "acceptances": sampler.acceptance_fraction.mean(),
            "tau": sampler.get_autocorr_time(tol=0),
        })

    ensemble_results = pd.DataFrame(rows)
    samplers = ensemble_results["sampler"].tolist()
    production_chains = np.stack(ensemble_results["chains"].tolist())
    acceptance = ensemble_results["acceptances"].to_numpy()
    tau_by_ensemble = np.stack(ensemble_results["tau"].tolist())

    ensemble_diagnostics = pd.DataFrame(
        tau_by_ensemble,
        columns=[f"tau_{name}" for name in PARAMETER_NAMES],
        index=pd.Index(range(1, N_ENSEMBLES + 1), name="ensemble"),
    )
    ensemble_diagnostics["mean_acceptance"] = acceptance
    print("Production chain shape:", production_chains.shape)
    print(ensemble_diagnostics.round(3))


    walker_traces = production_chains[:, :, 0, :]
    rhat_vals = split_rhat(walker_traces)
    ess_by_ensemble = production_steps * N_WALKERS / tau_by_ensemble
    ess = ess_by_ensemble.sum(axis=0)

    diagnostics = pd.DataFrame({
        "rhat": rhat_vals,
        "ess": ess,
    }, index=PARAMETER_NAMES)

    fig, axes = plt.subplots(
        n_parameters, 1, figsize=(10, 8), sharex=True, constrained_layout=True
    )
    for p, ax in enumerate(axes):
        for N in range(N_ENSEMBLES):
            ax.plot(walker_traces[N, :, p], lw=0.6, label=f"Ensemble {N + 1}")
        ax.set_ylabel(PARAMETER_NAMES[p])
        ax.legend(fontsize=8, ncol=2)

    axes[-1].set_xlabel("Production step")
    figures_dir = FIGURE_DIR
    figures_dir.mkdir(exist_ok=True)
    fig.savefig(figures_dir / "pantheon_mcmc_diagnostics.png", dpi=200)
    plt.close(fig)

    print(diagnostics.round(3))

    diagnostic_rows = []
    for N in range(N_ENSEMBLES):
        for p, parameter_name in enumerate(PARAMETER_NAMES):
            diagnostic_rows.append({
                "ensemble": N + 1,
                "parameter": parameter_name,
                "mean_acceptance": acceptance[N],
                "tau": tau_by_ensemble[N, p],
                "ensemble_ess": ess_by_ensemble[N, p],
                "combined_ess": diagnostics.loc[parameter_name, "ess"],
                "split_rhat": diagnostics.loc[parameter_name, "rhat"],
            })

    pd.DataFrame(diagnostic_rows).to_csv(
        OUTPUT_DIR / "pantheon_chain_diagnostics.csv", index=False
    )


    flat_chains = []
    for sampler in samplers:
        flat_chains.append(sampler.get_chain(flat=True))

    posterior_draws = np.concatenate(flat_chains, axis=0)
    posterior_draws_df = pd.DataFrame(posterior_draws, columns=PARAMETER_NAMES)

    summary_rows = []
    for parameter_name in PARAMETER_NAMES:
        posterior_values = posterior_draws_df[parameter_name]
        summary_rows.append({
            "parameter": parameter_name,
            "posterior_mean": posterior_values.mean(),
            "posterior_median": posterior_values.median(),
            "68% confidence interval lower": posterior_values.quantile(0.16),
            "68% confidence interval upper": posterior_values.quantile(0.84),
            "95% confidence interval lower": posterior_values.quantile(0.025),
            "95% confidence interval upper": posterior_values.quantile(0.975),
        })

    posterior_summary_df = pd.DataFrame(summary_rows)
    posterior_summary_df["LambdaCDM best fit"] = fit_lcdm.x
    posterior_summary_df["w0waCDM best fit"] = fit_w0wa.x
    posterior_summary_df["local parameter sd"] = np.sqrt(np.diag(parameter_covariance))
    posterior_covariance_df = posterior_draws_df[PARAMETER_NAMES].cov()
    posterior_correlation_df = posterior_draws_df[PARAMETER_NAMES].corr()

    print(posterior_summary_df)
    print(posterior_covariance_df)


    fig, axes = plt.subplots(3, 3, figsize=(8, 6), constrained_layout=True)
    plot_samples_df = posterior_draws_df.iloc[::20]

    for i in range(3):
        for j in range(3):
            ax = axes[i, j]
            row_name = PARAMETER_NAMES[i]
            column_name = PARAMETER_NAMES[j]

            if i == j:
                ax.hist(posterior_draws_df[row_name], bins=45, density=True, alpha=0.75)
                ax.axvline(fit_w0wa.x[i], color="black", ls="--")
            elif i > j:
                ax.scatter(plot_samples_df[column_name], plot_samples_df[row_name],
                        s=3, alpha=0.12)
                ax.scatter(fit_w0wa.x[j], fit_w0wa.x[i], marker="*", color="gold",
                        edgecolor="black")
            else:
                correlation = posterior_correlation_df.loc[row_name, column_name]
                ax.text(0.5, 0.5, f"r = {correlation:.2f}", ha="center", va="center",
                        transform=ax.transAxes)
                ax.set_axis_off()

            if i == 2:
                ax.set_xlabel(column_name)
            if j == 0 and i > j:
                ax.set_ylabel(row_name)

    figures_dir = FIGURE_DIR
    figures_dir.mkdir(exist_ok=True)
    fig.savefig(figures_dir / "pantheon_posterior.png", dpi=200)
    plt.close(fig)

    mask = posterior_draws_df["wa"].abs() < 2
    narrow_draws_df = posterior_draws_df.loc[mask]

    print(f"Narrow prior retained {len(narrow_draws_df):,} of {len(posterior_draws_df):,} draws.")

    quantiles = [0.025, 0.16, 0.50, 0.84, 0.975]
    prior_comparison = pd.concat({
        "Broad prior": posterior_draws_df.quantile(quantiles).T,
        "Narrow prior": narrow_draws_df.quantile(quantiles).T,
    }, axis=1)
    print(prior_comparison)


    outputs_dir = OUTPUT_DIR
    outputs_dir.mkdir(exist_ok=True)
    posterior_summary_df.to_csv(outputs_dir / "pantheon_parameter_summary.csv", index=False)
    np.savez_compressed(
        outputs_dir / "pantheon_posterior_samples.npz",
        production_chains=production_chains,
        parameter_names=np.asarray(PARAMETER_NAMES),
    )

    prior_to_save = prior_comparison.copy()
    prior_to_save[("Broad prior", "n_draws")] = len(posterior_draws_df)
    prior_to_save[("Narrow prior", "n_draws")] = len(narrow_draws_df)

    prior_to_save.to_csv(
        outputs_dir / "pantheon_prior_sensitivity.csv", index_label="parameter"
    )

    model_names = ["Observed data", "Replicated data"]

    def residual(magnitude, model):
        return magnitude - model


    rng = np.random.default_rng(2048)
    z = selected["zHD"].to_numpy()
    magnitude = selected["m_b_corr"].to_numpy()
    draw_indices = rng.choice(len(posterior_draws), size=200, replace=False)

    m_theta_draws = []
    m_rep_draws = []
    cwrs = []

    for parameters in posterior_draws[draw_indices]:
        m_theta = apparent_magnitude_model(z, parameters)
        z_distr = rng.normal(size=len(z))
        m_rep = m_theta + L @ z_distr

        m_theta_residual = residual(magnitude, m_theta)
        m_rep_residual = residual(m_rep, m_theta)

        theta_y = solve_triangular(L, m_theta_residual, lower=True)
        rep_y = solve_triangular(L, m_rep_residual, lower=True)

        cwrs.append([theta_y @ theta_y, rep_y @ rep_y])
        m_theta_draws.append(m_theta)
        m_rep_draws.append(m_rep)

    predictive_results = pd.DataFrame(cwrs, columns=model_names)
    print(predictive_results.quantile([0.16, 0.50, 0.84]).round(1))


    m_median = np.median(m_theta_draws, axis=0)
    m_lower, m_upper = np.quantile(m_rep_draws, [0.16, 0.84], axis=0)
    order = np.argsort(z)

    fig, ax = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    ax[0].vlines(z, m_lower, m_upper, alpha=0.2, label="68% predictive intervals")
    ax[0].plot(z, magnitude, ".", ms=2, label="Observed magnitudes")
    ax[0].plot(z[order], m_median[order], label="Posterior median model")
    ax[0].set_xscale("log")
    ax[0].set_xlabel("Redshift (zHD)")
    ax[0].set_ylabel("Standardized apparent magnitude")
    ax[0].set_title("Observed Hubble diagram")
    ax[0].legend()

    ax[1].plot(z, m_rep_draws[0], ".", ms=2, label="Replicated magnitudes")
    ax[1].plot(z[order], m_theta_draws[0][order], label="Model for this draw")
    ax[1].set_xscale("log")
    ax[1].set_xlabel("Redshift (zHD)")
    ax[1].set_title("Replicated Hubble diagram")
    ax[1].legend()

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "pantheon_posterior_predictive.png", dpi=200)
    plt.close(fig)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2000,
                        help="production steps per walker, per ensemble")
    parser.add_argument("--warmup", type=int, default=500,
                        help="burn-in steps per walker, per ensemble")
    parser.add_argument("--seed", type=int, default=2202)
    run(parser.parse_args())

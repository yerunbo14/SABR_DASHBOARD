import numpy as np
from scipy.optimize import curve_fit


def SABR_market_vol(K, f, t_exp, alpha, beta, nu, rho):
    """Given a list of strike prices and SABR parameters, returns what the SABR
    model predicts the market volatility to be. Calculated from equations (2.17)
    and (2.18) in Hagan, Patrick S., Deep Kumar, Andrew S. Lesniewski, and
    Diana E. Woodward "Managing smile risk." The Best of Wilmott 1 (2002): 249-296.
    """
    output = np.zeros(len(K))

    for i in range(0, len(K)):
        if K[i] == f:  # ATM equation in Managing smile risk
            part_1 = (1.0 - beta) ** 2.0 * alpha**2.0 / (24.0 * f ** (2.0 - 2.0 * beta))
            part_2 = rho * beta * alpha * nu / (4.0 * f ** (1.0 - beta))
            part_3 = (2.0 - 3.0 * rho**2) * nu**2.0 / 24.0

            output[i] = (alpha / f ** (1 - beta)) * (
                1 + (part_1 + part_2 + part_3) * t_exp
            )

        else:
            logfK = np.log(f / K[i])
            fkbpow = (f * K[i]) ** ((1.0 - beta) / 2.0)
            z = nu * fkbpow * logfK / alpha
            xz = np.log((np.sqrt(1.0 - 2.0 * rho * z + z**2.0) + z - rho) / (1.0 - rho))

            part_1 = ((1.0 - beta) ** 2.0) * (alpha**2.0) / (24.0 * fkbpow**2.0)
            part_2 = (rho * beta * nu * alpha) / (4.0 * fkbpow)
            part_3 = (2.0 - 3.0 * rho**2) * nu**2.0 / 24.0
            part_4 = ((1.0 - beta) ** 2) * (logfK**2) / 24.0
            part_5 = ((1.0 - beta) ** 4) * (logfK**4) / 1920.0

            output[i] = (alpha * z * (1 + (part_1 + part_2 + part_3) * t_exp)) / (
                fkbpow * xz * (1 + part_4 + part_5)
            )

    return output


def atm_sigma_to_alpha(f, t_exp, sigma_atm, beta, nu, rho):
    """Returns alpha given the forward price, the at-the-money volatility, the
    time to exirpy (t_exp) and the other parameters in the SABR model by
    solving a cubic equation for alpha, equation (2.18) in Hagan, Patrick S.,
    Deep Kumar, Andrew S. Lesniewski, and Diana E. Woodward.
    "Managing smile risk." The Best of Wilmott 1 (2002): 249-296.
    """
    # The coeffceints of the polynomial we find the roots of
    p_3 = -sigma_atm
    p_2 = (1 + (2 - 3 * rho**2) * nu**2 * t_exp / 24) / f ** (1.0 - beta)
    p_1 = rho * beta * nu * t_exp / (4 * f ** (2 - 2 * beta))
    p_0 = (1 - beta) ** 2 * t_exp / (24 * f ** (3 - 3 * beta))
    coeffs = [p_0, p_1, p_2, p_3]

    r = np.roots(coeffs)  # find the roots of the cubic equation

    return r[(r.imag == 0) & (r.real >= 0)].real.min()


def SABR_calibration(f, t_exp, sigma_atm, beta, strikes, vols, guess):
    """Returns the parameters alpha, nu and rho given a parameter beta,
    forward price, a list of market volatilities and corrsponding strike
    spread. Instead of doing a regression in all three parameters, this method
    calculates alpha when needed from nu and rho. Hence a regression is done
    in only two variables.
    """

    def func_to_optimize(K, nu, rho):
        alpha = atm_sigma_to_alpha(f, t_exp, sigma_atm, beta, nu, rho)
        return SABR_market_vol(K, f, t_exp, alpha, beta, nu, rho)

    popt, pcov = curve_fit(
        func_to_optimize, strikes, vols, p0=(guess[1], guess[2]), maxfev=10000
    )

    nu = popt[0]
    rho = popt[1]
    alpha = atm_sigma_to_alpha(f, t_exp, sigma_atm, beta, nu, rho)

    return [alpha, nu, rho]

f = 0.0346
t_exp = 1.0
alpha = 0.05
beta = 0.5
nu = 0.2
rho = -0.3
K = np.array([f])
vol_atm = SABR_market_vol(K, f, t_exp, alpha, beta, nu, rho)
print("ATM Volatility:", vol_atm[0])
alpha_back = atm_sigma_to_alpha(f, t_exp, vol_atm[0], beta, nu, rho)
print("Recovered Alpha:", alpha_back)

f         = 3.46 / 100        # 远期利率 3.46%
sigma_atm = 15.92 / 100       # ATM vol 15.92%
strikes   = np.array([0.01, 0.015, 0.02, 0.025,0.03,0.035, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10])
vols      = np.array([0.5121, 0.3901, 0.3058, 0.2421, 0.1934, 0.1565, 0.1455, 0.1795, 0.2056, 0.2265, 0.2439, 0.2588, 0.2717])
beta      = 0.5
guess     = [0.15, 0.87, -0.5]
alpha, nu, rho = SABR_calibration(f, t_exp, sigma_atm, beta, strikes, vols, guess)
SABR_vols = SABR_market_vol(strikes, f, t_exp, alpha, beta, nu, rho)
print("Calibrated SABR parameters:")
print("Alpha:", alpha)
print("Nu:", nu)
print("Rho:", rho)
print("SABR Volatilities:", SABR_vols)

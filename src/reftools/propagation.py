"""Распространение сигнала в плазме: показатель преломления, частота отсечки, положение отсечки и пр."""

from typing import Iterable
import warnings

import numpy as np
import scipy.constants as const


def w_pe(ne:np.ndarray, T_e:float = 0) -> np.ndarray:
    """Плазменная частота (в СИ)

    Args:
        n (np.ndarray): концентрация электронов [m^-3]
        T_e (float): температура электронов [эВ]
    """
    m_e = const.m_e * (1 + (5 * T_e) / (const.physical_constants["electron mass energy equivalent in MeV"][0] * 1e6))
    return const.e * np.sqrt(ne / m_e / const.epsilon_0)


def w_ce(B:np.ndarray, T_e:float = 0) -> np.ndarray:
    """Электронная циклотронная частота (в СИ)

    Args:
        B (np.ndarray): внешнее магнитное поле [Тл]
        T_e (float): температура электронов [эВ]
    """
    m_e = const.m_e * (1 + (5 * T_e) / (const.physical_constants["electron mass energy equivalent in MeV"][0] * 1e6))
    return const.e * B / m_e


def f_cutoff(edensity:np.ndarray, B:np.ndarray=0, T_e:float=0, probing_mode:int=0) -> np.ndarray | float:
    """Частота отсечки (в СИ). Холодное

    Args:
        edensity (np.ndarray): электронная плотность [m^-3]
        B (np.ndarray): Магнитное поле [T]
        T_e (float): температура электронов [эВ]
        probing_mode (int): режим зондирования. 0 -- обыкновенная волна, 1 и -1  -- верхняя и нижняя необыкновенные

    Returns:
        np.ndarray: частота отсечки [Hz]
    """
    if type(probing_mode) is not int:
        raise TypeError(f'mode can be only int from -1, 0 or 1. 0 -- ordinary wave, 1 and -1 -- upper and lower extraordinary waves. Type {type(probing_mode)} was given.')
    elif probing_mode not in {-1, 0, 1}:
        raise ValueError(f'mode can be only int from -1, 0 or 1. 0 -- ordinary wave, 1 and -1 -- upper and lower extraordinary waves. {probing_mode} was given')
    
    w_ce_ = w_ce(B, T_e)
    w_pe_ = w_pe(edensity, T_e)
    
    return (np.sqrt(w_pe_**2 + (probing_mode * w_ce_ / 2)**2) + probing_mode * (w_ce_ / 2)) / (2 * np.pi)


def permittivity(
        frequency: float | Iterable[float],
        electron_density: np.ndarray, 
        magnetic_field: np.ndarray | None = None,
        T_e: float = 0, 
        probing_mode: int = 0
    ) -> np.ndarray:
    """Рассчитать диэлектрическую проницаемость холодной плазмы.

    Для обыкновенной волны используется магнитное поле без влияния на результат; 
    для необыкновенных волн оно обязательно. Если частота задана последовательностью, 
    результат вычисляется отдельно для каждой частоты.

    Args:
        frequency: Частота зондирования в герцах или набор частот.
        electron_density: Плотность электронов в м⁻³.
        magnetic_field: Магнитное поле в теслах; необходимо при ``probing_mode != 0``.
        T_e: Температура электронов в электронвольтах.
        probing_mode: Режим волны: 0 — обыкновенная, -1 или 1 — необыкновенная.

    Returns:
        Массив значений диэлектрической проницаемости.
    """

    if probing_mode != 0 and magnetic_field is None:
        raise ValueError("Magnetic field must be provided for extraordinary waves (probing_mode != 0).")
    if probing_mode == 0 and magnetic_field is not None:
        warnings.warn("Magnetic field is provided but will be ignored for ordinary wave (probing_mode == 0).")

    frequency = np.asarray(frequency, dtype=float).reshape(-1, 1) if isinstance(frequency, Iterable) else frequency

    angular_frequency = 2 * np.pi * frequency
    X = 1 - (w_pe(electron_density, T_e) / angular_frequency)**2
    Y = (w_ce(magnetic_field, T_e) / angular_frequency)**2 if magnetic_field is not None else 0

    return (X**2 - Y) / (X - Y)


def cutoff(
        frequency: float | Iterable, 
        x: np.ndarray, 
        electron_density: np.ndarray, 
        magnetic_field: np.ndarray = None,
        T_e: float = 0, 
        probing_mode: int = 0,
        with_l_eps: bool = False
    ) -> tuple[int | np.ndarray, float | np.ndarray, float | np.ndarray] | tuple[int | np.ndarray, float | np.ndarray, float | np.ndarray, float | np.ndarray]:
    """Положение отсечки в пространстве (в СИ)

    Предполагается, что ε(x) в начале массива строго положительна. Для первой смены знака,
    если она существует, возвращается индекс точки отсечки, её положение x, длина шага
    x[i] - x[i-1] и фактор l_ε = (dε/dx)^-1 в точке отсечки (при необходимости).

    Args:
        frequency (float | Iterable): частота зондирующего сигнала [Гц]
        x (np.ndarray): координаты вдоль траектории распространения [м]
        electron_density (np.ndarray): электронная плотность [м^-3]
        magnetic_field (np.ndarray): магнитное поле [Тл]
        frequency (float): частота зондирующего сигнала [Гц]
        T_e (float): температура электронов [эВ]
        probing_mode (int): режим зондирования
        with_l_eps (bool): если True, возвращает также фактор l_ε = (dε/dx)^-1 в точке отражения

    Returns:
        tuple[int | np.ndarray, float | np.ndarray, float | np.ndarray] | tuple[int | np.ndarray, float | np.ndarray, float | np.ndarray, float | np.ndarray]:
            индекс отсечки, положение отсечки, длина шага и, при необходимости, l_ε.
    """

    permittivity_profile = np.asarray(
        permittivity(frequency, electron_density, magnetic_field, T_e, probing_mode),
        dtype=float,
    )
    x = np.asarray(x, dtype=float)

    if permittivity_profile.ndim == 0:
        permittivity_profile = permittivity_profile.reshape(1)

    scalar_frequency = permittivity_profile.ndim == 1 and permittivity_profile.size == x.size
    if scalar_frequency:
        permittivity_profile = permittivity_profile[np.newaxis, :]

    cutoff_indices = np.full(permittivity_profile.shape[0], np.nan, dtype=int)
    positions = np.full(permittivity_profile.shape[0], np.nan)
    steps = np.full(permittivity_profile.shape[0], np.nan)
    l_eps = np.full(permittivity_profile.shape[0], np.nan)

    for i, profile in enumerate(permittivity_profile):
        if profile.size == 0:
            continue

        if profile[0] <= 0:
            warnings.warn("Assumption violated: permittivity must be positive at the beginning of the profile.")
            continue

        zero_indices = np.flatnonzero(np.isclose(profile, 0.0))
        if zero_indices.size != 0:
            cutoff_index = zero_indices[0]
        else:
            cutoff_indices_ = np.flatnonzero((profile[:-1] > 0) & (profile[1:] <= 0))
            if cutoff_indices_.size == 0:
                continue
            cutoff_index = cutoff_indices_[0] + 1

        cutoff_indices[i] = cutoff_index
        positions[i] = x[cutoff_index]
        if cutoff_index > 0:
            steps[i] = x[cutoff_index] - x[cutoff_index - 1]
        else:
            steps[i] = np.nan

        if with_l_eps:
            if cutoff_index > 0:
                dx = x[cutoff_index] - x[cutoff_index - 1]
                d_eps = profile[cutoff_index] - profile[cutoff_index - 1]
            else:
                dx = np.nan
                d_eps = np.nan

            if np.isclose(dx, 0.0) or np.isclose(d_eps, 0.0):
                l_eps[i] = np.nan
            else:
                l_eps[i] = dx / d_eps

    if scalar_frequency:
        if with_l_eps:
            return int(cutoff_indices[0]), positions[0], steps[0], l_eps[0]
        return int(cutoff_indices[0]), positions[0], steps[0]
    if with_l_eps:
        return cutoff_indices, positions, steps, l_eps
    return cutoff_indices, positions, steps
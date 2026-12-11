import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal, overload

import array_api_random as xpr
from array_api._2024_12 import Array, ArrayNamespaceFull

from ultrasphere._coordinates import (
    BranchingType,
    SphericalCoordinates,
    TCartesian,
    TSpherical,
)


def _random_sphere(
    shape: Sequence[int],
    dim: int,
    *,
    xp: ArrayNamespaceFull,
    device: Any,
    dtype: Any,
    surface: bool = False,
    rng: Any = None,
) -> Array:
    r"""
    Generate random points in a unit ball / sphere.

    Parameters
    ----------
    shape : Sequence[int]
        The shape of the output array.
    dim : int
        The dimension of the hypersphere.
    xp : ArrayNamespaceFull
        The array namespace.
    device : Any
        The device.
    dtype : Any
        The dtype.
    surface : bool, optional
        Whether to generate points on the surface of the hypersphere,
        by default False.
    rng : Any, optional
        The random number generator or seed, by default None.

    Returns
    -------
    Array
        The generated points.

    References
    ----------
    Barthe, F., Guédon, O., Mendelson, S., & Naor, A. (2005).
    A probabilistic approach to the geometry of the ? P n -ball.
    The Annals of Probability, 33. https://doi.org/10.1214/009117904000000874

    """
    stream = xpr.RngStream(rng)
    g = xpr.normal(
        stream(),
        (dim, *shape),
        scale=math.sqrt(1 / 2),
        xp=xp,
        device=device,
        dtype=dtype,
    )
    if surface:
        result = g / xp.linalg.vector_norm(g, axis=0)
    else:
        z = xpr.exponential(stream(), tuple(shape), xp=xp, device=device, dtype=dtype)[None, ...]
        result = g / xp.sqrt(xp.sum(g**2, axis=0, keepdims=True) + z)
    return xp.where(xp.isnan(result), xp.zeros_like(result), result)


@overload
def random_ball(
    c: SphericalCoordinates[TSpherical, TCartesian],
    *,
    shape: Sequence[int],
    xp: ArrayNamespaceFull,
    device: Any | None = ...,
    dtype: Any | None = ...,
    type: Literal["uniform"] = ...,
    rng: Any = ...,
    surface: bool = ...,
) -> Array: ...
@overload
def random_ball(
    c: SphericalCoordinates[TSpherical, TCartesian],
    *,
    shape: Sequence[int],
    xp: ArrayNamespaceFull,
    device: Any | None = ...,
    dtype: Any | None = ...,
    type: Literal["spherical"] = ...,
    rng: Any = ...,
    surface: Literal[False] = ...,
) -> Mapping[TSpherical | Literal["r"], Array]: ...
@overload
def random_ball(
    c: SphericalCoordinates[TSpherical, TCartesian],
    *,
    shape: Sequence[int],
    xp: ArrayNamespaceFull,
    device: Any | None = ...,
    dtype: Any | None = ...,
    type: Literal["spherical"] = ...,
    rng: Any = ...,
    surface: Literal[True] = ...,
) -> Mapping[TSpherical, Array]: ...
def random_ball(
    c: SphericalCoordinates[TSpherical, TCartesian],
    *,
    shape: Sequence[int],
    xp: ArrayNamespaceFull,
    device: Any | None = None,
    dtype: Any | None = None,
    type: Literal["uniform", "spherical"] = "uniform",
    rng: Any = None,
    surface: bool = False,
) -> Array | Mapping[TSpherical | Literal["r"], Array] | Mapping[TSpherical, Array]:
    r"""
    Generate random points in the unit ball / sphere.

    Parameters
    ----------
    shape : Sequence[int]
        The shape of the random points.
    device : Any | None, optional
        The device, by default None
    dtype : Any | None, optional
        The dtype, by default None
    type : Literal["uniform", "spherical"], optional
        The type of the random points, by default "uniform"
        If "uniform", the random points are uniformly distributed on the sphere.
        If "spherical", each spherical coordinate (and radius
        if surface=False) is uniformly distributed.
    rng : np.random.Generator | None, optional
        The random number generator, by default None
    surface : bool, optional
        Whether to generate random points on the surface of the sphere
        or inside the sphere, by default False

    Returns
    -------
    Mapping[TSpherical, Array] | Array | Mapping[TSpherical | Literal["r"], Array]
        The random points.

    References
    ----------
    Barthe, F., Guédon, O., Mendelson, S., & Naor, A. (2005).
    A probabilistic approach to the geometry of the ? P n -ball.
    The Annals of Probability, 33. https://doi.org/10.1214/009117904000000874

    Examples
    --------
    >>> from array_api_compat import numpy as xp
    >>> import ultrasphere as us
    >>> c = us.create_standard(4)
    >>> points_ball = random_ball(c, shape=(2,), xp=xp, rng=0)
    >>> points_ball
    array([[ 0.1514728 , -0.2987648 ],
           [ 0.11180454, -0.49871675],
           [-0.34273025, -0.42737876],
           [-0.66388871, -0.05790775],
           [-0.44639638, -0.30183354]])
    >>> xp.linalg.vector_norm(points_ball, axis=0)
    array([0.89046405, 0.78427559])
    >>> points_sphere = random_ball(c, shape=(2,), xp=xp, rng=0, surface=True)
    >>> points_sphere
    array([[ 0.17010547, -0.38094365],
           [ 0.12555762, -0.63589478],
           [-0.38488948, -0.54493442],
           [-0.74555363, -0.07383597],
           [-0.50130757, -0.38485647]])
    >>> xp.linalg.vector_norm(points_sphere, axis=0)
    array([1., 1.])

    """
    if dtype is None:
        dtype = xp.__array_namespace_info__().default_dtypes(device=device)["real floating"]
    if type == "uniform":
        return _random_sphere(
            shape,
            dim=c.c_ndim,
            xp=xp,
            device=device,
            dtype=dtype,
            surface=surface,
            rng=rng,
        )
    if type == "spherical":
        d = {
            BranchingType.A: (0.0, 2 * xp.pi),
            BranchingType.B: (0.0, xp.pi),
            BranchingType.BP: (-xp.pi / 2, xp.pi / 2),
            BranchingType.C: (0.0, xp.pi / 2),
        }
        stream = xpr.RngStream(rng)
        result: dict[TSpherical | Literal["r"], Array] = {}
        for node in c.s_nodes:
            low, high = d[c.branching_types[node]]
            result[node] = xpr.uniform(
                stream(), tuple(shape), low=low, high=high, xp=xp, device=device, dtype=dtype
            )
        if not surface:
            result["r"] = xpr.uniform(
                stream(), tuple(shape), low=0.0, high=1.0, xp=xp, device=device, dtype=dtype
            )
        return result
    raise ValueError(f"Invalid type {type}.")

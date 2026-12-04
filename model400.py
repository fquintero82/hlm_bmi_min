"""implementation of HLM (Model 400)."""

from dataclasses import dataclass, field

import numpy as np

from .bmi_model import BmiModel



def _compute_fluxes(
    rainfall: float,
    e_pot: float,
    temperature: float,
    frozen_ground: bool,
    h0: float,
    h1: float,
    h2: float,
    h3: float,
    h4: float,
    temp_thres: float,
    Hu: float,
    infiltration: float,
    percolation: float,
    alpha2: float,
    alpha3: float,
    alpha4: float,
    melt_factor: float,
    l_i: float,
    a_h: float,
    d0: float,
    out0: float,
    d1: float,
    out1: float,
    d2: float,
    out2: float,
    d3: float,
    out3: float,
    d4: float,
    out4: float,
) -> None:
    
    x1 = 0.0
    snowmelt = 0.0

    if temperature  >= temp_thres:
        snowmelt = h0 
        candidate = temperature  * melt_factor
        if candidate < snowmelt:
            snowmelt = candidate
        x1 = rainfall  + snowmelt
        d0  = 0.0
    else:
        d0  = rainfall 

    out0  = snowmelt

    x2 = x1 + h1  - Hu
    if x2 < 0.0:
        x2 = 0.0
    if frozen_ground :
        x2 = x1

    d1  = x1 - x2
    out1  = e_pot 
    if h1  < out1 :
        out1  = h1 

    infiltration_rate = infiltration
    if frozen_ground :
        infiltration_rate = 0.0

    x3 = x2
    if infiltration_rate < x3:
        x3 = infiltration_rate

    d2  = x2 - x3

    w = alpha2 * l_i  / a_h 
    if w > 1.0:
        w = 1.0
    out2  = h2  * w

    x4 = x3
    if percolation < x4:
        x4 = percolation

    d3  = x3 - x4
    out3  = h3  / alpha3

    d4  = x4
    out4  = h4  / alpha4


def _compute_derivatives(
    q: float,
    h0: float,
    h1: float,
    h2: float,
    h3: float,
    h4: float,
    q_external: float,
    invtau: float,
    lambda_1: float,
    a_h: float,
    d0: float,
    out0: float,
    d1: float,
    out1: float,
    d2: float,
    out2: float,
    d3: float,
    out3: float,
    d4: float,
    out4: float,
    dq: float,
    dh0: float,
    dh1: float,
    dh2: float,
    dh3: float,
    dh4: float,
) -> None:
    
    dh0  = d0  - out0 
    dh1  = d1  - out1 
    dh2  = d2  - out2 
    dh3  = d3  - out3 
    dh4  = d4  - out4 

    #discharge = -q  + (out2  + out3  + out4 ) * a_h  + q_external
    dq = (out2  + out3  + out4 ) * a_h 
    #if lambda_1 < 1.0 and q  < 0.0:
    #    discharge = 0.0

"""     q_pos = q 
    if q_pos < 0.0:
        q_pos = 0.0
    dq  = invtau  * (q_pos**lambda_1) * discharge """


@dataclass
class Globals:

    """ v_0: float | None = field(
        metadata={
            "description": "reference velocity",
            "units": "m s-1",
        },
        default=None,
    )

    lambda_1: float | None = field(
        metadata={
            "description": "discharge exponent",
            "units": "1",
        },
        default=None,
    )
    lambda_2: float | None = field(
        metadata={
            "description": "drainage area exponent",
            "units": "1",
        },
        default=None,
    ) """
    Hu: float | None = field(
        metadata={
            "description": "max available storage in static tank",
            "units": "m",
        },
        default=None,
    )
    infiltration: float | None = field(
        metadata={
            "description": "infiltration rate",
            "units": "m s-1",
        },
        default=None,
    )
    percolation: float | None = field(
        metadata={
            "description": "percolation rate to aquifer",
            "units": "m s-1",
        },
        default=None,
    )
    alpha2: float | None = field(
        metadata={
            "description": "velocity",
            "units": "m s-1",
        },
        default=None,
    )
    alpha3: float | None = field(
        metadata={
            "description": "residence time",
            "units": "s",
        },
        default=None,
    )
    alpha4: float | None = field(
        metadata={
            "description": "residence time",
            "units": "s",
        },
        default=None,
    )
    melt_factor: float | None = field(
        metadata={
            "description": "melting factor for snowmelt",
            "units": "m s-1 degC-1",
        },
        default=None,
    )
    temp_thres: float | None = field(
        metadata={
            "description": "temperature threshold for snow/rain partitioning",
            "units": "degC",
        },
        default=None,
    )


@dataclass
class Forcings:
    rainfall: float = field(
        metadata={
            "description": "rainfall intensity",
            "units": "m s-1",
        }
    )
    e_pot: float = field(
        metadata={
            "description": "potential evaporation",
            "units": "m s-1",
            "location": "face",
        }
    )
    temperature: float = field(
        metadata={
            "description": "air temperature",
            "units": "degC",
            "location": "face",
        }
    )
    frozen_ground: bool = field(
        metadata={
            "description": "boolean array indicating if the ground is frozen",
            "units": "1",
            "location": "face",
        }
    )


@dataclass
class States:
    q: float = field(
        metadata={
            "description": "discharge",
            "units": "m3 s-1",
            "location": "node",
        }
    )
    h0: float = field(
        metadata={
            "description": "snow storage",
            "units": "m",
            "location": "face",
        }
    )
    h1: float = field(
        metadata={
            "description": "static storage",
            "units": "m",
            "location": "face",
        }
    )
    h2: float = field(
        metadata={
            "description": "water in the hillslope surface",
            "units": "m",
            "location": "face",
        }
    )
    h3: float = field(
        metadata={
            "description": "water in the gravitational storage in the upper part of soil",
            "units": "m",
            "location": "face",
        }
    )
    h4: float = field(
        metadata={
            "description": "water in the aquifer storage",
            "units": "m",
            "location": "face",
        }
    )


@dataclass
class Derivatives:
    q: float = field(
        metadata={
            "description": "change in discharge",
            "units": "m3 s-2",
        }
    )
    h0: float = field(
        metadata={
            "description": "change in snow storage",
            "units": "m s-1",
        }
    )
    h1: float = field(
        metadata={
            "description": "change in static storage",
            "units": "m s-1",
        }
    )
    h2: float = field(
        metadata={
            "description": "change in water in the hillslope surface",
            "units": "m s-1",
        }
    )
    h3: float = field(
        metadata={
            "description": "change in water in the gravitational storage in the upper part of soil",
            "units": "m s-1",
        }
    )
    h4: float = field(
        metadata={
            "description": "change in water in the aquifer storage",
            "units": "m s-1",
        }
    )
    h5: float = field(
        metadata={
            "description": "change in snow storage",
            "units": "m s-1",
        }
    )


@dataclass
class Parameters:
    l_i: float = field(
        metadata={
            "description": "Length of the channel",
            "units": "m",
        }
    )
    a_i: float = field(
        metadata={
            "description": "drainage area",
            "units": "m2",
        }
    )
    a_h: float = field(
        metadata={
            "description": "area of the hillslope surface",
            "units": "m2",
        }
    )

"""     # These are computed in compute_extra_parameters() and filled in later
    # Note: use field(init=False) to indicate they are not passed to the constructor
    invtau: float = field(init=False, metadata={"units": "s-1"})  # s-1 """


@dataclass
class Externals:
    q: float = field(
        metadata={
            "description": "discharge",
            "units": "m3 s-1",
        }
    )


@dataclass
class Fluxes:
    d0: float = field(metadata={"units": "m s-1"})
    out0: float = field(metadata={"units": "m s-1"})
    d1: float = field(metadata={"units": "m s-1"})
    out1: float = field(metadata={"units": "m s-1"})
    d2: float = field(metadata={"units": "m s-1"})
    out2: float = field(metadata={"units": "m s-1"})
    d3: float = field(metadata={"units": "m s-1"})
    out3: float = field(metadata={"units": "m s-1"})
    d4: float = field(metadata={"units": "m s-1"})
    out4: float = field(metadata={"units": "m s-1"})


class Model400(
    BmiModel[Forcings, States, Parameters, Globals, Derivatives, Externals, Fluxes]
):

    InputsType = Forcings
    OutputsType = States
    ParametersType = Parameters
    GlobalsType = Globals
    DerivativesType = Derivatives
    ExternalsType = Externals
    FluxesType = Fluxes

    def compute_fluxes(self) -> None:
        """Compute all fluxes and store in self.fluxes."""
        #if NUMBA_AVAILABLE:
        self.inputs.frozen_ground = self.inputs.frozen_ground.astype(bool)
        _compute_fluxes(
            self.inputs.rainfall,
            self.inputs.e_pot,
            self.inputs.temperature,
            self.inputs.frozen_ground,
            self.outputs.h0,
            self.outputs.h1,
            self.outputs.h2,
            self.outputs.h3,
            self.outputs.h4,
            float(self.globals.temp_thres),
            float(self.globals.Hu),
            float(self.globals.infiltration),
            float(self.globals.percolation),
            float(self.globals.alpha2),
            float(self.globals.alpha3),
            float(self.globals.alpha4),
            float(self.globals.melt_factor),
            self.parameters.l_i,
            self.parameters.a_h,
            self.fluxes.d0,
            self.fluxes.out0,
            self.fluxes.d1,
            self.fluxes.out1,
            self.fluxes.d2,
            self.fluxes.out2,
            self.fluxes.d3,
            self.fluxes.out3,
            self.fluxes.d4,
            self.fluxes.out4,
        )
        

    def compute_derivatives(self) -> None:
        """Compute derivatives using current fluxes and forcings."""
        #if NUMBA_AVAILABLE:
        _compute_derivatives(
            self.outputs.q,
            self.outputs.h0,
            self.outputs.h1,
            self.outputs.h2,
            self.outputs.h3,
            self.outputs.h4,
            self.externals.q,
            self.parameters.invtau,
            float(self.globals.lambda_1),
            self.parameters.a_h,
            self.fluxes.d0,
            self.fluxes.out0,
            self.fluxes.d1,
            self.fluxes.out1,
            self.fluxes.d2,
            self.fluxes.out2,
            self.fluxes.d3,
            self.fluxes.out3,
            self.fluxes.d4,
            self.fluxes.out4,
            self.derivatives.q,
            self.derivatives.h0,
            self.derivatives.h1,
            self.derivatives.h2,
            self.derivatives.h3,
            self.derivatives.h4,
        )
        self.derivatives.h5 = 0.0

    def compute_external_fluxes(self) -> None:
        """Compute external fluxes and store in self.externals."""
        q_src = np.maximum(self.outputs.q[self.edges_src], 0.0)
        q_in = np.bincount(
            self.edges_dst,
            weights=q_src,
            minlength=self.num_nodes,
        ).astype(np.float64)
        self.externals.q[:] = q_in

    def compute_extra_parameters(self) -> None:
        """Compute derived parameters and store in self.parameters."""

        # The Cedar parameter files store channel length in km and areas in km^2.
        # Convert once here so the rest of the vectorized implementation works in SI.
        self.parameters.a_i *= 1.0e6
        self.parameters.l_i *= 1.0e3
        self.parameters.a_h *= 1.0e6

        A_R = 1.0e6  # m2 (Reference area)

        """
         self.parameters.invtau[:] = (
            self.globals.v_0
            * np.power(self.parameters.a_i / A_R, self.globals.lambda_2)
            / ((1.0 - self.globals.lambda_1) * self.parameters.l_i)
        )  # s-1
        #  """

    def initialize(self, config_file: str) -> None:
        # Call the parent class's initialize method to set up the model
        super().initialize(config_file)

        # Assert model-specific constraints
        assert self.globals.alpha4 >= 1, "alpha4 must be >= 1"
        assert self.globals.alpha3 >= 1, "alpha3 must be >= 1"

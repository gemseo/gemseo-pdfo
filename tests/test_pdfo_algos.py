# Copyright 2021 IRT Saint Exupéry, https://www.irt-saintexupery.com
#
# This program is free software; you can redistribute it and/or
# modify it under the terms of the GNU Lesser General Public
# License version 3 as published by the Free Software Foundation.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
# Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program; if not, write to the Free Software Foundation,
# Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301, USA.
# Contributors:
#    INITIAL AUTHORS - API and implementation and/or documentation
#      :author: Jean-Christophe Giret
#    OTHER AUTHORS   - MACROSCOPIC CHANGES
from __future__ import annotations

from copy import copy
from math import sqrt
from unittest import TestCase

import pytest
from gemseo import execute_algo
from gemseo.core.function.array_function import ArrayFunction
from gemseo.optimization import OptimizationProblem
from gemseo.optimization.factory import OptimizationLibraryFactory
from gemseo.problem.optimization.rosenbrock import Rosenbrock
from gemseo.space import DesignSpace
from gemseo.util.testing.opt_lib_test_base import OptLibraryTestBase
from numpy import inf
from numpy import isnan
from numpy import nan
from numpy.testing import assert_allclose
from scipy.optimize import rosen
from scipy.optimize import rosen_der

from gemseo_pdfo.pdfo import PDFOOpt
from gemseo_pdfo.settings.pdfo_bobyqa_settings import PDFO_BOBYQA_Settings
from gemseo_pdfo.settings.pdfo_cobyla_settings import PDFO_COBYLA_Settings
from gemseo_pdfo.settings.pdfo_newuoa_settings import PDFO_NEWUOA_Settings

pytest.importorskip("pdfo", reason="pdfo is not available")


class TestPDFO(TestCase):
    OPT_LIB_NAME = "PDFOOpt"

    def test_failed(self):
        """"""
        algo_name = "PDFO_COBYLA"
        self.assertRaises(
            ValueError,
            OptLibraryTestBase.generate_error_test,
            "PDFOAlgorithms",
            algo_name=algo_name,
            max_iter=10,
            ensure_bounds=False,
        )

    def test_nan_handling(self):
        """Test that an occurrence of NaN value in the objective function does not stop
        the optimizer.

        In this case, a NaN "bubble" is put at the beginning of the optimizer path. In
        this test, it is expected that the optimizer will encounter and by-pass the NaN
        bubble.
        """
        opt_problem = Rosenbrock()

        fun = copy(opt_problem.objective)

        def wrapped_fun(x_vec):
            x = x_vec[0]
            y = x_vec[1]

            d = sqrt((x - 0.1) ** 2 + (y - 0.1) ** 2)

            if d < 0.05:
                return nan
            return fun.func(x_vec)

        opt_problem.objective._func = wrapped_fun
        opt_problem.stop_if_nan = False

        pdfo_cobyla_settings = PDFO_COBYLA_Settings(
            max_iter=10000, rhobeg=0.1, rhoend=1e-6
        )

        opt_result = execute_algo(
            opt_problem, algo_type="opt", settings_model=pdfo_cobyla_settings
        )

        obj_history = opt_problem.database.get_function_history("rosen")

        is_nan = any(isnan(obj_history))
        assert is_nan
        assert opt_result.f_opt < 1e-3

    def test_nan_handling_2(self):
        """Test that an occurrence of NaN value in the objective function does not stop
        the optimizer.

        In this test, all the values of x>0.7 are not realizable. The optimum is then
        expected for x[0] ~= 0.7
        """
        opt_problem = Rosenbrock()

        fun = copy(opt_problem.objective)

        def wrapped_fun(x_vec):
            x = x_vec[0]

            if x > 0.7:
                return nan
            return fun.func(x_vec)

        opt_problem.objective._func = wrapped_fun
        opt_problem.stop_if_nan = False

        pdfo_cobyla_settings = PDFO_COBYLA_Settings(
            max_iter=10000, rhobeg=0.1, rhoend=1e-6
        )

        opt_result = execute_algo(
            opt_problem, algo_type="opt", settings_model=pdfo_cobyla_settings
        )

        obj_history = opt_problem.database.get_function_history("rosen")

        is_nan = any(isnan(obj_history))
        assert is_nan
        assert pytest.approx(opt_result.x_opt[0], rel=1e-3) == 0.7

    def test_xtol_ftol_activation(self):
        def run_pb(settings):
            design_space = DesignSpace()
            design_space.add_variable(
                "x1", 2, lower_bound=-1.0, upper_bound=1.0, value=0.0
            )
            problem = OptimizationProblem(design_space)
            problem.objective = ArrayFunction(rosen, "Rosenbrock", "obj", rosen_der)
            res = OptimizationLibraryFactory().execute(
                problem, settings=PDFO_COBYLA_Settings(**settings)
            )
            return res, problem

        for tol_name in (
            "ftol_abs",
            "ftol_rel",
            "xtol_abs",
            "xtol_rel",
        ):
            res, pb = run_pb({tol_name: 1e10})
            assert tol_name in res.message
            # Check that the criteria is activated as ap
            assert len(pb.database) == 3


def get_options(algo_name):
    """
    :param algo_name:
    """
    return {"max_iter": 10000, "rhobeg": 0.3, "rhoend": 1e-6}


def get_pb_options(pb_name):
    """
    :param algo_name:
    """
    if pb_name == "Power2":
        return {"initial_value": 0.0}
    return {}


suite_tests = OptLibraryTestBase()
for test_method in suite_tests.generate_test("PDFOOpt", get_options, get_pb_options):
    setattr(TestPDFO, test_method.__name__, test_method)


def test_library_name():
    """Check the library name."""
    assert PDFOOpt.LIBRARY_NAME == "PDFO"


@pytest.mark.parametrize(
    "ensure_bounds", [False, True], ids=["without ensure_bounds", "with ensure_bounds"]
)
def test_unbounded_variable(ensure_bounds):
    """Check that an unbounded variable is not projected onto [0, 1].

    The working space normalizes only the bounded variables.
    """
    design_space = DesignSpace()
    design_space.add_variable("x", lower_bound=-inf, upper_bound=inf, value=0.0)
    design_space.add_variable("y", lower_bound=-1.0, upper_bound=1.0, value=0.5)
    problem = OptimizationProblem(design_space)
    problem.objective = ArrayFunction(lambda x: (x[0] - 5.0) ** 2 + x[1] ** 2, "f")
    result = execute_algo(
        problem,
        settings_model=PDFO_COBYLA_Settings(max_iter=500, ensure_bounds=ensure_bounds),
    )
    assert_allclose(result.x_opt, [5.0, 0.0], atol=1e-4)


@pytest.mark.parametrize(
    ("settings_class", "algo_name"),
    [
        (PDFO_BOBYQA_Settings, "PDFO_BOBYQA"),
        (PDFO_COBYLA_Settings, "PDFO_COBYLA"),
        (PDFO_NEWUOA_Settings, "PDFO_NEWUOA"),
    ],
)
def test_settings_model(settings_class, algo_name):
    """Check that a settings model selects its algorithm."""
    result = execute_algo(Rosenbrock(), settings_model=settings_class(max_iter=10))
    assert result.optimizer_name == algo_name

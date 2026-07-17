# -*- coding: utf-8 -*-
#  ---------------------------------------------------------------------
#
#  _____    _      _              _         __  __ ____  __  __
# | ____|__| | ___| |_      _____(_)___ ___|  \/  |  _ \|  \/  |
# |  _| / _` |/ _ \ \ \ /\ / / _ \ / __/ __| |\/| | |_) | |\/| |
# | |__| (_| |  __/ |\ V  V /  __/ \__ \__ \ |  | |  __/| |  | |
# |_____\__,_|\___|_| \_/\_/ \___|_|___/___/_|  |_|_|   |_|  |_|
#
#
#  Unit of Strength of Materials and Structural Analysis
#  University of Innsbruck,
#  2023 - today
#
#  Matthias Neuner matthias.neuner@uibk.ac.at
#
#  This file is part of EdelweissMPM.
#
#  This library is free software; you can redistribute it and/or
#  modify it under the terms of the GNU Lesser General Public
#  License as published by the Free Software Foundation; either
#  version 2.1 of the License, or (at your option) any later version.
#
#  The full text of the license can be found in the file LICENSE.md at
#  the top level directory of EdelweissMPM.
#  ---------------------------------------------------------------------

import argparse

import edelweissfe.utils.performancetiming as performancetiming
import numpy as np
import pytest
from edelweissfe.journal.journal import Journal
from edelweissfe.linsolve.pardiso.pardiso import pardisoSolve
from edelweissfe.timesteppers.adaptivetimestepper import AdaptiveTimeStepper
from edelweissfe.utils.exceptions import StepFailed

from edelweissmpm.fieldoutput.fieldoutput import MPMFieldOutputController
from edelweissmpm.meshfree.approximations.marmot.marmotmeshfreeapproximation import (
    MarmotMeshfreeApproximationWrapper,
)
from edelweissmpm.meshfree.kernelfunctions.marmot.marmotmeshfreekernelfunction import (
    MarmotMeshfreeKernelFunctionWrapper,
)
from edelweissmpm.meshfree.particlekerneldomain import ParticleKernelDomain
from edelweissmpm.models.mpmmodel import MPMModel
from edelweissmpm.outputmanagers.ensight import OutputManager as EnsightOutputManager
from edelweissmpm.particlemanagers.kdbinorganizedparticlemanager import (
    KDBinOrganizedParticleManager,
)
from edelweissmpm.particles.marmot.marmotparticlewrapper import MarmotParticleWrapper
from edelweissmpm.solvers.nqs import NonlinearQuasistaticSolver
from edelweissmpm.solvers.nqsmarmotparallel import NQSParallelForMarmot


def run_sim(restart_file=None):
    dimension = 3

    # set nump linewidth to 200:
    np.set_printoptions(linewidth=200)
    # set 2 digits after comma:
    np.set_printoptions(precision=2)
    # and let's print all the array:
    np.set_printoptions(threshold=np.inf)

    theJournal = Journal()

    theModel = MPMModel(dimension)

    # let's define the type of approximation: We would like to have a reproducing kernel approximation of completeness order 1
    theApproximation = MarmotMeshfreeApproximationWrapper("ReproducingKernel", dimension, completenessOrder=1)

    timeScalingFactor = 5e-5
    massScalingFactor = 1.0 / (timeScalingFactor**2)
    
    E = 78200
    nu = 0.3
    K = E / (3 * (1 - 2 * nu))
    G = E / (2 * (1 + nu))
    vProjectileInitial = -373e3 * timeScalingFactor

    # We need a dummy material for the material point
    theMaterial = {
        "material": "FiniteStrainJ2Plasticity_Substepped",
        "properties": np.array([10, K, G, 290, 290, 1e-0, 0, 1, 2.7e-9 * massScalingFactor]),
    }

    def TheParticleFactory(number, vertexCoordinates):
        return MarmotParticleWrapper(
            "DisplacementRS-SNNIxSDI/3D/Hexa",
            number,
            vertexCoordinates,
            0.0,
            theApproximation,
            theMaterial,
        )

    from edelweissmpm.generators.particlesfromexodus import generateParticlesFromExodus

    theModel = generateParticlesFromExodus(
        theModel,
        theJournal,
        "./aluminium_bar_medium.e",
        {"hexahedron": TheParticleFactory},
        "mesh_particles",
        1,
    )

    def theMeshfreeKernelFunctionFactory(node, characteristicLength):
        return MarmotMeshfreeKernelFunctionWrapper(
            node, "BSplineBoxed", supportRadius=characteristicLength, continuityOrder=3
        )

    from edelweissmpm.generators.kernelmatchingtoparticlegenerator import (
        generateKernelMatchingToParticle,
    )

    theModel = generateKernelMatchingToParticle(
        theModel,
        theJournal,
        theMeshfreeKernelFunctionFactory,
        theModel.particleSets["mesh_particles_all"],
        supportScalingFactor=2.2,
    )

    # let's create the particle kernel domain
    theParticleKernelDomain = ParticleKernelDomain(
        list(theModel.particles.values()), list(theModel.meshfreeKernelFunctions.values())
    )

    # for Semi-Lagrangian particle methods, we assoicate a particle with a kernel function.
    theParticleManager = KDBinOrganizedParticleManager(
        theParticleKernelDomain,
        dimension,
        theJournal,
        bondParticlesToKernelFunctions=True,
    )

    # let's print some details
    print(theParticleManager)

    # We now create a bundled model.
    # We need this model to create the dof manager
    theModel.particleKernelDomains["my_all_with_all"] = theParticleKernelDomain

    from edelweissmpm.constraints.particlelagrangianweakdirichlet import (
        ParticleLagrangianWeakDirichletOnParticleSetFactory,
    )

    # dirchletBottom = ParticleLagrangianWeakDirichletOnParticleSetFactory(
    #     "bottom", theModel.surfaces["mesh_particles_sideset_bottom"], "displacement", {1: 0}, theModel, location="face"
    # )

    for p in theModel.particles.values():
        # p.setProperty("newmark-beta beta", 0.5)
        # p.setProperty("newmark-beta gamma", 1.0)
        # newmark beta with moderate damping:
        p.setProperty("newmark-beta beta", 0.251)
        p.setProperty("newmark-beta gamma", 0.50)
        for qp in range(8):
            v = p.getResultArray("velocity", qp=qp)
            v[0] = 0.0
            v[1] = 0.0
            v[2] = vProjectileInitial
        p.acceptStateAndPosition()


    from edelweissmpm.constraints.particlelagrangiancartesianboundary import (ParticleLagrangianContactCartesianBoundaryConstraintFactory)
    from edelweissmpm.constraints.particlepenaltycartesianboundary import ParticlePenaltyContactCartesianBoundaryConstraintFactory

    # dirchletBottom = ParticleLagrangianContactCartesianBoundaryConstraintFactory(
    #     "bottom", -12.0, 2, theModel.surfaces["mesh_particles_sideset_bottom"], "displacement", theModel)
    dirchletBottomInner = ParticlePenaltyContactCartesianBoundaryConstraintFactory(
        "bottom_inner", -12.0, 2, theModel.particleSets["mesh_particles_all"], "displacement", theModel, location="face", faceIDs=[1,2,3,4,5,6], doProximityCheck=True, penaltyParameter=1e5)

    # dirichletXSymmetry = ParticleLagrangianWeakDirichletOnParticleSetFactory(
    #     "xsym", theModel.surfaces["mesh_particles_sideset_xsym"], "displacement", {0: 0}, theModel, location="face"
    # )

    # dirichletZSymmetry = ParticleLagrangianWeakDirichletOnParticleSetFactory(
    #     "zsym", theModel.surfaces["mesh_particles_sideset_zsym"], "displacement", {2: 0}, theModel, location="face"
    # )

    # dirichletLoadTop = ParticleLagrangianWeakDirichletOnParticleSetFactory(
    #     "top", theModel.surfaces["mesh_particles_sideset_load"], "displacement", {1: -7.5}, theModel, location="face"
    # )

    # theModel.constraints.update(dirchletBottom)
    theModel.constraints.update(dirchletBottomInner)
    # theModel.constraints.update(dirichletXSymmetry)
    # theModel.constraints.update(dirichletZSymmetry)
    # theModel.constraints.update(dirichletLoadTop)

    # theModel.constraintSets["bottom"] = dirchletBottom
    # theModel.constraintSets["xsym"] = dirichletXSymmetry
    # theModel.constraintSets["zsym"] = dirichletZSymmetry
    # theModel.constraintSets["top"] = dirichletLoadTop

    theModel.prepareYourself(theJournal)
    theJournal.printPrettyTable(theModel.makePrettyTableSummary(), "summary")

    fieldOutputController = MPMFieldOutputController(theModel, theJournal)

    fieldOutputController.addPerParticleFieldOutput(
        "displacement",
        theModel.particleSets["all"],
        "displacement",
    )
    fieldOutputController.addPerParticleFieldOutput( "velocity", theModel.particleSets["all"], "velocity",)
    fieldOutputController.addPerParticleFieldOutput( "acceleration", theModel.particleSets["all"], "acceleration",)
    fieldOutputController.addPerParticleFieldOutput( "alphaP", theModel.particleSets["all"], "alphaP",)
    fieldOutputController.addPerParticleFieldOutput(
        "vertex displacements",
        theModel.particleSets["all"],
        "vertex displacements",
        f_x=lambda x: np.reshape(x, (-1, 3)),
    )
    fieldOutputController.addPerParticleFieldOutput(
        "smoothing vertex displacements",
        theModel.particleSets["all"],
        "smoothing vertex displacements",
        f_x=lambda x: np.reshape(x, (-1, 3)),
    )
    fieldOutputController.addPerParticleFieldOutput(
        "deformation gradient",
        theModel.particleSets["all"],
        "deformation gradient",
    )

    # fieldOutputController.addExpressionFieldOutput(None, lambda : np.sum ( [d.reactionForce for d in dirchletBottom.values()]), "reaction force bottom", export="lagrangian_RF")
    fieldOutputController.addExpressionFieldOutput(None, lambda : np.sum ( [d.reactionForce for d in dirchletBottomInner.values()]), "reaction force bottom inner", export="penalty_RF")

    fieldOutputController.initializeJob()

    ensightOutput = EnsightOutputManager(
        "ensight", theModel, fieldOutputController, theJournal, None, intermediateSaveInterval=2
    )
    ensightOutput.updateDefinition(fieldOutput=fieldOutputController.fieldOutputs["displacement"], create="perElement")
    ensightOutput.updateDefinition(fieldOutput=fieldOutputController.fieldOutputs["velocity"], create="perElement")
    ensightOutput.updateDefinition(fieldOutput=fieldOutputController.fieldOutputs["acceleration"], create="perElement")
    ensightOutput.updateDefinition(fieldOutput=fieldOutputController.fieldOutputs["alphaP"], create="perElement")
    ensightOutput.updateDefinition( fieldOutput=fieldOutputController.fieldOutputs["vertex displacements"], create="perNode",)
    ensightOutput.updateDefinition( fieldOutput=fieldOutputController.fieldOutputs["smoothing vertex displacements"], create="perNode",)
    ensightOutput.updateDefinition( fieldOutput=fieldOutputController.fieldOutputs["deformation gradient"], create="perElement")
    ensightOutput.initializeJob()

    dirichlets = theModel.constraints.values()

    incSize = 2e-3
    adaptiveTimeStepper = AdaptiveTimeStepper(
        0.0,
        1.0,
        incSize,
        incSize,
        incSize / 100,
        2000,
        theJournal,
        increaseFactor=1.25
    )

    # nonlinearSolver = NQSParallelForMarmot(theJournal)
    nonlinearSolver = NonlinearQuasistaticSolver(theJournal)

    iterationOptions = {
        "default relative flux residual tolerance": 1e-8,
        "default relative flux residual tolerance alt.": 1e-6,
        "default relative field correction tolerance": 1e-9,
        "default absolute flux residual tolerance": 1e-9,
        "default absolute field correction tolerance": 1e-7,
        "max. iterations": 15,
        "critical iterations": 9,
    }

    linearSolver = pardisoSolve


    from edelweissmpm.numerics.predictors.linearpredictor import LinearPredictor

    if restart_file is not None:
        nonlinearSolver.readRestart(restart_file, adaptiveTimeStepper, theModel)
        adaptiveTimeStepper.minIncrement= adaptiveTimeStepper.maxIncrement / 1e3

    try:
        nonlinearSolver.solveStep(
            adaptiveTimeStepper,
            linearSolver,
            theModel,
            fieldOutputController,
            outputManagers=[ensightOutput],
            particleManagers=[theParticleManager],
            constraints=dirichlets,
            userIterationOptions=iterationOptions,
            # particleDistributedLoads=[pressureTop],
            # predictor=LinearPredictor(),
            restartWriteInterval=5,
            skipZeroIncrements=True
        )

    except StepFailed as e:
        theJournal.message(f"Step failed: {str(e)}", "error")
        raise

    finally:
        fieldOutputController.finalizeJob()
        ensightOutput.finalizeJob()

        prettytable = performancetiming.makePrettyTable()
        prettytable.min_table_width = theJournal.linewidth
        theJournal.printPrettyTable(prettytable, "Summary")

    return theModel, fieldOutputController


@pytest.fixture(autouse=True)
def change_test_dir(request, monkeypatch):
    """No matter where pytest is ran, we set the working dir
    to this testscript's parent directory"""

    monkeypatch.chdir(request.fspath.dirname)


def test_sim():

    # disable plots and suppress warnings
    import matplotlib

    matplotlib.use("Agg")
    import warnings

    warnings.filterwarnings("ignore")

    theModel, fieldOutputController = run_sim()

    res = fieldOutputController.fieldOutputs["displacement"].getLastResult()

    gold = np.loadtxt("gold.csv")

    assert np.isclose(np.copy(res.flatten() - gold.flatten()), 0.0, rtol=1e-7).all()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--create-gold", dest="create_gold", action="store_true", help="create the gold file.")
    parser.add_argument("--restart_file", nargs="?", default=None, help="optional restart file to load.")
    args = parser.parse_args()

    theModel, fieldOutputController = run_sim(args.restart_file)
    res = fieldOutputController.fieldOutputs["displacement"].getLastResult()

    if args.create_gold:
        np.savetxt("gold.csv", res.flatten())

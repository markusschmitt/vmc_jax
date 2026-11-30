[![Documentation Status](https://readthedocs.org/projects/jvmc/badge/?version=latest)](https://jvmc.readthedocs.io/en/latest/?badge=latest)
[![PyPi version](https://badgen.net/pypi/v/jVMC/)](https://pypi.org/project/jVMC/)
[![arXiv](https://img.shields.io/badge/arXiv-2108.03409-b31b1b.svg)](https://arxiv.org/abs/2108.03409)

# jVMC
This is an impementation of Variational Monte Carlo (VMC) for quantum many-body dynamics using the [JAX library](https://jax.readthedocs.io "JAX library") (and [Flax](https://flax.readthedocs.io "FLAX library") on top) to exploit the blessings of automatic differentiation for easy model composition and just-in-time compilation for execution on accelerators.

1. [Documentation](#documentation)
2. [Installation](#installation)
3. [Migrating from jVMC 1.x](#migrating-from-jvmc-1x)
4. [Using jVMC with AI coding agents](#using-jvmc-with-ai-coding-agents)
5. [Examples](#examples)
6. [Important gotchas](#important-gotchas)
7. [Citing jVMC](#citing-jvmc)

Please report bugs as well as other issues or suggestions on our [issues page](https://github.com/CoQuS/jvmc/issues).

## Documentation

Documentation is available [here](https://jvmc.readthedocs.io/en/latest/ "Documentation").

## Installation

### Option 1: ``pip``-install

        pip install jVMC

To install jVMC with GPU support, use

        pip install jVMC[cuda12]

or ``pip install jVMC[cuda13]`` depending on your CUDA version. This is assuming, that `jax[cuda12]`/`jax[cuda13]` will work for you (see the [JAX documentation](https://docs.jax.dev/en/latest/installation.html#pip-installation-nvidia-gpu-cuda-installed-via-pip-easier)), and additionally installs `jaxmg` for distributed linear algebra across multiple GPUs.

On a cluster where CUDA is already provided (e.g. via an environment module) rather than pip-installed, use the ``-local`` variant instead, e.g. ``pip install jVMC[cuda12-local]`` or ``pip install jVMC[cuda13-local]``.

### Option 2: Clone and ``pip``-install for development

1. Clone the jVMC repository and check out the development branch:

        git clone https://github.com/CoQuS/jvmc.git
        cd jvmc

2. ``pip``-install the package  

        pip install -e ".[dev]"

Test that everything worked, e.g. run 'python -c "import jVMC"' from a place different than ``jvmc``.


## Migrating from jVMC 1.x

jVMC 2.0 changes most of the API. See [MIGRATION.md](MIGRATION.md) for what changed and how to port existing scripts.

## Using jVMC with AI coding agents

The folder [`skills/jvmc`](skills/jvmc/SKILL.md) is an [Agent Skill](https://agentskills.io) that teaches coding agents how to use jVMC 2.0. Without it, agents tend to write code for the 1.x API. To install it for Claude Code, copy the folder into your skills directory, using the tag of the jVMC version you have installed:

        git clone --depth 1 --branch <version tag> https://github.com/CoQuS/jvmc.git jvmc-src
        cp -r jvmc-src/skills/jvmc ~/.claude/skills/

Use `<your project>/.claude/skills/` instead of `~/.claude/skills/` to enable it for one project only. For other agents, copy the folder into their skills directory.

## Examples

The [`examples`](examples/) folder contains Jupyter notebooks with complete workflows. Each one can be read with its outputs in the [documentation](https://jvmc.readthedocs.io/en/latest/examples.html), or run in Google Colab by clicking its badge (the first cell installs jVMC there). To run them locally, install the packages they use with ``pip install "jVMC[examples]"``.

| Notebook | Content | |
|---|---|---|
| [Ground state search](https://jvmc.readthedocs.io/en/latest/examples/ground_state_search.html) | Minimal end-to-end example: an RBM for the 1D transverse-field Ising model, compared with the exact energy | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CoQuS/jvmc/blob/master/examples/ground_state_search.ipynb) |
| [Real-time evolution with TDVP](https://jvmc.readthedocs.io/en/latest/examples/unitary_time_evolution.html) | Unitary dynamics of an Ising chain in a transverse and a longitudinal field with the time-dependent variational principle | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CoQuS/jvmc/blob/master/examples/unitary_time_evolution.ipynb) |
| [Defining a custom network](https://jvmc.readthedocs.io/en/latest/examples/custom_net.html) | Using your own Flax module as a variational wave function, with a complex RBM written from scratch | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CoQuS/jvmc/blob/master/examples/custom_net.ipynb) |
| [Fermions](https://jvmc.readthedocs.io/en/latest/examples/fermions.html) | Fermionic Hamiltonians: the Fermi-Hubbard model, checked against openfermion, and its ground state | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CoQuS/jvmc/blob/master/examples/fermions.ipynb) |
| [Infidelity minimisation](https://jvmc.readthedocs.io/en/latest/examples/infidelity_optimization.html) | Fitting a variational state to a target state transformed by an operator | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CoQuS/jvmc/blob/master/examples/infidelity_optimization.ipynb) |
| [Projected time evolution (ptVMC)](https://jvmc.readthedocs.io/en/latest/examples/projected_time_evolution.html) | Unitary dynamics in which every time step is an infidelity optimization | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CoQuS/jvmc/blob/master/examples/projected_time_evolution.ipynb) |
| [Ground state of a 2D quantum dot](https://jvmc.readthedocs.io/en/latest/examples/2dho_ground_state_search.html) | Continuous space: electrons in a 2D harmonic trap with a Slater–Jastrow–backflow wave function, compared with full configuration interaction | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CoQuS/jvmc/blob/master/examples/2dho_ground_state_search.ipynb) |
| [Ground state search with a vision transformer](https://jvmc.readthedocs.io/en/latest/examples/viteritti_vit_ground_state_search.html) | The ViT wave function of Viteritti, Rende and Becca on the 2D transverse-field Ising model | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CoQuS/jvmc/blob/master/examples/viteritti_vit_ground_state_search.ipynb) |
| [Ground state search with an autoregressive RWKV network](https://jvmc.readthedocs.io/en/latest/examples/rwkv_ground_state_search.html) | An autoregressive RWKV network on the 1D transverse-field Ising model, compared with exact diagonalization | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CoQuS/jvmc/blob/master/examples/rwkv_ground_state_search.ipynb) |
| [Ground state search with a 2D autoregressive RWKV network](https://jvmc.readthedocs.io/en/latest/examples/rwkv2d_ground_state_search.html) | The 2D RWKV network on the 2D transverse-field Ising model | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CoQuS/jvmc/blob/master/examples/rwkv2d_ground_state_search.ipynb) |
| [Hubbard model with a hidden Pfaffian ViT](https://jvmc.readthedocs.io/en/latest/examples/hidden_pfaffian_vit_ground_state_search.html) | The 2D Fermi-Hubbard model with a pairing wave function combined with a ViT, a symmetry projection and sampling at fixed particle numbers | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CoQuS/jvmc/blob/master/examples/hidden_pfaffian_vit_ground_state_search.ipynb) |

## Important gotchas
### Out-of-memory issues and batching
Memory requirements grow with increasing network sizes. To avoid out-of-memory issues, the ``batch_size`` parameter of the ``NQS`` class has to be adjusted. The ``batch_size`` indicates on how many input configurations the network is evaluated concurrently. Out-of-memory issues are usually resolved by reducing this number. The ``num_chains`` parameter of the ``Sampler`` class for Markov Chain Monte Carlo sampling plays a similar role, but its optimal values in terms of computational speed are typically not memory critical.

## Citing jVMC

If you use the jVMC package for your research, please cite our reference paper [SciPost Phys. Codebases 2 (2022)](https://scipost.org/10.21468/SciPostPhysCodeb.2)

        @Article{jVMC,
                title={{jVMC: Versatile and performant variational Monte Carlo leveraging automated differentiation and GPU acceleration}},
                author={Markus Schmitt and Moritz Reh},
                journal={SciPost Phys. Codebases},
                pages={2},
                year={2022},
                publisher={SciPost},
                doi={10.21468/SciPostPhysCodeb.2},
                url={https://scipost.org/10.21468/SciPostPhysCodeb.2},
        }

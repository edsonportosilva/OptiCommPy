# Authors: OpticCommPy contributors
# License: GPL-3.0 license

from setuptools import setup

# Taken from scikit-commpy setup.py
DISTNAME = "OptiCommPy"
DESCRIPTION = "Optical Communications Algorithms with Python"
LONG_DESCRIPTION = open("README.md", encoding="utf8").read()
MAINTAINER = "Edson Porto da Silva"
MAINTAINER_EMAIL = "edsonporto88@gmail.com"
URL = "https://github.com/edsonportosilva/OptiCommPy"
LICENSE = "GPL-3.0 license"

setup(
    name=DISTNAME,
    maintainer=MAINTAINER,
    maintainer_email=MAINTAINER_EMAIL,
    description=DESCRIPTION,
    license=LICENSE,
    url=URL,
    # version is derived from the Git tag of the release (setuptools-scm)
    use_scm_version={"fallback_version": "0.11.0"},
    # Name the folder where your packages live:
    # (If you have other packages (dirs) or modules (py files) then
    # put them into the package directory - they will be found
    # recursively.)
    packages=["optic", "optic.comm", "optic.models", "optic.dsp"],
    # py_modules = ['plot', 'core', 'comm', 'dsp', 'models'],
    install_requires=[
        "numpy>=1.24.4",
        "scipy>=1.13.0",
        "matplotlib>=3.7.0",
        "sympy",
        "tqdm>=4.64.1",
        "numba>=0.54.0",
        "simple-pid>=1.0.1",
        "mpl-scatter-density>=0.8",
        "prettytable>=3.16.0",
    ],
    # dependencies to build the documentation: pip install .[docs]
    extras_require={
        "docs": [
            "sphinx>=7.0",
            "pydata-sphinx-theme>=0.16",
            "sphinx-design>=0.6",
            "sphinx-copybutton>=0.5.2",
            "myst-parser>=4.0",
            "nbsphinx>=0.9.3",
            "nbsphinx-link>=1.3.0",
            "ipython",  # syntax highlighting of the notebook code cells
        ],
    },
    # Data files to be installed: package name -> patterns relative to its folder.
    # The LDPC tables (optic/comm/ALIST and optic/comm/fecParams) are not included
    # because of their size.
    package_data={"optic.models": ["ampParams/*.dat"]},
    #'runner' is in the root.
    scripts=["runner"],
    test_suite="tests",
    tests_require=["pytest", "unittest"],
    long_description=LONG_DESCRIPTION,
    long_description_content_type="text/markdown",
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Intended Audience :: Telecommunications Industry",
        "Operating System :: Unix",
        "Programming Language :: Python",
        "Topic :: Scientific/Engineering",
        "Topic :: Software Development",
    ],
    python_requires=">=3.10",
)

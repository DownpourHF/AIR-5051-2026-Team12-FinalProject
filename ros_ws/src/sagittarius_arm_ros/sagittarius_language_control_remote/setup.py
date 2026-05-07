from distutils.core import setup

from catkin_pkg.python_setup import generate_distutils_setup


setup_args = generate_distutils_setup(
    packages=[
        "sagittarius_language_control_remote",
        "sagittarius_language_control_remote.agent",
        "sagittarius_language_control_remote.backends",
        "sagittarius_language_control_remote.mcp",
        "sagittarius_language_control_remote.tests",
    ],
    package_dir={"": "src"},
)

setup(**setup_args)


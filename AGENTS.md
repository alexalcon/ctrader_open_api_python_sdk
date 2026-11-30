# AGENTS Guidelines for This Repository

## Project overview

- This project is a learning sandbox to learn how to use the cTrader Open API Python SDK for interacting with the cTrader platform.
- This project is intended for educational purposes and experimentation with the cTrader Open API using Python.
- This project is not intended for production use or financial advice.
- This project focuses on learning and experimenting with algorithmic trading strategies using the cTrader Open API and Python.
- This core objective of this project is to evaluate and gather knowledge and experience in using the cTrader Open API with Python, then applying and implementing the core ideas developed into real world algorithmic trading systems.

## Code style guidelines

- For any python code, always use the `./claude/skills/python-pep8-comments` agent skill.
- Use all the tools defined in `./environment.yml` as the main unique tech stack for this project.
    - For example, if using some technical indicator, use the `pandas-ta-classic` library defined in `./environment.yml` (if such technical indicator is available there).
    - For example, if `mplfinance` is required for plotting financial charts, it should be used as defined in `./environment.yml`.
- If any additional tools or libraries are required beyond those defined in `./environment.yml`, they should be first explicitly asked and justified for installation approval, then documented in `./environment.yml`.
    - For example, if a technical indicator library is required that is not available in `./environment.yml`, it should be requested and approved before installation.
    
## Development workflow

- The `common/` directory is a small shared Python package for the sandbox scripts. `pyproject.toml` is the file that makes it installable, so any script, notebook or strategy can run import common no matter which folder it's in.
- The file `./pyproject.toml` is used to define the project main entrance to the respective cTrader API authentication and configuration settings.

## Environment management

- This project uses a conda env called `ctrader_open_api_python_sdk`, thus all dependencies and tools (if approved) should be installed and managed within this environment and using the proper conda installation channels, so that dependencies are correctly resolved and isolated within this environment.